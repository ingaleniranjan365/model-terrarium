"""Follow-up to moe_gpt2.py: does a short fine-tune let GPT-2 small run a quarter of its MLP per token?

moe_gpt2.py found that, with no training, GPT-2 small loses a lot when each token runs only part of its MLPs (even
with a perfect router). MoEfication (Zhang et al. 2022) and later work fine-tune after splitting. This run fine-tunes
three models on the same wikitext-2 train text, the same steps and learning rate, and compares them on the same
held-out measures as moe_gpt2.py:

  dense      the full model (shows how much the fine-tune alone changes the scores);
  static     25% of MLP neurons kept in every layer for every token (by trace importance), the rest at their mean;
  experts    32 experts per layer by co-activation, a linear router per layer (trained first, then frozen), 8 of 32
             experts run per token (25%), the rest at their mean.
During training the MLP's neurons that are not run are replaced by their mean with a hook (the same function as the
sparse forward pass, computed densely so it can be differentiated); afterwards each model is measured with the real
sparse forward pass (model_terrarium.moe.Moefied / model_terrarium.edit.Pruned). Pre-registered: held-out perplexity, IOI and
capitals before and after, for all three. Writes results.json and RESULTS.md.
"""
import argparse
import json
import math
import platform
import random
import sys
import time
from pathlib import Path

import torch

from model_terrarium import edit, moe
from trace_guided_edit import CAPITALS, FACT_HELD, FACT_TRAIN, IOI_HELD, NAMES


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--experts", type=int, default=32)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--batch", type=int, default=8)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    torch.set_grad_enabled(False)
    rng = random.Random(0)
    E, K = a.experts, a.k
    if a.tiny:
        from model_terrarium.testing import tiny_lens
        model, model_name = tiny_lens(layers=3, d_model=64).model, "tiny"
        E, K, a.steps, a.batch = 8, 2, 4, 2
        g = torch.Generator().manual_seed(0)
        tr_ids = torch.randint(1, model.cfg.d_vocab, (64 * 120,), generator=g).tolist()
        te_ids = torch.randint(1, model.cfg.d_vocab, (64 * 8,), generator=g).tolist()
        bos, n_prof, n_rout, n_held, n_ioi = 0, 4, 8, 4, 16
    else:
        from datasets import load_dataset
        from transformer_lens import HookedTransformer
        model, model_name = HookedTransformer.from_pretrained("gpt2-small", device="cpu"), "gpt2-small"
        tr = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
        te = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        tr_ids = model.tokenizer("".join(t for t in tr["text"] if t.strip())[:3_000_000])["input_ids"]
        te_ids = model.tokenizer("".join(t for t in te["text"] if t.strip())[:2_000_000])["input_ids"]
        bos, n_prof, n_rout, n_held, n_ioi = model.tokenizer.bos_token_id, 32, 128, 64, 200
    model.eval()
    cfg = model.cfg
    nL, dM = cfg.n_layers, cfg.d_mlp
    CH = min(128, cfg.n_ctx)

    def chunks(ids, n, start=0):
        if len(ids) < (CH - 1) * (start + n):
            sys.exit("not enough text")
        return [torch.tensor([bos] + ids[i * (CH - 1):(i + 1) * (CH - 1)]) for i in range(start, start + n)]

    prof_ch, rout_ch = chunks(tr_ids, n_prof), chunks(tr_ids, n_rout, start=n_prof)
    n_train = a.steps * a.batch
    train_ch = chunks(tr_ids, n_train, start=n_prof + n_rout) if len(tr_ids) > (CH - 1) * (n_prof + n_rout + n_train) \
        else [rout_ch[i % len(rout_ch)] for i in range(n_train)]
    held_ch = chunks(te_ids, n_held)

    def single(t):
        try:
            return int(model.to_single_token(t))
        except Exception:  # noqa: BLE001
            return None

    names = [n for n in NAMES if single(n) is not None]
    ioi = []
    for i in range(n_ioi):
        tpl = IOI_HELD[i % len(IOI_HELD)]
        x, y = rng.sample(names, 2)
        if rng.random() < 0.5:
            p, right, wrong = tpl.format(A=x, B=y, S=y).lstrip(), x, y
        else:
            p, right, wrong = tpl.format(A=x, B=y, S=x).lstrip(), y, x
        ioi.append({"toks": model.to_tokens(p)[0], "right": single(right), "wrong": single(wrong)})
    facts = [{"toks": model.to_tokens(t.format(C=c).lstrip())[0], "ans": single(" " + k) or 1}
             for c, k in CAPITALS if single(" " + k) is not None or a.tiny for t in FACT_TRAIN + FACT_HELD]

    def batches(rows, bs=32):
        for i in range(0, len(rows), bs):
            part = rows[i:i + bs]
            toks, last = edit.pad([r["toks"] for r in part])
            yield part, toks, last

    def evaluate(P):
        lds, hits = [], []
        for part, toks, last in batches(ioi):
            lg = P(toks); idx = torch.arange(len(part))
            lds.append(lg[idx, last, torch.tensor([p["right"] for p in part])] - lg[idx, last, torch.tensor([p["wrong"] for p in part])])
        for part, toks, last in batches(facts):
            lg = P(toks)
            hits.append(lg[torch.arange(len(part)), last].argmax(-1) == torch.tensor([p["ans"] for p in part]))
        tot, n = 0.0, 0
        for i in range(0, len(held_ch), 8):
            toks = torch.stack(held_ch[i:i + 8]); lg = P(toks)
            tot += float(torch.nn.functional.cross_entropy(lg[:, :-1].reshape(-1, lg.shape[-1]), toks[:, 1:].reshape(-1), reduction="sum"))
            n += toks[:, 1:].numel()
        ld = torch.cat(lds)
        return {"ppl": round(math.exp(tot / n), 3), "ioi_acc": round(float((ld > 0).float().mean()), 4),
                "facts": round(float(torch.cat(hits).float().mean()), 4)}

    # ---- experts and routers on the original model (as in moe_gpt2.py, co-activation only)
    ref = edit.means(model, [(torch.stack(rout_ch[i:i + 8]), torch.full((len(rout_ch[i:i + 8]),), CH - 1))
                             for i in range(0, len(rout_ch), 8)])
    prof = [[] for _ in range(nL)]
    imp = torch.zeros(nL, dM)
    for i in range(0, len(prof_ch), 4):
        toks = torch.stack(prof_ch[i:i + 4])
        acts, grads = {}, {}
        model.reset_hooks()
        for L in range(nL):
            n = f"blocks.{L}.mlp.hook_post"
            model.add_hook(n, lambda x, hook: acts.__setitem__(hook.name, x.detach()), dir="fwd")
            model.add_hook(n, lambda g, hook: grads.__setitem__(hook.name, g.detach()), dir="bwd")
        try:
            with torch.enable_grad():
                lg = model(toks)
                lg[:, :-1].log_softmax(-1).gather(-1, toks[:, 1:, None]).sum().backward()
        finally:
            model.reset_hooks()
        model.zero_grad(set_to_none=True)
        for L in range(nL):
            x = acts[f"blocks.{L}.mlp.hook_post"]
            prof[L].append(x.reshape(-1, dM).half())
            imp[L] += ((x - ref.post[L]) * grads[f"blocks.{L}.mlp.hook_post"]).abs().reshape(-1, dM).sum(0)
    groups = [moe.balanced_kmeans(torch.cat(prof[L]).T, E, seed=L) for L in range(nL)]
    del prof
    H = [[] for _ in range(nL)]; T = [[] for _ in range(nL)]
    for i in range(0, len(rout_ch), 8):
        _, cache = model.run_with_cache(torch.stack(rout_ch[i:i + 8]), names_filter=lambda n: n.endswith("mlp.hook_post") or n.endswith("ln2.hook_normalized"))
        for L in range(nL):
            H[L].append(cache[f"blocks.{L}.ln2.hook_normalized"].reshape(-1, cfg.d_model))
            T[L].append(moe.expert_targets(cache[f"blocks.{L}.mlp.hook_post"].reshape(-1, dM), model.blocks[L].mlp.W_out.detach(), groups[L], ref.post[L]))
    routers = [moe.train_router(torch.cat(H[L]), torch.cat(T[L]), seed=L) for L in range(nL)]
    del H, T
    n_keep = int(round(K / E * dM))
    keep_static = [imp[L].argsort(descending=True)[:n_keep] for L in range(nL)]
    removed = [(L, int(i)) for L in range(nL) for i in imp[L].argsort()[:dM - n_keep]]
    member = []                                                    # [nL] neuron -> expert
    for L in range(nL):
        mm = torch.empty(dM, dtype=torch.long)
        for e, idx in enumerate(groups[L]):
            mm[idx] = e
        member.append(mm)
    log(f"experts and routers ready in {time.time() - t0:.0f}s")

    orig = {k: v.clone() for k, v in model.state_dict().items()}

    def sparse_eval(kind):
        if kind == "dense":
            return evaluate(edit.Pruned(model))
        if kind == "static":
            return evaluate(edit.Pruned(model, edit.keep_plan(model, "neuron", removed), ref))
        return evaluate(moe.Moefied(model, groups, routers, ref.post, k=K))

    def hooks_for(kind):
        if kind == "dense":
            return []
        hs, sel = [], {}
        for L in range(nL):
            if kind == "static":
                mask = torch.zeros(dM); mask[keep_static[L]] = 1

                def post_hook(x, hook, L=L, mask=mask):
                    return x * mask + ref.post[L] * (1 - mask)
            else:
                def ln_hook(x, hook, L=L):
                    top = routers[L](x.detach()).topk(K, -1).indices                 # [B, T, K]
                    on = torch.zeros(*x.shape[:2], E)
                    on.scatter_(-1, top, 1.0)
                    sel[L] = on[..., member[L]]                                       # [B, T, dM]
                    return x

                def post_hook(x, hook, L=L):
                    m = sel[L]
                    return x * m + ref.post[L] * (1 - m)
                hs.append((f"blocks.{L}.ln2.hook_normalized", ln_hook))
            hs.append((f"blocks.{L}.mlp.hook_post", post_hook))
        return hs

    results = {}
    for kind in ("dense", "static", "experts"):
        model.load_state_dict(orig)
        before = sparse_eval(kind)
        hooks = hooks_for(kind)
        # the hooked dense pass equals the sparse pass before training
        with torch.no_grad():
            x = torch.stack(held_ch[:2])
            hooked = model.run_with_hooks(x, fwd_hooks=hooks)
            sp = edit.Pruned(model)(x) if kind == "dense" else (
                edit.Pruned(model, edit.keep_plan(model, "neuron", removed), ref)(x) if kind == "static" else
                moe.Moefied(model, groups, routers, ref.post, k=K)(x))
        gap = float((hooked - sp).abs().max())
        torch.manual_seed(0)
        params = [p for p in model.parameters()]
        opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
        losses, t1 = [], time.time()
        model.train()
        for step in range(a.steps):
            toks = torch.stack(train_ch[step * a.batch:(step + 1) * a.batch])
            with torch.enable_grad():
                lg = model.run_with_hooks(toks, fwd_hooks=hooks)
                loss = torch.nn.functional.cross_entropy(lg[:, :-1].reshape(-1, lg.shape[-1]), toks[:, 1:].reshape(-1))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
            losses.append(round(float(loss), 4))
            if (step + 1) % 50 == 0:
                log(f"{kind} step {step + 1}: train loss {sum(losses[-50:]) / 50:.3f}")
        model.eval()
        model.zero_grad(set_to_none=True)
        after = sparse_eval(kind)
        results[kind] = {"before": before, "after": after, "hooked_vs_sparse_max_diff": round(gap, 5),
                         "train_loss": losses, "seconds": round(time.time() - t1)}
        log(f"{kind}: before {before} after {after} (hooked vs sparse gap {gap:.1e}, {results[kind]['seconds']} s)")

    res = {"model": model_name, "experts": E, "k": K, "share": K / E, "steps": a.steps, "lr": a.lr,
           "batch_tokens": a.batch * CH, "results": results,
           "machine": {"platform": platform.platform(), "machine": platform.machine(), "torch": torch.__version__,
                       "threads": torch.get_num_threads()}, "seconds": round(time.time() - t0)}
    (out / "results.json").write_text(json.dumps(res, indent=1))
    Lr = [f"# Fine-tuning GPT-2 small to run {K / E:.0%} of its MLP per token ({model_name})", "",
          f"{a.steps} steps x {a.batch * CH} tokens of wikitext-2 train, lr {a.lr}, AdamW; {platform.machine()}, "
          f"torch {torch.__version__}, {res['seconds']} s.", "",
          "| model | perplexity before | after | IOI before | after | capitals before | after |", "|---|---|---|---|---|---|---|"]
    for k, r in results.items():
        b, f = r["before"], r["after"]
        Lr.append(f"| {k} | {b['ppl']} | {f['ppl']} | {b['ioi_acc']:.1%} | {f['ioi_acc']:.1%} | {b['facts']:.1%} | {f['facts']:.1%} |")
    (out / "RESULTS.md").write_text("\n".join(Lr) + "\n")
    log(f"done in {res['seconds']}s")


if __name__ == "__main__":
    main()

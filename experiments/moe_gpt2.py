"""Mixture of experts from GPT-2 small's own weights (MoEfication): keep every weight, run only some of each MLP.

Question: can GPT-2 small run each token through a part of its MLPs, chosen per token, and stay as good as the full
model? And is choosing per token better than removing the same share of neurons for good?

Method (model_terrarium.moe):
- Each layer's 3,072 MLP neurons are split into E = 32 experts of 96, three ways: by co-activation (neurons whose
  activations rise and fall together over wikitext-2 train tokens, balanced k-means, as in MoEfication, Zhang et al.
  2022), by trace scores (the same clustering on each neuron's (activation - mean) x gradient of the next-token
  log-probability, so neurons that matter for the same tokens go together), and at random (the blind baseline).
- A linear router per layer (768 x 32 weights, trained on train tokens, model frozen) predicts, for each token, how
  far each expert's output is from its average. The k experts with the biggest predicted distance are run; the
  others add their average output (mean fill). Variants: fill="drop" (skipped experts add nothing, as in
  MoEfication), route="oracle" (the true top k, which needs the full MLP: an upper bound for any router).
- Static baseline: remove the same share of neurons in every layer for every token, least important first by trace
  score (mean |(activation - mean) x gradient| on train text), with mean fill (model_terrarium.edit.Pruned).

Pre-registered comparisons, at k = 3, 6, 10, 16 of 32 experts (9%, 19%, 31%, 50% of MLP neurons per token):
  M1. co-activation vs trace vs random grouping (router, mean fill): held-out perplexity, IOI and capitals accuracy.
  M2. per-token experts vs the static removal of the same share: same measures.
  M3. mean fill vs drop; router vs oracle (how much a better router could add).
  M4. cost: MLP and total FLOPs per token, weights kept, and real CPU time (interleaved rounds, 1 x 64 and 8 x 128
      tokens) of the expert forward pass vs the dense one. Only the chosen experts' weight slices are multiplied.
  Also: router recall (share of the true top k it finds) on held-out tokens, and expert load per layer.

Held-out data: wikitext-2 test chunks for perplexity; IOI held-out templates and capitals (the prompts of
experiments/trace_guided_edit.py). Train data: wikitext-2 train chunks only. Writes results.json and RESULTS.md.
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

KS = [3, 6, 10, 16]


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tiny", action="store_true", help="check the code on a tiny random model (results mean nothing)")
    ap.add_argument("--experts", type=int, default=32)
    ap.add_argument("--prof-chunks", type=int, default=32, help="128-token train chunks for grouping")
    ap.add_argument("--router-chunks", type=int, default=128, help="128-token train chunks for routers and means")
    ap.add_argument("--held-chunks", type=int, default=64, help="128-token test chunks for perplexity")
    ap.add_argument("--ioi", type=int, default=200)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    torch.set_grad_enabled(False)
    rng = random.Random(0)
    E = a.experts

    if a.tiny:
        from model_terrarium.testing import tiny_lens
        model, model_name = tiny_lens(layers=3, d_model=64).model, "tiny"
        a.prof_chunks, a.router_chunks, a.held_chunks, a.ioi, E = 4, 8, 4, 16, 8
        g = torch.Generator().manual_seed(0)
        tr_ids = torch.randint(1, model.cfg.d_vocab, (64 * 20,), generator=g).tolist()
        te_ids = torch.randint(1, model.cfg.d_vocab, (64 * 8,), generator=g).tolist()
        bos = 0
    else:
        from datasets import load_dataset
        from transformer_lens import HookedTransformer
        model, model_name = HookedTransformer.from_pretrained("gpt2-small", device="cpu"), "gpt2-small"
        try:
            tr = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
            te = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        except Exception as e:  # noqa: BLE001
            sys.exit(f"could not load wikitext-2: {e}")
        tr_ids = model.tokenizer("".join(t for t in tr["text"] if t.strip())[:3_000_000])["input_ids"]
        te_ids = model.tokenizer("".join(t for t in te["text"] if t.strip())[:2_000_000])["input_ids"]
        bos = model.tokenizer.bos_token_id
    model.eval()
    cfg = model.cfg
    nL, dM, d = cfg.n_layers, cfg.d_mlp, cfg.d_model
    CH = min(128, cfg.n_ctx)
    ks = [k for k in KS if k < E] if not a.tiny else [1, 2, 4]

    def chunks(ids, n, start=0):
        need = (CH - 1) * (start + n)
        if len(ids) < need:
            sys.exit(f"only {len(ids)} tokens, need {need}")
        return [torch.tensor([bos] + ids[i * (CH - 1):(i + 1) * (CH - 1)]) for i in range(start, start + n)]

    prof_ch = chunks(tr_ids, a.prof_chunks)
    rout_ch = chunks(tr_ids, a.router_chunks, start=a.prof_chunks)
    held_ch = chunks(te_ids, a.held_chunks)
    log(f"loaded {model_name} in {time.time() - t0:.0f}s; {len(tr_ids)} train and {len(te_ids)} test tokens; E={E}")

    def single(t):
        try:
            return int(model.to_single_token(t))
        except Exception:  # noqa: BLE001
            return None

    names = [n for n in NAMES if single(n) is not None]
    ioi = []
    for i in range(a.ioi):
        tpl = IOI_HELD[i % len(IOI_HELD)]
        x, y = rng.sample(names, 2)
        if rng.random() < 0.5:
            p, right, wrong = tpl.format(A=x, B=y, S=y).lstrip(), x, y
        else:
            p, right, wrong = tpl.format(A=x, B=y, S=x).lstrip(), y, x
        ioi.append({"toks": model.to_tokens(p)[0], "right": single(right), "wrong": single(wrong)})
    facts = []
    for c, k in CAPITALS:
        ans = single(" " + k)
        if ans is None and not a.tiny:
            continue
        ans = ans if ans is not None else 1
        for tpl in FACT_TRAIN + FACT_HELD:
            facts.append({"toks": model.to_tokens(tpl.format(C=c).lstrip())[0], "ans": ans})

    def batches(rows, bs=32):
        for i in range(0, len(rows), bs):
            part = rows[i:i + bs]
            toks, last = edit.pad([r["toks"] for r in part])
            yield part, toks, last

    def evaluate(P, latency=False):
        lds, hits = [], []
        for part, toks, last in batches(ioi):
            lg = P(toks); idx = torch.arange(len(part))
            lds.append(lg[idx, last, torch.tensor([p["right"] for p in part])] -
                       lg[idx, last, torch.tensor([p["wrong"] for p in part])])
        for part, toks, last in batches(facts):
            lg = P(toks)
            hits.append(lg[torch.arange(len(part)), last].argmax(-1) == torch.tensor([p["ans"] for p in part]))
        tot, n = 0.0, 0
        for i in range(0, len(held_ch), 8):
            toks = torch.stack(held_ch[i:i + 8]); lg = P(toks)
            tot += float(torch.nn.functional.cross_entropy(lg[:, :-1].reshape(-1, lg.shape[-1]),
                                                           toks[:, 1:].reshape(-1), reduction="sum"))
            n += toks[:, 1:].numel()
        ld = torch.cat(lds)
        return {"ppl": round(math.exp(tot / n), 3), "ioi_acc": round(float((ld > 0).float().mean()), 4),
                "ioi_ld": round(float(ld.mean()), 4), "facts": round(float(torch.cat(hits).float().mean()), 4)}

    dense = edit.Pruned(model)
    with torch.no_grad():
        assert torch.allclose(dense(held_ch[0][None]), model(held_ch[0][None]), atol=1e-3)
    base = evaluate(dense)
    log("dense:", base)

    # ---- profiles for grouping: activations and trace scores per token (train chunks)
    t1 = time.time()
    ref = edit.means(model, [(torch.stack(rout_ch[i:i + 8]), torch.full((len(rout_ch[i:i + 8]),), CH - 1))
                             for i in range(0, len(rout_ch), 8)])
    post_names = [f"blocks.{L}.mlp.hook_post" for L in range(nL)]
    prof_act = [[] for _ in range(nL)]
    prof_tr = [[] for _ in range(nL)]
    for i in range(0, len(prof_ch), 4):
        toks = torch.stack(prof_ch[i:i + 4])
        acts, grads = {}, {}
        model.reset_hooks()
        for n in post_names:
            model.add_hook(n, lambda x, hook: acts.__setitem__(hook.name, x.detach()), dir="fwd")
            model.add_hook(n, lambda g, hook: grads.__setitem__(hook.name, g.detach()), dir="bwd")
        try:
            with torch.enable_grad():
                lg = model(toks)
                lp = lg[:, :-1].log_softmax(-1).gather(-1, toks[:, 1:, None]).sum()
                model.zero_grad(set_to_none=True)
                lp.backward()
        finally:
            model.reset_hooks()
        model.zero_grad(set_to_none=True)
        for L, n in enumerate(post_names):
            prof_act[L].append(acts[n].reshape(-1, dM).half())
            prof_tr[L].append(((acts[n] - ref.post[L]) * grads[n]).reshape(-1, dM).half())
    prof_act = [torch.cat(p) for p in prof_act]
    prof_tr = [torch.cat(p) for p in prof_tr]
    trace_imp = torch.stack([p.float().abs().mean(0) for p in prof_tr])            # [nL, dM]
    log(f"profiles on {prof_act[0].shape[0]} tokens in {time.time() - t1:.0f}s")

    t1 = time.time()
    groupings = {"coactivation": [moe.balanced_kmeans(prof_act[L].T, E, seed=L) for L in range(nL)],
                 "trace": [moe.balanced_kmeans(prof_tr[L].T, E, seed=L) for L in range(nL)],
                 "random": [moe.random_groups(dM, E, seed=L) for L in range(nL)]}
    del prof_act, prof_tr
    log(f"grouping in {time.time() - t1:.0f}s")

    # ---- routers: train on router chunks, check recall on held-out chunks
    def collect(chs):
        H = [[] for _ in range(nL)]
        T = {gname: [[] for _ in range(nL)] for gname in groupings}
        for i in range(0, len(chs), 8):
            toks = torch.stack(chs[i:i + 8])
            _, cache = model.run_with_cache(toks, names_filter=lambda n: n.endswith("mlp.hook_post") or
                                            n.endswith("ln2.hook_normalized"))
            for L in range(nL):
                H[L].append(cache[f"blocks.{L}.ln2.hook_normalized"].reshape(-1, d))
                post = cache[f"blocks.{L}.mlp.hook_post"].reshape(-1, dM)
                for gname, gr in groupings.items():
                    T[gname][L].append(moe.expert_targets(post, model.blocks[L].mlp.W_out.detach(), gr[L], ref.post[L]))
        return [torch.cat(h) for h in H], {g: [torch.cat(t) for t in v] for g, v in T.items()}

    t1 = time.time()
    H_tr, T_tr = collect(rout_ch)
    H_ho, T_ho = collect(held_ch[:8])
    routers, recall = {}, {}
    for gname in groupings:
        routers[gname] = [moe.train_router(H_tr[L], T_tr[gname][L], seed=L) for L in range(nL)]
        recall[gname] = {str(k): round(sum(moe.recall_at_k(routers[gname][L](H_ho[L]), T_ho[gname][L], k)
                                           for L in range(nL)) / nL, 4) for k in ks}
        # how concentrated the skip error is: share of the total error the true top k experts carry
        conc = {}
        for k in ks:
            s = [float((T_ho[gname][L].topk(k, -1).values.sum(-1) / T_ho[gname][L].sum(-1)).mean()) for L in range(nL)]
            conc[str(k)] = round(sum(s) / nL, 4)
        recall[gname + "_true_topk_error_share"] = conc
    del H_tr, T_tr, H_ho, T_ho
    log(f"routers in {time.time() - t1:.0f}s; recall:", json.dumps(recall))

    # ---- the grid
    t1 = time.time()
    rows = []
    variants = [("coactivation", "router", "mean"), ("trace", "router", "mean"), ("random", "router", "mean"),
                ("coactivation", "router", "drop"), ("coactivation", "oracle", "mean")]
    for k in ks:
        share = k / E
        for gname, route, fill in variants:
            P = moe.Moefied(model, groupings[gname], routers[gname], ref.post, k=k, fill=fill, route=route)
            r = evaluate(P)
            r.update(kind="experts", grouping=gname, route=route, fill=fill, k=k, share=round(share, 4))
            if (gname, route, fill) == ("coactivation", "router", "mean"):
                load = []
                for _, toks, last in batches(facts[:64]):
                    P(toks)
                    load.append([torch.bincount(t.flatten(), minlength=E).float() for t in P.last_routes])
                lay = [torch.stack([b[L] for b in load]).sum(0) for L in range(nL)]
                r["load_max_share"] = round(max(float(x.max() / x.sum()) for x in lay), 4)
                r["load_per_layer"] = [[round(float(v), 4) for v in (x / x.sum())] for x in lay]
            rows.append(r)
        n_keep = int(round(share * dM))
        removed = [(L, int(i)) for L in range(nL) for i in trace_imp[L].argsort()[:dM - n_keep]]
        S = edit.Pruned(model, edit.keep_plan(model, "neuron", removed), ref)
        r = evaluate(S)
        r.update(kind="static", grouping="trace importance", route="none", fill="mean", k=k, share=round(share, 4))
        rows.append(r)
        log(f"k={k} ({share:.0%}): " + "; ".join(f"{x['kind']}/{x['grouping']}/{x['route']}/{x['fill']}: ppl {x['ppl']} "
                                              f"ioi {x['ioi_acc']} facts {x['facts']}" for x in rows[-len(variants) - 1:]))
    log(f"grid in {time.time() - t1:.0f}s")

    # ---- real CPU time, interleaved rounds
    t1 = time.time()
    inputs = {"1x64": torch.stack(held_ch[:1])[:, :min(64, CH)], "8x128": torch.stack(held_ch[:8])}
    timed = {"dense": dense}
    for k in ks:
        timed[f"experts k={k}"] = moe.Moefied(model, groupings["coactivation"], routers["coactivation"], ref.post, k=k)
        n_keep = int(round(k / E * dM))
        removed = [(L, int(i)) for L in range(nL) for i in trace_imp[L].argsort()[:dM - n_keep]]
        timed[f"static {k / E:.0%}"] = edit.Pruned(model, edit.keep_plan(model, "neuron", removed), ref)
    rounds = 3 if a.tiny else 9
    times = {name: {s: [] for s in inputs} for name in timed}
    for name, P in timed.items():
        for s, x in inputs.items():
            P(x)
    for _ in range(rounds):
        for name, P in timed.items():
            for s, x in inputs.items():
                t = time.perf_counter(); P(x); times[name][s].append((time.perf_counter() - t) * 1000)
    timing = {}
    for name, P in timed.items():
        med = {s: sorted(v)[len(v) // 2] for s, v in times[name].items()}
        share = P.active_mlp_share() if isinstance(P, moe.Moefied) else (1.0 if name == "dense" else None)
        if share is None:
            share = int(name.split()[1].rstrip("%")) / 100
        nE = E if isinstance(P, moe.Moefied) else 0
        fl = moe.flops_per_token(cfg, mlp_share=share, n_experts=nE, ctx=CH)
        timing[name] = {"ms": {s: round(v, 2) for s, v in med.items()}, "params": P.params(),
                        "mlp_share": round(share, 4), "gflops_per_token": round(fl["total"] / 1e9, 4),
                        "mlp_gflops_per_token": round(fl["mlp"] / 1e9, 4)}
    for name in timing:
        for s in inputs:
            timing[name][f"speedup_{s}"] = round(timing["dense"]["ms"][s] / timing[name]["ms"][s], 3)
    log(f"timing in {time.time() - t1:.0f}s:", json.dumps({n: (v["ms"], v["speedup_8x128"]) for n, v in timing.items()}))

    res = {"model": model_name, "experts": E, "neurons_per_expert": dM // E, "ks": ks, "dense": base,
           "router_recall": recall, "grid": rows, "timing": timing,
           "machine": {"platform": platform.platform(), "machine": platform.machine(), "torch": torch.__version__,
                       "threads": torch.get_num_threads()},
           "data": {"prof_tokens": a.prof_chunks * CH, "router_tokens": a.router_chunks * CH,
                    "held_tokens": a.held_chunks * CH, "ioi": len(ioi), "facts": len(facts)},
           "seconds": round(time.time() - t0)}
    (out / "results.json").write_text(json.dumps(res, indent=1))

    L = [f"# Mixture of experts from GPT-2 small's own MLPs: {model_name}", "",
         f"{E} experts of {dM // E} neurons per layer; a linear router per layer; held-out wikitext-2 perplexity "
         f"({a.held_chunks} x {CH} tokens), IOI ({len(ioi)} held-out prompts) and capitals ({len(facts)} prompts). "
         f"{platform.machine()}, torch {torch.__version__}, {torch.get_num_threads()} threads, {res['seconds']} s.", "",
         f"Dense: perplexity {base['ppl']}, IOI {base['ioi_acc']:.1%}, capitals {base['facts']:.1%}.", "",
         "| k (share of MLP) | variant | perplexity | IOI | capitals |", "|---|---|---|---|---|"]
    for r in rows:
        v = f"{r['kind']}: {r['grouping']}, {r['route']}, {r['fill']}" if r["kind"] == "experts" else \
            "static: remove the same share by trace importance"
        L.append(f"| {r['k']} ({r['share']:.0%}) | {v} | {r['ppl']} | {r['ioi_acc']:.1%} | {r['facts']:.1%} |")
    L += ["", "Router recall (share of the true top-k experts found), held-out tokens:", "",
          "```", json.dumps(recall, indent=1), "```", "",
          "| model | MLP share | weights | GFLOPs/token | 1x64 ms | speed-up | 8x128 ms | speed-up |",
          "|---|---|---|---|---|---|---|---|"]
    for n, v in timing.items():
        L.append(f"| {n} | {v['mlp_share']:.0%} | {v['params']:,} | {v['gflops_per_token']} | {v['ms']['1x64']} | "
                 f"{v['speedup_1x64']}x | {v['ms']['8x128']} | {v['speedup_8x128']}x |")
    (out / "RESULTS.md").write_text("\n".join(L) + "\n")
    log(f"done in {res['seconds']}s -> {out}")


if __name__ == "__main__":
    main()

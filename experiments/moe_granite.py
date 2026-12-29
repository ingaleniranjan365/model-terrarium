"""Inside a real mixture-of-experts model on a laptop CPU: IBM's Granite 3.0 1B-A400M (Apache 2.0).

Granite 3.0 1B-A400M has 24 layers, each with 32 experts, of which its router runs 8 per token: about 1.3 billion
weights, about 400 million used per token. Its MoE layer is replaced by an equivalent forward pass
(`patched_forward`, checked against the original before anything else) that can run fewer experts, switch experts
off and record what each expert added.

Pre-registered measurements (all on held-out text and prompts; the model is never trained):
  G1. keep every weight, run fewer: top-k with k = 8 (as trained), 6, 4, 3, 2, 1, the gates renormalised over the
      chosen experts as the model does; and adaptive top-p (run the fewest experts whose router probability adds up
      to p, at most 8; p = 0.5, 0.7, 0.9), as in dynamic routing (Huang et al. 2024). For each: wikitext-2 test
      perplexity, capitals and IOI accuracy (the prompts of experiments/trace_guided_edit.py), experts per token,
      expert FLOPs per token, and real CPU time (interleaved rounds, 1 x 64 and 8 x 128 tokens).
  G2. routing: each expert's load per layer, router entropy, and the tokens most over-represented among those
      routed to each expert.
  G3. the link store with experts as components, on capital-city prompts: each expert's push on log p(answer)
      (gate x output . gradient, summed over the prompt's tokens), and for the top 3 by push, the measured drop when
      that expert is switched off, against switching off up to 5 other experts of the same layer that were active in
      the same prompt. Writes links.sqlite and viewer.html.

Writes results.json and RESULTS.md to --out. Loads in float32 when the machine has at least 12 GB of memory, else
bfloat16 (the run says which).
"""
import argparse
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
import types
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

from model_terrarium import links
from trace_guided_edit import CAPITALS, FACT_HELD, FACT_TRAIN, IOI_HELD, NAMES

MODEL_ID = "ibm-granite/granite-3.0-1b-a400m-base"


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def mem_gb() -> float:
    try:
        if sys.platform == "darwin":
            return int(subprocess.check_output(["sysctl", "-n", "hw.memsize"]).strip()) / 1e9
        with open("/proc/meminfo") as f:
            return int(f.readline().split()[1]) / 1e6
    except Exception:  # noqa: BLE001
        return 0.0


class S:
    """What the patched MoE layers do; set by the experiment."""
    mode, k, p, cap = "topk", None, 0.9, 8
    off: dict[int, set[int]] = {}
    track = False
    routes: dict[int, list] = {}
    record = False
    contrib: dict[int, dict[int, tuple]] = {}
    grads: dict[int, torch.Tensor] = {}


def patched_forward(self, layer_input):
    bsz, length, dm = layer_input.size()
    h = layer_input.reshape(-1, dm)
    logits = self.router.layer(h).float()
    E = logits.shape[1]
    k = self.router.top_k if S.k is None else S.k
    if S.mode == "topk":
        tl, ti = logits.topk(k, 1)
        gates = tl.softmax(1)
    else:
        tl, ti = logits.topk(S.cap, 1)
        sp = logits.softmax(1).gather(1, ti)
        keep = (sp.cumsum(1) - sp) < S.p                          # the first always stays
        gates = tl.masked_fill(~keep, float("-inf")).softmax(1)
    gates = gates.type_as(h)
    off = S.off.get(self._mt_layer)
    if off:
        for e in off:
            gates = gates.masked_fill(ti == e, 0)
    if S.track:
        S.routes.setdefault(self._mt_layer, []).append((ti.detach(), (gates > 0).detach(), logits.detach()))
    out = torch.zeros_like(h)
    W_in, W_out = self.input_linear.weight, self.output_linear.weight
    used = (gates > 0)
    for e in range(E):
        rows, slot = ((ti == e) & used).nonzero(as_tuple=True)
        if rows.numel() == 0:
            continue
        z = F.linear(h[rows], W_in[e])
        a, b = z.chunk(2, dim=-1)
        y = F.linear(self.activation(a) * b, W_out[e]) * gates[rows, slot, None]
        out = out.index_add(0, rows, y)
        if S.record:
            S.contrib.setdefault(self._mt_layer, {})[e] = (rows, y.detach())
    if S.record and out.requires_grad:
        L = self._mt_layer
        out.register_hook(lambda g, L=L: S.grads.__setitem__(L, g.detach()))
    return out.view(bsz, length, dm), logits


def tiny_model():
    from transformers import GraniteMoeConfig, GraniteMoeForCausalLM
    cfg = GraniteMoeConfig(vocab_size=600, hidden_size=64, intermediate_size=32, num_hidden_layers=3,
                           num_attention_heads=4, num_key_value_heads=4, num_local_experts=8, num_experts_per_tok=4,
                           max_position_embeddings=256)
    torch.manual_seed(0)
    return GraniteMoeForCausalLM(cfg).eval()


class WordTok:
    def __init__(self, n=600):
        self.n, self.ids, self.words = n, {}, {}

    def encode(self, s):
        import re
        out = []
        for w in re.findall(r" ?[^\s]+", s):
            if w not in self.ids:
                self.ids[w] = 1 + len(self.ids) % (self.n - 1)
                self.words.setdefault(self.ids[w], w)
            out.append(self.ids[w])
        return out

    def decode(self, i):
        return self.words.get(int(i), "?")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tiny", action="store_true", help="a tiny random Granite-style MoE, to check the code")
    ap.add_argument("--held-chunks", type=int, default=32)
    ap.add_argument("--ioi", type=int, default=120)
    ap.add_argument("--link-prompts", type=int, default=24)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    torch.set_grad_enabled(False)
    rng = random.Random(0)
    gb = mem_gb()
    if a.tiny:
        model, model_name, dtype = tiny_model(), "tiny-granitemoe", torch.float32
        tk = WordTok()
        enc, dec = tk.encode, tk.decode
        g = torch.Generator().manual_seed(0)
        te_ids = torch.randint(1, 600, (128 * 40,), generator=g).tolist()
        a.held_chunks, a.ioi, a.link_prompts = 4, 16, 4
    else:
        from datasets import load_dataset
        from transformers import AutoModelForCausalLM, AutoTokenizer
        dtype = torch.float32 if gb >= 12 else torch.bfloat16
        log(f"{gb:.1f} GB of memory: loading {MODEL_ID} in {dtype}")
        tok = AutoTokenizer.from_pretrained(MODEL_ID)
        model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=dtype).eval()
        model_name = MODEL_ID
        enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]  # noqa: E731
        dec = lambda i: tok.decode([int(i)])  # noqa: E731
        te = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        te_ids = enc("".join(t for t in te["text"] if t.strip())[:1_000_000])
    cfg = model.config
    nL, E, K0 = cfg.num_hidden_layers, cfg.num_local_experts, cfg.num_experts_per_tok
    moes = []
    for L, layer in enumerate(model.model.layers):
        mo = layer.block_sparse_moe
        mo._mt_layer = L
        moes.append(mo)
    log(f"loaded {model_name} in {time.time() - t0:.0f}s: {nL} layers x {E} experts, {K0} per token; "
        f"{sum(p.numel() for p in model.parameters()):,} weights")

    # ---- the patched forward pass must equal the original before anything is measured
    chk = torch.tensor([te_ids[:48]])
    ref = model(chk).logits
    for mo in moes:
        mo.forward = types.MethodType(patched_forward, mo)
    new = model(chk).logits
    diff = float((new - ref).abs().max())
    tol = 1e-3 if dtype == torch.float32 else 5e-2
    if diff > tol * max(1.0, float(ref.abs().max())):
        sys.exit(f"patched MoE forward differs from the original by {diff}")
    log(f"patched forward matches the original (max difference {diff:.2e})")

    CH = 128
    held = [torch.tensor(te_ids[i * CH:(i + 1) * CH]) for i in range(a.held_chunks)]
    if len(held[-1]) < CH:
        sys.exit("not enough test text")

    def first(s):
        ids = enc(s)
        return ids[0] if ids else None

    facts = [{"toks": torch.tensor(enc(t.format(C=c).lstrip())), "ans": first(" " + k), "country": c, "cap": k,
              "prompt": t.format(C=c).lstrip()} for c, k in CAPITALS for t in FACT_TRAIN + FACT_HELD]
    ioi = []
    for i in range(a.ioi):
        tpl = IOI_HELD[i % len(IOI_HELD)]
        x, y = rng.sample(NAMES, 2)
        if rng.random() < 0.5:
            p, right, wrong = tpl.format(A=x, B=y, S=y).lstrip(), x, y
        else:
            p, right, wrong = tpl.format(A=x, B=y, S=x).lstrip(), y, x
        ioi.append({"toks": torch.tensor(enc(p)), "right": first(right), "wrong": first(wrong)})

    def pad(rows):
        T = max(len(r["toks"]) for r in rows)
        x = torch.zeros(len(rows), T, dtype=torch.long)
        for i, r in enumerate(rows):
            x[i, :len(r["toks"])] = r["toks"]
        return x, torch.tensor([len(r["toks"]) - 1 for r in rows])

    def logits(x):
        return model(x).logits.float()

    def evaluate():
        hits, lds = [], []
        for i in range(0, len(facts), 32):
            part = facts[i:i + 32]; x, last = pad(part)
            lg = logits(x)[torch.arange(len(part)), last]
            hits.append(lg.argmax(-1) == torch.tensor([p["ans"] for p in part]))
        for i in range(0, len(ioi), 32):
            part = ioi[i:i + 32]; x, last = pad(part)
            lg = logits(x)[torch.arange(len(part)), last]
            lds.append(lg[torch.arange(len(part)), torch.tensor([p["right"] for p in part])] -
                       lg[torch.arange(len(part)), torch.tensor([p["wrong"] for p in part])])
        tot, n = 0.0, 0
        S.track, S.routes = True, {}
        for i in range(0, len(held), 8):
            x = torch.stack(held[i:i + 8]); lg = logits(x)
            tot += float(F.cross_entropy(lg[:, :-1].reshape(-1, lg.shape[-1]), x[:, 1:].reshape(-1), reduction="sum"))
            n += x[:, 1:].numel()
        S.track = False
        per_tok = sum(float(torch.cat([u for _, u, _ in S.routes[L]]).sum(1).float().mean()) for L in range(nL)) / nL
        ld = torch.cat(lds)
        return {"ppl": round(math.exp(tot / n), 3), "facts": round(float(torch.cat(hits).float().mean()), 4),
                "ioi_acc": round(float((ld > 0).float().mean()), 4), "experts_per_token": round(per_tok, 3)}

    d, I = cfg.hidden_size, cfg.intermediate_size

    def expert_gflops(n_per_tok):
        return round(nL * n_per_tok * 2 * (d * 2 * I + I * d) / 1e9, 4)

    def other_gflops():
        kv = cfg.num_key_value_heads * (d // cfg.num_attention_heads)
        attn = nL * 2 * (2 * d * d + 2 * d * kv)
        router = nL * 2 * d * E
        return round((attn + router + 2 * d * cfg.vocab_size) / 1e9, 4)

    configs = [("topk", k, None) for k in [K0, 6, 4, 3, 2, 1] if k <= K0] + [("topp", None, p) for p in (0.5, 0.7, 0.9)]
    if a.tiny:
        configs = [("topk", K0, None), ("topk", 2, None), ("topk", 1, None), ("topp", None, 0.7)]
    sweep = []
    for mode, k, p in configs:
        S.mode, S.k, S.p, S.cap = mode, k, (p or 0.9), K0
        t1 = time.time()
        r = evaluate()
        r.update(mode=mode, k=k, p=p, expert_gflops_per_token=expert_gflops(r["experts_per_token"]),
                 other_gflops_per_token=other_gflops(), seconds=round(time.time() - t1))
        sweep.append(r)
        log(f"{mode} k={k} p={p}: {r}")
    S.mode, S.k = "topk", None

    # ---- CPU time, interleaved rounds
    inputs = {"1x64": torch.stack(held[:1])[:, :64], "8x128": torch.stack(held[:8])}
    timing = {f"{m}{'=' + str(k) if k else ''}{'=' + str(p) if p else ''}": {s: [] for s in inputs}
              for m, k, p in configs}
    rounds = 2 if a.tiny else 5
    for _ in range(rounds):
        for (mode, k, p), name in zip(configs, timing):
            S.mode, S.k, S.p = mode, k, (p or 0.9)
            for s, x in inputs.items():
                model(x)  # warm
                t = time.perf_counter(); model(x); timing[name][s].append((time.perf_counter() - t) * 1000)
    S.mode, S.k = "topk", None
    timing = {n: {s: round(sorted(v)[len(v) // 2], 1) for s, v in t.items()} for n, t in timing.items()}
    first_name = next(iter(timing))
    for n in timing:
        for s in inputs:
            timing[n][f"speedup_{s}"] = round(timing[first_name][s] / timing[n][s], 3)
    log("timing:", json.dumps(timing))

    # ---- routing and specialisation at the trained setting
    S.track, S.routes = True, {}
    for i in range(0, len(held), 8):
        logits(torch.stack(held[i:i + 8]))
    S.track = False
    flat = torch.stack(held).reshape(-1)
    base = Counter(flat.tolist())
    routing = []
    for L in range(nL):
        ti = torch.cat([t for t, _, _ in S.routes[L]])
        lg = torch.cat([g for _, _, g in S.routes[L]])
        pr = lg.softmax(-1)
        load = torch.bincount(ti.flatten(), minlength=E).float() / ti.numel()
        ent = float(-(pr * pr.clamp_min(1e-9).log()).sum(-1).mean())
        ex = []
        for e in range(E):
            rows = (ti == e).any(-1).nonzero()[:, 0]
            cnt = Counter(flat[rows].tolist())
            over = sorted(((c / base[t], t, c) for t, c in cnt.items() if base[t] >= 8), reverse=True)[:8]
            ex.append({"expert": e, "load": round(float(load[e]), 4),
                       "top_tokens": [{"token": dec(t), "share_routed": round(s, 3), "count": c} for s, t, c in over]})
        routing.append({"layer": L, "load": [round(float(x), 4) for x in load], "router_entropy": round(ent, 4),
                        "max_entropy": round(math.log(E), 4), "experts": ex})
    log("routing: entropy per layer", [r["router_entropy"] for r in routing])

    # ---- link store with experts as components, on capital-city prompts
    store = links.Store(str(out / "links.sqlite"))
    lp_rows = [f for f in facts if f["prompt"].startswith("The capital of")][:a.link_prompts]
    link_summary = []
    for f in lp_rows:
        x = f["toks"][None]
        S.record, S.contrib, S.grads = True, {}, {}
        with torch.enable_grad():
            lg = model(x).logits.float()[0, -1]
            lpv = lg.log_softmax(-1)[f["ans"]]
            model.zero_grad(set_to_none=True)
            lpv.backward()
        S.record = False
        model.zero_grad(set_to_none=True)
        metric = float(lpv)
        prob = math.exp(metric)
        top_tok = dec(int(lg.argmax()))
        run = store.add_run(prompt=f["prompt"], model=model_name, created=time.strftime("%Y-%m-%dT%H:%M:%S"),
                            position=len(f["toks"]) - 1, answer=dec(f["ans"]), answer_prob=prob, top_token=top_tok,
                            metric="log p(answer)", metric_value=metric, tags="capitals,experts")
        pushes = []
        for L in range(nL):
            g = S.grads[L].float()
            for e, (rows, y) in S.contrib.get(L, {}).items():
                pushes.append((float((y.float() * g[rows]).sum()), L, e))
        pushes.sort(key=lambda t: -abs(t[0]))
        for rank, (v, L, e) in enumerate(pushes, 1):
            store.add_link(run, store.component(model_name, "expert", L, e), "pushes_toward", v, rank=rank)
        active = {L: list(S.contrib.get(L, {}).keys()) for L in range(nL)}

        def metric_with(off):
            S.off = off
            v = float(logits(x)[0, -1].log_softmax(-1)[f["ans"]])
            S.off = {}
            return v

        tested = []
        for v, L, e in [p for p in pushes if p[0] > 0][:3]:
            drop = metric - metric_with({L: {e}})
            others = [o for o in active[L] if o != e]
            ctrl = [metric - metric_with({L: {o}}) for o in random.Random(L * 100 + e).sample(others, min(5, len(others)))]
            cm = sum(ctrl) / len(ctrl) if ctrl else 0.0
            cabs = sum(abs(c) for c in ctrl) / len(ctrl) if ctrl else 0.0
            cx = max(ctrl) if ctrl else 0.0
            pval = (1 + sum(c >= drop for c in ctrl)) / (1 + len(ctrl))
            verdict = ("causal: switching it off drops log p(answer) more than every other active expert of its layer "
                       "and by more than 3x their mean size [zero ablation, same layer]") if ctrl and drop > cx and drop > 3 * max(cabs, 1e-6) else \
                "not shown: the drop is not clearly bigger than switching off other active experts of its layer [zero ablation, same layer]"
            store.add_link(run, store.component(model_name, "expert", L, e), "confirmed_by", drop,
                           control_mean=cm, control_max=cx, controls=len(ctrl), p_value=pval, verdict=verdict)
            tested.append({"expert": f"{L}.{e}", "push": round(v, 4), "drop": round(drop, 4), "control_mean": round(cm, 4),
                           "control_max": round(cx, 4), "causal": verdict.startswith("causal")})
        link_summary.append({"prompt": f["prompt"], "answer": dec(f["ans"]), "p": round(prob, 4), "top": top_tok,
                             "top_pushes": [{"expert": f"{L}.{e}", "push": round(v, 4)} for v, L, e in pushes[:5]],
                             "tested": tested})
        log(f"{f['prompt']!r}: p({dec(f['ans'])!r})={prob:.3f}; top pushes {link_summary[-1]['top_pushes'][:3]}; "
            f"tested {[(t['expert'], t['drop'], t['control_mean'], t['causal']) for t in tested]}")
    store.db.commit()
    top_experts = store.top_components(kind="expert", top=5, limit=15, model=model_name)
    store.view_html(str(out / "viewer.html"), title=f"Experts in {model_name}: {len(lp_rows)} capital-city prompts")
    store.close()

    res = {"model": model_name, "dtype": str(dtype), "memory_gb": round(gb, 1), "layers": nL, "experts": E,
           "experts_per_token": K0, "weights": sum(p.numel() for p in model.parameters()),
           "patched_max_diff": diff, "sweep": sweep, "timing": timing, "routing": routing,
           "links": {"prompts": link_summary, "top_experts": top_experts},
           "data": {"held_tokens": a.held_chunks * CH, "facts": len(facts), "ioi": len(ioi)},
           "machine": {"platform": platform.platform(), "machine": platform.machine(), "torch": torch.__version__,
                       "threads": torch.get_num_threads()}, "seconds": round(time.time() - t0)}
    (out / "results.json").write_text(json.dumps(res, indent=1, default=str))
    Lr = [f"# Inside a real mixture-of-experts model: {model_name}", "",
          f"{nL} layers x {E} experts, {K0} per token as trained; {res['weights']:,} weights; {dtype} on "
          f"{platform.machine()} ({gb:.0f} GB), torch {torch.__version__}, {torch.get_num_threads()} threads, "
          f"{res['seconds']} s. Patched MoE forward matches the original to {diff:.1e}.", "",
          "| routing | experts per token | expert GFLOPs/token | perplexity | capitals | IOI | 1x64 ms | 8x128 ms | speed-up (8x128) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r, (n, t) in zip(sweep, timing.items()):
        Lr.append(f"| {n} | {r['experts_per_token']} | {r['expert_gflops_per_token']} | {r['ppl']} | {r['facts']:.1%} | "
                  f"{r['ioi_acc']:.1%} | {t['1x64']} | {t['8x128']} | {t['speedup_8x128']}x |")
    Lr += ["", f"Other work per token (attention, routers, unembedding): {other_gflops()} GFLOPs.", "",
           "Experts most often among the top 5 pushes toward the capital, across prompts:", "",
           "| expert | top-5 runs | tested | confirmed | mean push | mean drop |", "|---|---|---|---|---|---|"]
    for c in top_experts:
        Lr.append(f"| {c['name']} | {c['top_runs']} | {c['tested']} | {c['confirmed']} | {c['mean_push']:.3f} | "
                  f"{(c['mean_drop'] if c['mean_drop'] is not None else float('nan')):.3f} |")
    Lr += ["", "| layer | router entropy (max) | biggest load | smallest load |", "|---|---|---|---|"]
    for r in routing:
        Lr.append(f"| {r['layer']} | {r['router_entropy']} ({r['max_entropy']}) | {max(r['load']):.1%} | {min(r['load']):.1%} |")
    (out / "RESULTS.md").write_text("\n".join(Lr) + "\n")
    log(f"done in {res['seconds']}s -> {out}")


if __name__ == "__main__":
    main()

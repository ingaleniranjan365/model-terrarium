"""Steering GPT-2 small toward capital cities with a direction taken from traces, against two controls.

Follow-up to trace_guided_edit.py, same splits (same seeds and filters). There, GPT-2 small got 0% of the train
capitals prompts ("The capital of France is" -> its top next token is not " Paris") while getting most of the
held-out wordings right, so its steering step (correct minus wrong prompts) had no correct prompts to use. Here the
direction comes from the trace itself:

  S1 (trace): the average, over train prompts, of the gradient of log p(capital) with respect to the residual stream
     before layer L at the last position: the direction that most raises the right answer, which is what a trace's
     push measures. Unit length, scaled to alpha x the average residual-stream size at L.
  S2 (no trace): the average unembedding direction of the train capitals' tokens, minus the average over the whole
     vocabulary: "a capital city comes next", built from the answers alone. Same scaling.
  S3 (control): a random direction, same scaling, 3 seeds.

Layer and alpha are chosen on train prompts only, separately for each direction. Measured on held-out countries in
the train wordings, on train countries in held-out wordings, on both held out, and side effects: IOI accuracy with
the vector added at the last position, and wikitext-2 perplexity with it added at every position (worst case).
Writes results.json and RESULTS.md to --out.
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

from model_terrarium import edit
from trace_guided_edit import CAPITALS, FACT_HELD, FACT_TRAIN, IOI_HELD, IOI_TRAIN, NAMES, fmt

LAYERS = [2, 4, 6, 8, 10]
ALPHAS = [0.25, 0.5, 1.0, 2.0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tiny", action="store_true", help="check the code on a tiny random model (results mean nothing)")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    torch.set_grad_enabled(False)
    rng = random.Random(0)
    n_ioi, n_text, CH = 200, 32, 128
    if a.tiny:
        from model_terrarium.testing import tiny_lens
        model, model_name = tiny_lens(layers=4, d_model=64).model, "tiny"
        n_ioi, n_text, CH = 24, 4, 64
        text_ids = torch.randint(1, model.cfg.d_vocab, (CH * 80,), generator=torch.Generator().manual_seed(0)).tolist()
        bos = 0
    else:
        from transformer_lens import HookedTransformer
        model, model_name = HookedTransformer.from_pretrained("gpt2-small", device="cpu"), "gpt2-small"
        try:
            from datasets import load_dataset
            ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        except Exception as e:  # noqa: BLE001
            sys.exit(f"could not load wikitext-2: {e}")
        text = "".join(t for t in ds["text"] if t.strip())
        text_ids = model.tokenizer(text[:2_000_000])["input_ids"]
        bos = model.tokenizer.bos_token_id
    cfg = model.cfg
    layers = [L for L in LAYERS if L < cfg.n_layers]
    # the same held-out text chunks as trace_guided_edit.py (after its 32 train chunks)
    chunks = [torch.tensor([bos] + text_ids[i * (CH - 1):(i + 1) * (CH - 1)]) for i in range(32 + n_text)]
    text_held = chunks[32:32 + n_text] if not a.tiny else chunks[4:4 + n_text]

    def single(t):
        try:
            return int(model.to_single_token(t))
        except Exception:  # noqa: BLE001
            return None

    names = [n for n in NAMES if single(n) is not None]

    def ioi_set(templates, n):
        rows = []
        for i in range(n):
            tpl = templates[i % len(templates)]
            x, y = rng.sample(names, 2)
            if rng.random() < 0.5:
                p, right, wrong = fmt(tpl, A=x, B=y, S=y), x, y
            else:
                p, right, wrong = fmt(tpl, A=x, B=y, S=x), y, x
            rows.append({"toks": model.to_tokens(p)[0], "right": single(right), "wrong": single(wrong)})
        return rows

    ioi_set(IOI_TRAIN, n_ioi)            # drawn only to keep the random stream identical to trace_guided_edit.py
    ioi_held = ioi_set(IOI_HELD, n_ioi)
    caps = [(c, k) for c, k in CAPITALS if single(" " + k) is not None or a.tiny]
    order = list(range(len(caps))); random.Random(1).shuffle(order)
    n_tr = int(round(0.6 * len(caps)))
    tr_c, ho_c = [caps[i] for i in order[:n_tr]], [caps[i] for i in order[n_tr:]]

    def fact_set(countries, templates):
        rows = []
        for c, k in countries:
            for tpl in templates:
                p = fmt(tpl, C=c)
                ans = single(" " + k) if single(" " + k) is not None else int(model.to_tokens(" " + k)[0, 1])
                rows.append({"toks": model.to_tokens(p)[0], "ans": ans})
        return rows

    facts = {"train": fact_set(tr_c, FACT_TRAIN), "held_templates": fact_set(tr_c, FACT_HELD),
             "held_countries": fact_set(ho_c, FACT_TRAIN), "held_both": fact_set(ho_c, FACT_HELD)}
    full = edit.Pruned(model)

    def batches(rows, bs=32):
        for i in range(0, len(rows), bs):
            part = rows[i:i + bs]
            toks, last = edit.pad([r["toks"] for r in part])
            yield part, toks, last

    def at_last(L, vec):
        def make(last):
            def f(layer, x):
                if layer != L:
                    return x
                x = x.clone(); x[torch.arange(len(last)), last] += vec; return x
            return f
        return make

    def facts_eval(rows, steer=None):
        hit = []
        for part, toks, last in batches(rows):
            lg = full(toks, steer(last) if steer else None)
            hit.append(lg[torch.arange(len(part)), last].argmax(-1) == torch.tensor([p["ans"] for p in part]))
        return round(float(torch.cat(hit).float().mean()), 4)

    def ioi_eval(steer=None):
        lds = []
        for part, toks, last in batches(ioi_held):
            lg = full(toks, steer(last) if steer else None)
            idx = torch.arange(len(part))
            lds.append(lg[idx, last, torch.tensor([p["right"] for p in part])] -
                       lg[idx, last, torch.tensor([p["wrong"] for p in part])])
        return round(float((torch.cat(lds) > 0).float().mean()), 4)

    def ppl(steer_all=None):
        tot, n = 0.0, 0
        for i in range(0, len(text_held), 8):
            toks = torch.stack(text_held[i:i + 8])
            lg = full(toks, steer_all)
            tot += float(torch.nn.functional.cross_entropy(lg[:, :-1].reshape(-1, lg.shape[-1]),
                                                           toks[:, 1:].reshape(-1), reduction="sum"))
            n += toks[:, 1:].numel()
        return round(math.exp(tot / n), 3)

    # residual-stream size and the trace direction at each layer, from train prompts
    names_pre = [f"blocks.{L}.hook_resid_pre" for L in layers]
    norms = {L: [] for L in layers}
    grads = {L: [] for L in layers}
    for part, toks, last in batches(facts["train"], 16):
        store = {}

        def keep_g(g, hook):
            store[hook.name] = g.detach()

        def keep_a(x, hook):
            store["a_" + hook.name] = x.detach()

        model.reset_hooks()
        for n in names_pre:
            model.add_hook(n, keep_a, dir="fwd"); model.add_hook(n, keep_g, dir="bwd")
        try:
            with torch.enable_grad():
                lg = model(toks)
                idx = torch.arange(len(part))
                lp = lg[idx, last].log_softmax(-1)[idx, torch.tensor([p["ans"] for p in part])]
                model.zero_grad(set_to_none=True)
                lp.sum().backward()
        finally:
            model.reset_hooks()
        for L in layers:
            n = f"blocks.{L}.hook_resid_pre"
            grads[L].append(store[n][idx, last]); norms[L].append(store["a_" + n][idx, last].norm(dim=-1))
    size = {L: float(torch.cat(norms[L]).mean()) for L in layers}
    unit = lambda v: v / v.norm()  # noqa: E731
    dirs = {"trace": {L: unit(torch.cat(grads[L]).mean(0)) for L in layers}}
    W_U = model.W_U.detach()
    ans_ids = sorted({p["ans"] for p in facts["train"]})
    dU = unit(W_U[:, ans_ids].mean(1) - W_U.mean(1))
    dirs["unembed"] = {L: dU for L in layers}
    for s in range(3):
        g = torch.Generator().manual_seed(300 + s)
        r = unit(torch.randn(cfg.d_model, generator=g))
        dirs[f"random{s}"] = {L: r for L in layers}

    base = {"facts": {k: facts_eval(v) for k, v in facts.items()}, "ioi": ioi_eval(), "ppl": ppl()}
    print(f"[{time.strftime('%H:%M:%S')}] base {base}", flush=True)
    results = {}
    for name, dd in dirs.items():
        grid, best = [], None
        for L in layers:
            for alpha in ALPHAS:
                vec = alpha * size[L] * dd[L]
                tr = facts_eval(facts["train"], at_last(L, vec))
                grid.append({"layer": L, "alpha": alpha, "train": tr})
                if best is None or tr > best[0]:
                    best = (tr, L, alpha, vec)
        tr, L, alpha, vec = best
        res = {"layer": L, "alpha": alpha, "grid": grid,
               "facts": {k: facts_eval(v, at_last(L, vec)) for k, v in facts.items()},
               "ioi": ioi_eval(at_last(L, vec)),
               "ppl_every_position": ppl(lambda layer, x, L=L, vec=vec: x + vec if layer == L else x)}
        results[name] = res
        print(f"[{time.strftime('%H:%M:%S')}] {name}: layer {L} alpha {alpha} {res['facts']} ioi {res['ioi']} "
              f"ppl {res['ppl_every_position']}", flush=True)

    r = {"meta": {"model": model_name, "seconds": round(time.time() - t0, 1), "machine": platform.machine(),
                  "torch": torch.__version__, "rows": {k: len(v) for k, v in facts.items()},
                  "resid_size": {str(k): round(v, 2) for k, v in size.items()}},
         "base": base, "steer": results}
    json.dump(r, open(out / "results.json", "w"), indent=2)
    L = [f"# Steering toward capitals: {model_name}", "", f"Rows: {r['meta']['rows']}. Ran in {r['meta']['seconds']:.0f} s.",
         "", "| Direction | Layer | Scale | Train | Held-out countries | Held-out wording | Both | IOI | Perplexity "
         "(every position) |", "|---|---|---|---|---|---|---|---|---|",
         f"| none | — | — | {base['facts']['train']:.1%} | {base['facts']['held_countries']:.1%} | "
         f"{base['facts']['held_templates']:.1%} | {base['facts']['held_both']:.1%} | {base['ioi']:.1%} | {base['ppl']} |"]
    for name, x in results.items():
        f = x["facts"]
        L.append(f"| {name} | {x['layer']} | {x['alpha']} | {f['train']:.1%} | {f['held_countries']:.1%} | "
                 f"{f['held_templates']:.1%} | {f['held_both']:.1%} | {x['ioi']:.1%} | {x['ppl_every_position']} |")
    (out / "RESULTS.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()

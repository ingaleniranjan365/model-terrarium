"""Clean CPU timings for the cheaper GPT-2 small variants from trace_guided_edit.py.

trace_guided_edit.py timed each variant once, 7 runs in a row, while the machine did other work, so its milliseconds
are noisy (the full model measured 75 ms in one place and 99 ms in another). Here the same variants are rebuilt with
the same data, seeds and trace scores, then timed in interleaved rounds (every variant once per round, 15 rounds), on
one 64-token sequence and on a batch of 8 x 128 tokens, reporting the median and the spread. Held-out IOI and
capitals accuracy are recomputed as a check that the variants match the earlier run.
Writes results.json and RESULTS.md to --out.
"""
import argparse
import json
import platform
import random
import sys
import time
from pathlib import Path

import torch

from model_terrarium import edit
from trace_guided_edit import CAPITALS, FACT_HELD, FACT_TRAIN, IOI_HELD, IOI_TRAIN, NAMES, fmt

ROUNDS = 15


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tiny", action="store_true", help="check the code on a tiny random model (results mean nothing)")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    torch.set_grad_enabled(False)
    rng = random.Random(0)
    n_ioi, n_text, CH, rounds = 200, 32, 128, ROUNDS
    if a.tiny:
        from model_terrarium.testing import tiny_lens
        model, model_name = tiny_lens(layers=4, d_model=64).model, "tiny"
        n_ioi, n_text, CH, rounds = 24, 4, 64, 2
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
    nL, nH, dM = cfg.n_layers, cfg.n_heads, cfg.d_mlp
    chunks = [torch.tensor([bos] + text_ids[i * (CH - 1):(i + 1) * (CH - 1)]) for i in range(2 * n_text)]
    text_train, text_held = chunks[:n_text], chunks[n_text:]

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

    ioi_train, ioi_held = ioi_set(IOI_TRAIN, n_ioi), ioi_set(IOI_HELD, n_ioi)
    caps = [(c, k) for c, k in CAPITALS if single(" " + k) is not None or a.tiny]
    order = list(range(len(caps))); random.Random(1).shuffle(order)
    n_tr = int(round(0.6 * len(caps)))
    tr_c, ho_c = [caps[i] for i in order[:n_tr]], [caps[i] for i in order[n_tr:]]

    def fact_set(countries, templates):
        rows = []
        for c, k in countries:
            for tpl in templates:
                ans = single(" " + k) if single(" " + k) is not None else int(model.to_tokens(" " + k)[0, 1])
                rows.append({"toks": model.to_tokens(fmt(tpl, C=c))[0], "ans": ans})
        return rows

    fact_train = fact_set(tr_c, FACT_TRAIN)
    fact_held = fact_set(tr_c, FACT_HELD) + fact_set(ho_c, FACT_TRAIN) + fact_set(ho_c, FACT_HELD)

    def batches(rows, bs=32):
        for i in range(0, len(rows), bs):
            part = rows[i:i + bs]
            toks, last = edit.pad([r["toks"] for r in part])
            yield part, toks, last

    ref_batches = [(t, l) for _, t, l in batches(ioi_train + fact_train)]
    ref_batches += [(torch.stack(text_train[i:i + 8]), torch.full((len(text_train[i:i + 8]),), CH - 1))
                    for i in range(0, len(text_train), 8)]
    ref = edit.means(model, ref_batches)

    def task_scores(rows, kind):
        acc = {"head": [], "neuron": [], "layer": []}
        for part, toks, last in batches(rows, 16):
            if kind == "ioi":
                r = torch.tensor([p["right"] for p in part]); w = torch.tensor([p["wrong"] for p in part])
                metric = lambda lg, t, l, r=r, w=w: lg[torch.arange(len(l)), l, r] - lg[torch.arange(len(l)), l, w]  # noqa: E731
            else:
                ans = torch.tensor([p["ans"] for p in part])
                metric = lambda lg, t, l, ans=ans: lg[torch.arange(len(l)), l].log_softmax(-1)[torch.arange(len(l)), ans]  # noqa: E731
            s = edit.scores(model, [(toks, last)], metric, ref)
            for k in acc:
                acc[k].append(s[k])
        return {k: torch.cat(v) for k, v in acc.items()}

    def text_metric(lg, toks, last):
        return lg[:, :-1].log_softmax(-1).gather(-1, toks[:, 1:, None])[..., 0].mean(-1)

    s_ioi, s_fact = task_scores(ioi_train, "ioi"), task_scores(fact_train, "fact")
    s_text = {"head": [], "neuron": [], "layer": []}
    for i in range(0, len(text_train), 4):
        toks = torch.stack(text_train[i:i + 4])
        s = edit.scores(model, [(toks, torch.full((len(toks),), CH - 1))], text_metric, ref)
        for k in s_text:
            s_text[k].append(s[k])
    s_text = {k: torch.cat(v) for k, v in s_text.items()}

    def importance(*ss):
        return {k: sum(p / p.sum() for p in [s[k].abs().mean(0) for s in ss]) for k in ("head", "neuron", "layer")}

    imp = {"trace_task": importance(s_ioi, s_fact), "trace_general": importance(s_text)}

    def plan(kind, method, amount):
        n = {"head": nL * nH, "neuron": nL * dM, "layer": nL}[kind]
        k = amount if kind == "layer" else int(round(amount * n))
        idx = [int(i) for i in imp[method][kind].flatten().argsort()][:k]
        if kind == "layer":
            return edit.keep_plan(model, "layer", idx)
        w = nH if kind == "head" else dM
        return edit.keep_plan(model, kind, [(i // w, i % w) for i in idx])

    variants = {"full model": edit.Plan()}
    for f in (0.1, 0.2, 0.3):
        variants[f"heads -{f:.0%} (trace, tests)"] = plan("head", "trace_task", f)
    for f in (0.1, 0.25):
        variants[f"neurons -{f:.0%} (trace, tests)"] = plan("neuron", "trace_task", f)
        variants[f"neurons -{f:.0%} (trace, general)"] = plan("neuron", "trace_general", f)
    for k in (1, 2):
        variants[f"layers -{k} (trace, tests)"] = plan("layer", "trace_task", k)
    for k in (10, 11):
        variants[f"early exit after {k} layers"] = edit.Plan(exit_layer=min(k, nL))
    built = {name: edit.Pruned(model, p, ref) for name, p in variants.items()}

    def ioi_acc(P):
        hit = []
        for part, toks, last in batches(ioi_held):
            lg = P(toks); idx = torch.arange(len(part))
            hit.append(lg[idx, last, torch.tensor([p["right"] for p in part])] >
                       lg[idx, last, torch.tensor([p["wrong"] for p in part])])
        return round(float(torch.cat(hit).float().mean()), 4)

    def cap_acc(P):
        hit = []
        for part, toks, last in batches(fact_held):
            lg = P(toks)
            hit.append(lg[torch.arange(len(part)), last].argmax(-1) == torch.tensor([p["ans"] for p in part]))
        return round(float(torch.cat(hit).float().mean()), 4)

    inputs = {"1 x 64": torch.stack(text_held[:1])[:, :min(64, CH)], "8 x 128": torch.stack(text_held[:8])[:, :CH]}
    times = {name: {k: [] for k in inputs} for name in built}
    for P in built.values():          # warm up every variant on both inputs
        for x in inputs.values():
            P(x); P(x)
    for _ in range(rounds):
        for name, P in built.items():
            for k, x in inputs.items():
                t = time.perf_counter(); P(x); times[name][k].append((time.perf_counter() - t) * 1000)

    def q(v, p):
        v = sorted(v); return v[min(len(v) - 1, int(p * (len(v) - 1) + 0.5))]

    rows = []
    for name, P in built.items():
        row = {"variant": name, "params": P.params(), "ioi": ioi_acc(P), "capitals": cap_acc(P)}
        for k in inputs:
            v = times[name][k]
            row[k] = {"median": round(q(v, 0.5), 2), "p25": round(q(v, 0.25), 2), "p75": round(q(v, 0.75), 2)}
        rows.append(row)
        print(json.dumps(row), flush=True)
    full = rows[0]
    for r in rows:
        r["speedup_1x64"] = round(full["1 x 64"]["median"] / r["1 x 64"]["median"], 3)
        r["speedup_8x128"] = round(full["8 x 128"]["median"] / r["8 x 128"]["median"], 3)
    res = {"meta": {"model": model_name, "machine": platform.machine(), "torch": torch.__version__,
                    "threads": torch.get_num_threads(), "rounds": rounds, "seconds": round(time.time() - t0, 1)},
           "rows": rows}
    json.dump(res, open(out / "results.json", "w"), indent=2)
    L = [f"# CPU timings of trace-guided variants: {model_name}", "",
         f"{rounds} interleaved rounds on {platform.machine()} (torch {torch.__version__}, {torch.get_num_threads()} "
         "threads). Median and 25th-75th percentile, in ms.", "",
         "| Variant | Weights | IOI | Capitals | 1 x 64 | speed-up | 8 x 128 | speed-up |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['variant']} | {r['params']:,} | {r['ioi']:.1%} | {r['capitals']:.1%} | "
                 f"{r['1 x 64']['median']} ({r['1 x 64']['p25']}-{r['1 x 64']['p75']}) | {r['speedup_1x64']}x | "
                 f"{r['8 x 128']['median']} ({r['8 x 128']['p25']}-{r['8 x 128']['p75']}) | {r['speedup_8x128']}x |")
    (out / "RESULTS.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()

"""Data for the switchboard demo (space/): the six features that pushed GPT-2 small's answer hardest on each prompt,
and what it answers with every combination of them switched off.

Every state is measured: 2^6 = 64 runs per prompt, each next to the same number of random active features switched off
at the same layers (the average of 5 draws). Writes results.json and RESULTS.md to --out.
"""
import argparse
import json
import platform
import random
import time
from pathlib import Path

import torch

from model_terrarium import core, export

PROMPTS = [
    "The Eiffel Tower is in the city of",
    "When Mary and John went to the store, John gave a drink to",
    "The capital of Japan is",
    "The capital of France is",
    "1, 2, 3, 4,",
    "Monday, Tuesday, Wednesday,",
    "The opposite of hot is",
    "The quick brown fox jumps over the lazy",
    "The sun rises in the",
    "I went to the bank to deposit some",
    "To be or not to be, that is the",
    "She put the key in the lock and opened the",
    "def add(a, b): return a +",
    "Once upon a",
]
N_FEATURES, DRAWS, SHOWN = 6, 5, 6


def answers(lens, toks, feats, k: int = SHOWN):
    """The model's top answers as (text, token id, probability), and its whole distribution, with these features off."""
    hooks = core._ablate_hooks(lens, feats, -1)
    with torch.no_grad():
        logits = lens.model.run_with_hooks(toks, fwd_hooks=hooks) if hooks else lens.model(toks)
    p = logits[0, -1].softmax(-1)
    top = p.topk(k)
    return [(core._decode(lens, int(i)), int(i), float(v)) for v, i in zip(top.values, top.indices)], p


def active_features(lens, toks) -> dict[int, list[int]]:
    names = {lens.hook(L): L for L in lens.saes}
    with torch.no_grad():
        _, cache = lens.model.run_with_cache(toks, names_filter=lambda n: n in names)
        return {L: (lens.saes[L].encode(cache[name][:, -1])[0] > 0).nonzero().flatten().tolist() for name, L in names.items()}


def one(lens, prompt: str, preset: str) -> dict:
    tr = core.trace(lens, prompt, top_k=8)
    feats = [f for f in tr.top(200, by="attribution") if f.attribution > 0][:N_FEATURES]
    export.add_labels(tr, preset)
    toks, _ = core._tokens(lens, prompt)
    before, p0 = answers(lens, toks, [])
    target = int(p0.argmax())
    active = active_features(lens, toks)
    chosen = {f.key() for f in feats}
    rng = random.Random(0)
    states = []
    for mask in range(2 ** len(feats)):
        off = [f for i, f in enumerate(feats) if mask >> i & 1]
        top, p = answers(lens, toks, off)
        draws = []
        for _ in range(DRAWS if off else 0):
            pick = []
            for L in {f.layer for f in off}:
                pool = [i for i in active[L] if f"L{L}:{i}" not in chosen]
                pick += [core.Feature(L, i, 0.0, 0.0) for i in rng.sample(pool, min(len(pool), sum(f.layer == L for f in off)))]
            draws.append(float(answers(lens, toks, pick)[1][target]))
        # each answer with its probability now and with nothing switched off
        states.append({"top": [(text, round(v, 4), round(float(p0[i]), 4)) for text, i, v in top], "answer": round(float(p[target]), 4),
                       "random": round(sum(draws) / len(draws), 4) if draws else None})
    return {"prompt": prompt, "tokens": tr.tokens, "answer": before[0][0],
            "features": [{"layer": f.layer, "id": f.id, "activation": f.activation, "push": f.attribution, "label": f.label}
                         for f in feats],
            "layers": [{"layer": L["layer"], "active": L["active"], "unexplained": L["unexplained_variance"],
                        "push": round(sum(f.attribution for f in L["features"]), 3)} for L in tr.layers],
            "states": states}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--preset", default="gpt2-small")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    lens = core.load(a.preset)
    print(f"loaded {a.preset} and {len(lens.saes)} SAEs in {time.time() - t0:.0f}s", flush=True)
    runs = []
    for prompt in PROMPTS:
        t1 = time.time()
        r = one(lens, prompt, a.preset)
        runs.append(r)
        s = r["states"][-1]
        print(f"{prompt!r}: {r['answer']!r} {r['states'][0]['answer']} -> {s['answer']} with all {len(r['features'])} off "
              f"(random {s['random']}), then {s['top'][0]!r} ({time.time() - t1:.0f}s)", flush=True)
    meta = {"preset": a.preset, "date": time.strftime("%Y-%m-%d"), "machine": platform.machine(), "python": platform.python_version(),
            "torch": torch.__version__, "draws": DRAWS}
    (out / "results.json").write_text(json.dumps({"meta": meta, "runs": runs}, ensure_ascii=False))
    lines = [f"# Switchboard: {a.preset}, {meta['date']}", "",
             f"The {N_FEATURES} features that pushed each answer hardest, switched off together, next to as many random active",
             f"features at the same layers (average of {DRAWS} draws). Every combination is in results.json.", "",
             "| Prompt | Answer | Before | All switched off | Random instead | Top answer then |", "|---|---|---|---|---|---|"]
    for r in runs:
        s = r["states"][-1]
        lines.append(f"| {r['prompt']} | {r['answer']!r} | {r['states'][0]['answer']} | {s['answer']} | {s['random']} | {s['top'][0][0]!r} ({s['top'][0][1]}) |")
    (out / "RESULTS.md").write_text("\n".join(lines) + "\n")
    print((out / "RESULTS.md").read_text())


if __name__ == "__main__":
    main()

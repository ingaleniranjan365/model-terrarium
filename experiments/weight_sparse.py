"""Weight-sparse transformers have smaller circuits (Gao et al., OpenAI, 2025), at toy scale.

The paper trains transformers in which most weights are zero, then prunes each model to the smallest circuit that
still does a task, and finds circuits about 16 times smaller than in dense models of similar loss.

Here, on the copying task from induction_heads.py (random tokens with one stretch copied later), two 2-layer
attention-only transformers are trained: a dense one, and one whose weight matrices are forced to keep only the largest
10% of their entries (sparsity ramped in over the first half of training). Each is then pruned: weights are removed
smallest first until the copied-token loss rises above a threshold, and the number of weights left is the size of its
copying circuit. Claims checked:
  1. The sparse model still learns to copy.
  2. Its copying circuit needs far fewer weights than the dense model's.
  3. The circuit is necessary: removing only the circuit's weights breaks copying.

Writes results.json and RESULTS.md to --out.
"""
import argparse
import json
import platform
import time
from pathlib import Path

import torch

from induction_heads import make_model, per_pos_loss, sample

MATS = ("W_Q", "W_K", "W_V", "W_O")


def weights(model):
    return [(n, p) for n, p in model.named_parameters() if n.split(".")[-1] in MATS]


def apply_topk(model, keep):
    with torch.no_grad():
        for _, p in weights(model):
            flat = p.abs().flatten()
            k = max(1, int(keep * flat.numel()))
            thr = flat.kthvalue(flat.numel() - k + 1).values
            p.mul_((p.abs() >= thr).float())


def train(sparse, steps, seed, vocab, ctx, keep_final=0.1):
    gen = torch.Generator().manual_seed(2000 + seed)
    model = make_model(vocab, ctx, seed)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    dummy = torch.zeros(vocab, 1, dtype=torch.long)
    for step in range(steps):
        x, _ = sample(dummy, None, 64, ctx, gen)
        loss = per_pos_loss(model, x).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if sparse:
            keep = 1 - (1 - keep_final) * min(1.0, step / (steps / 2))
            apply_topk(model, keep)
    return model


def copy_loss(model, x, mask):
    with torch.no_grad():
        return float(per_pos_loss(model, x)[mask].mean())


def prune_to_circuit(model, x, mask, budget):
    """Remove weights smallest-first (by magnitude, across all attention matrices) while copied-token loss stays under
    `budget`. Returns the number of weights kept and the masks."""
    ws = weights(model)
    orig = {n: p.detach().clone() for n, p in ws}
    allv = torch.cat([p.abs().flatten() for _, p in ws])
    nz = allv[allv > 0].sort().values

    def set_thr(t):
        with torch.no_grad():
            for n, p in ws:
                p.copy_(orig[n] * (orig[n].abs() >= t))

    lo, hi = 0, len(nz) - 1          # index into nz: threshold = nz[i]; larger i = more pruning
    while lo < hi:
        mid = (lo + hi + 1) // 2
        set_thr(nz[mid])
        if copy_loss(model, x, mask) <= budget:
            lo = mid
        else:
            hi = mid - 1
    set_thr(nz[lo])
    kept = int(sum((p != 0).sum() for _, p in ws))
    circuit = {n: (p != 0) for n, p in ws}
    final = copy_loss(model, x, mask)
    # necessity: put everything back, then remove only the circuit's weights
    with torch.no_grad():
        for n, p in ws:
            p.copy_(orig[n] * (~circuit[n]))
    without = copy_loss(model, x, mask)
    with torch.no_grad():
        for n, p in ws:
            p.copy_(orig[n])
    return kept, final, without


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--tiny", action="store_true")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    vocab, ctx = 96, 64
    steps = 300 if a.tiny else a.steps
    seeds = 1 if a.tiny else a.seeds
    gen = torch.Generator().manual_seed(7)
    test, tmask = sample(torch.zeros(vocab, 1, dtype=torch.long), None, 256, ctx, gen)
    rows = []
    for seed in range(seeds):
        for sparse in (False, True):
            model = train(sparse, steps, seed, vocab, ctx)
            model.eval()
            total = int(sum(p.numel() for _, p in weights(model)))
            nonzero = int(sum((p != 0).sum() for _, p in weights(model)))
            base = copy_loss(model, test, tmask)
            budget = base + 0.3
            kept, final, without = prune_to_circuit(model, test, tmask, budget)
            rows.append({"seed": seed, "model": "sparse" if sparse else "dense", "attention_weights": total, "nonzero": nonzero,
                         "copied_loss": round(base, 4), "budget": round(budget, 4), "circuit_weights": kept,
                         "circuit_loss": round(final, 4), "loss_without_circuit": round(without, 4)})
            print(rows[-1], flush=True)
            if not sparse:
                dense_model = model
        d, sp = rows[-2], rows[-1]
        kept, final, without = prune_to_circuit(dense_model, test, tmask, sp["budget"])
        rows.append({**d, "model": "dense, pruned to the sparse model's loss", "budget": sp["budget"], "circuit_weights": kept,
                     "circuit_loss": round(final, 4), "loss_without_circuit": round(without, 4)})
        print(rows[-1], flush=True)
    res = {"meta": {"seconds": round(time.time() - t0, 1), "steps": steps, "seeds": seeds, "keep": 0.1,
                    "torch": torch.__version__, "machine": platform.machine()}, "rows": rows}
    json.dump(res, open(out / "results.json", "w"), indent=2)
    L = ["# Weight-sparse transformers have smaller circuits (Gao et al., OpenAI, 2025), at toy scale", "",
         f"2-layer attention-only transformers on the copying task, {steps} steps each, {seeds} seeds "
         f"({res['meta']['seconds']} s on {platform.machine()}). The sparse model keeps the largest 10% of each attention "
         "matrix. The circuit is what's left after removing weights smallest-first until the copied-token loss is 0.3 above "
         "the trained model's (chance is 4.56).", "",
         "| Seed | Model | Non-zero attention weights | Copied-token loss | Circuit size (weights) | Circuit's loss | Loss with only the circuit removed |",
         "|---|---|---|---|---|---|---|"]
    L += [f"| {r['seed']} | {r['model']} | {r['nonzero']:,} of {r['attention_weights']:,} | {r['copied_loss']} | {r['circuit_weights']:,} | {r['circuit_loss']} | {r['loss_without_circuit']} |" for r in rows]
    ratios, matched = [], []
    for s in range(seeds):
        sr = [r for r in rows if r["seed"] == s]
        ratios.append(sr[0]["circuit_weights"] / max(1, sr[1]["circuit_weights"]))
        matched.append(sr[2]["circuit_weights"] / max(1, sr[1]["circuit_weights"]))
    L += ["", f"Dense circuit ÷ sparse circuit: {', '.join(f'{x:.1f}×' for x in ratios)} with each pruned to its own loss; "
          f"{', '.join(f'{x:.1f}×' for x in matched)} with both pruned to the same loss (the paper: about 16× on its tasks, "
          "with node-level pruning on much larger models).", "", "## Caveats", "",
          "- Pruning here is by weight magnitude, a much cruder search than the paper's learned node masks; it gives an upper "
          "bound on circuit size for both models.",
          "- Embeddings, unembedding and layer norms aren't pruned or counted.",
          "- The paper compares models at matched loss. Here each model is pruned to 0.3 above its own loss, so if the "
          "sparse model's copied-token loss is clearly higher than the dense one's, the comparison flatters it.", ""]
    (out / "RESULTS.md").write_text("\n".join(L))
    print((out / "RESULTS.md").read_text())


if __name__ == "__main__":
    main()

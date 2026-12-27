"""Toy models of superposition (Elhage et al., Anthropic, 2022), reproduced at laptop scale.

A tiny model must squeeze n features into m < n dimensions and read them back out:
    h = W x            (W is m x n)
    x' = ReLU(Wᵀ h + b)
Each feature has an importance I_i = 0.9^i and is zero with probability S (its sparsity), otherwise uniform on [0, 1].
Loss = sum_i I_i (x_i - x'_i)^2.

The paper's claims checked here:
  1. Dense features (S = 0): the model keeps only the m most important features, at right angles, and drops the rest
     (like PCA).
  2. As features get sparser, the model represents more features than it has dimensions, in superposition: features
     share dimensions and interfere a little, because they are rarely active together.
  3. Features organise into simple geometries; with n = 5 and m = 2 they sit at the corners of a pentagon.
     "Dimensionality" D_i = ||W_i||^2 / sum_j (Ŵ_i · W_j)^2 measures the share of a dimension a feature gets:
     1 for its own dimension, 1/2 for an antipodal pair, 2/5 for a pentagon.

Writes results.json, RESULTS.md and superposition.png to --out.
"""
import argparse
import json
import platform
import time
from pathlib import Path

import torch


def train(n, m, sparsities, steps, batch, seed=0, lr=1e-3):
    """Train one model per sparsity at once (weights batched over the first dimension)."""
    torch.manual_seed(seed)
    k = len(sparsities)
    W = torch.nn.Parameter(torch.randn(k, m, n) * (1 / m) ** 0.5)
    b = torch.nn.Parameter(torch.zeros(k, n))
    imp = 0.9 ** torch.arange(n, dtype=torch.float32)
    S = torch.tensor(sparsities).view(k, 1, 1)
    opt = torch.optim.AdamW([W, b], lr=lr, weight_decay=0.0)
    losses = []
    for step in range(steps):
        x = torch.rand(k, batch, n) * (torch.rand(k, batch, n) >= S)
        h = torch.einsum("kmn,kbn->kbm", W, x)
        out = torch.relu(torch.einsum("kmn,kbm->kbn", W, h) + b[:, None, :])
        loss_k = (imp * (x - out) ** 2).sum(-1).mean(-1)
        opt.zero_grad(); loss_k.sum().backward(); opt.step()
        if step % max(1, steps // 20) == 0 or step == steps - 1:
            losses.append([step] + [round(float(v), 5) for v in loss_k])
    return W.detach(), b.detach(), losses


def analyse(W):
    """Per feature: norm, interference with other features, dimensionality."""
    k, m, n = W.shape
    out = []
    for i in range(k):
        w = W[i]                          # m x n, column j = feature j's direction
        norms = w.norm(dim=0)             # n
        unit = w / norms.clamp_min(1e-9)
        gram = unit.T @ w                 # (Ŵ_i · W_j)
        inter = (gram ** 2).sum(1) - torch.diagonal(gram) ** 2   # sum over j != i
        dim = norms ** 2 / (gram ** 2).sum(1).clamp_min(1e-9)
        rep = norms > 0.5
        out.append({"norms": norms.tolist(), "interference": inter.tolist(), "dimensionality": dim.tolist(),
                    "represented": int(rep.sum()), "in_superposition": int((rep & (inter > 0.1)).sum()),
                    "features_per_dimension": round(float((norms ** 2).sum() / m), 3)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=10_000)
    ap.add_argument("--tiny", action="store_true", help="a quick code check")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    steps = 300 if a.tiny else a.steps
    t0 = time.time()
    torch.set_num_threads(max(1, torch.get_num_threads()))

    # Experiment 1: n = 20 features into m = 5 dimensions, over sparsity
    sp = [0.0, 0.7, 0.9, 0.97, 0.99, 0.997]
    W1, b1, loss1 = train(20, 5, sp, steps, 1024)
    an1 = analyse(W1)
    # Experiment 2: n = 5 into m = 2, sparse: expect a pentagon
    sp2 = [0.0, 0.9, 0.95]
    W2, b2, loss2 = train(5, 2, sp2, steps, 1024, seed=1)
    an2 = analyse(W2)
    angles = []
    for i in range(len(sp2)):
        w = W2[i]
        ang = torch.rad2deg(torch.atan2(w[1], w[0])) % 360
        angles.append(sorted(round(float(v), 1) for v, nrm in zip(ang, w.norm(dim=0)) if nrm > 0.5))

    res = {"meta": {"seconds": round(time.time() - t0, 1), "steps": steps, "torch": torch.__version__, "machine": platform.machine()},
           "n20_m5": [{"sparsity": s, **{k: v for k, v in an.items() if k not in ("norms", "interference", "dimensionality")},
                       "norms": [round(x, 3) for x in an["norms"]], "dimensionality": [round(x, 3) for x in an["dimensionality"]],
                       "final_loss": loss1[-1][1 + i]} for i, (s, an) in enumerate(zip(sp, an1))],
           "n5_m2": [{"sparsity": s, "represented": an["represented"], "angles_deg": ang,
                      "dimensionality": [round(x, 3) for x in an["dimensionality"]]} for s, an, ang in zip(sp2, an2, angles)],
           "loss_curves": {"n20_m5": loss1, "n5_m2": loss2}}
    json.dump(res, open(out / "results.json", "w"), indent=2)

    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, axes = plt.subplots(2, len(sp), figsize=(3 * len(sp), 6))
        for i, s in enumerate(sp):
            g = (W1[i].T @ W1[i]).numpy()
            axes[0, i].imshow(g, cmap="RdBu", vmin=-1, vmax=1); axes[0, i].set_title(f"1−S = {1 - s:.3g}"); axes[0, i].axis("off")
            nr = an1[i]["norms"]; it = an1[i]["interference"]
            axes[1, i].barh(range(20), nr, color=["#c8102e" if v > 0.1 else "#111" for v in it]); axes[1, i].invert_yaxis()
            axes[1, i].set_xlim(0, 1.3); axes[1, i].set_yticks([])
        axes[0, 0].set_ylabel("WᵀW"); axes[1, 0].set_ylabel("‖W_i‖ (red = in superposition)")
        fig.suptitle("20 features into 5 dimensions: as features get sparser (right), more fit, in superposition")
        fig.tight_layout(); fig.savefig(out / "superposition.png", dpi=130); plt.close(fig)
        fig, axes = plt.subplots(1, len(sp2), figsize=(3.2 * len(sp2), 3.2))
        for i, s in enumerate(sp2):
            w = W2[i].numpy()
            for j in range(5):
                axes[i].plot([0, w[0, j]], [0, w[1, j]], "-o", color="#111")
            axes[i].set_aspect("equal"); axes[i].set_xlim(-1.3, 1.3); axes[i].set_ylim(-1.3, 1.3); axes[i].set_title(f"1−S = {1 - s:.2g}")
        fig.suptitle("5 features into 2 dimensions"); fig.tight_layout(); fig.savefig(out / "pentagon.png", dpi=130); plt.close(fig)
        pics = "Pictures: superposition.png, pentagon.png."
    except Exception as e:  # noqa: BLE001
        pics = f"No pictures ({e})."

    L = ["# Toy models of superposition (Elhage et al., Anthropic, 2022), reproduced", "",
         f"{steps} training steps per model, {res['meta']['seconds']} s on {platform.machine()}. {pics}", "",
         "## 20 features into 5 dimensions", "",
         "Feature density 1−S is the chance a feature is active. \"Represented\" = norm above 0.5. \"In superposition\" = "
         "represented and sharing space with other features (interference above 0.1).", "",
         "| Feature density | Represented (of 20) | In superposition | Features per dimension | Final loss |", "|---|---|---|---|---|"]
    L += [f"| {1 - d['sparsity']:.3g} | {d['represented']} | {d['in_superposition']} | {d['features_per_dimension']} | {d['final_loss']} |" for d in res["n20_m5"]]
    dense, sparse = res["n20_m5"][0], res["n20_m5"][-1]
    L += ["", "## 5 features into 2 dimensions", "", "| Feature density | Represented (of 5) | Angles of the represented features (degrees) | Dimensionality |", "|---|---|---|---|"]
    L += [f"| {1 - d['sparsity']:.2g} | {d['represented']} | {', '.join(str(x) for x in d['angles_deg'])} | {', '.join(str(x) for x in d['dimensionality'])} |" for d in res["n5_m2"]]
    pent = res["n5_m2"][-1]
    gaps = [((pent["angles_deg"][(i + 1) % len(pent["angles_deg"])] - pent["angles_deg"][i]) % 360) for i in range(len(pent["angles_deg"]))] if pent["angles_deg"] else []
    L += ["", "## What it shows", "",
          f"- Dense features: {dense['represented']} of 20 represented, {dense['in_superposition']} in superposition (the paper: the m = 5 most important, at right angles).",
          f"- Sparsest features: {sparse['represented']} of 20 represented, {sparse['features_per_dimension']} features per dimension (the paper: well above 1).",
          f"- 5 into 2, sparse: {pent['represented']} features represented, gaps between neighbours {', '.join(f'{g:.0f}°' for g in gaps)} "
          "(a regular pentagon has 72° gaps and dimensionality 0.4).", "",
          "## Caveats", "", "- One seed per setting; the paper sweeps many. A different seed can land in a different geometry.",
          "- The thresholds (0.5 for represented, 0.1 for interference) are this script's choices.", ""]
    (out / "RESULTS.md").write_text("\n".join(L))
    print((out / "RESULTS.md").read_text())


if __name__ == "__main__":
    main()

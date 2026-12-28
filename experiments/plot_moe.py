"""Charts for the mixture-of-experts report, from the three runs' results.json.

usage: python experiments/plot_moe.py GPT2_DIR TINY_DIR GRANITE_DIR OUT_DIR
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, MUTED, GRID = "#1f2933", "#6b7785", "#e3e7eb"
C = {"coactivation": "#0f766e", "trace": "#7c3aed", "random": "#9ca3af", "static": "#c2410c", "oracle": "#0369a1",
     "drop": "#a16207", "dense": INK}
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 150})


def gpt2(res, out):
    g = res["grid"]
    dense = res["dense"]
    series = {
        "co-activation experts": [r for r in g if r["kind"] == "experts" and r["grouping"] == "coactivation" and r["route"] == "router" and r["fill"] == "mean"],
        "trace-score experts": [r for r in g if r["kind"] == "experts" and r["grouping"] == "trace" and r["route"] == "router"],
        "random experts": [r for r in g if r["kind"] == "experts" and r["grouping"] == "random"],
        "co-activation, oracle routing": [r for r in g if r["route"] == "oracle"],
        "co-activation, drop instead of mean": [r for r in g if r["fill"] == "drop"],
        "static: same share removed for every token": [r for r in g if r["kind"] == "static"],
    }
    colours = [C["coactivation"], C["trace"], C["random"], C["oracle"], C["drop"], C["static"]]
    styles = ["-", "-", "-", ":", "--", "-"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, key, title, logy in ((axes[0], "ppl", "Held-out perplexity (lower is better)", True),
                                 (axes[1], "ioi_acc", "Name swaps (IOI) accuracy", False),
                                 (axes[2], "facts", "Capitals accuracy", False)):
        for (lab, rows), col, ls in zip(series.items(), colours, styles):
            rows = sorted(rows, key=lambda r: r["share"])
            ax.plot([100 * r["share"] for r in rows], [r[key] for r in rows], ls, color=col, marker="o", ms=4, label=lab)
        ax.axhline(dense[key], color=INK, lw=1, ls="--")
        ax.text(100 * max(r["share"] for r in g), dense[key], " dense", va="bottom", ha="right", color=INK, fontsize=8)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_xlabel("MLP neurons run per token (%)")
        if logy:
            ax.set_yscale("log")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.suptitle(f"GPT-2 small with its MLPs run as {res['experts']} experts: keep every weight, run a share per token",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(out / "gpt2-experts.png"); plt.close(fig)

    t = res["timing"]
    fig, ax = plt.subplots(figsize=(6.4, 4))
    ex = sorted([(v["mlp_share"], v) for n, v in t.items() if n.startswith("experts")], key=lambda x: x[0])
    st = sorted([(v["mlp_share"], v) for n, v in t.items() if n.startswith("static")], key=lambda x: x[0])
    dg = t["dense"]["gflops_per_token"]
    ax.plot([100 * s for s, _ in ex], [v["speedup_8x128"] for _, v in ex], "-o", color=C["coactivation"], label="experts, measured")
    ax.plot([100 * s for s, _ in st], [v["speedup_8x128"] for _, v in st], "-o", color=C["static"], label="static removal, measured")
    ax.plot([100 * s for s, _ in ex], [dg / v["gflops_per_token"] for _, v in ex], ":", color=MUTED, label="if time followed FLOPs")
    ax.axhline(1, color=INK, lw=1, ls="--")
    ax.set_xlabel("MLP neurons run per token (%)"); ax.set_ylabel("speed-up vs dense (8 x 128 tokens)")
    ax.set_title("Real CPU time, GPT-2 small", fontsize=10, loc="left", color=INK)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(out / "gpt2-speed.png"); plt.close(fig)


def tiny(res, out):
    runs = res["runs"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [1.6, 1]})
    cols = {"dense-512": C["random"], "moe-8x256": C["coactivation"], "dense-2048": C["static"]}
    labels = {"dense-512": "dense, 512 neurons (same compute)", "moe-8x256": "MoE, 8 x 256, top-2",
              "dense-2048": "dense, 2,048 neurons (same weights)"}
    for kind, col in cols.items():
        rs = [r for r in runs if r["kind"] == kind]
        steps = [c["step"] for c in rs[0]["curve"]]
        mean = [sum(r["curve"][i]["held"] for r in rs) / len(rs) for i in range(len(steps))]
        axes[0].plot(steps[1:], mean[1:], color=col, label=labels[kind])
    axes[0].set_xlabel("training step"); axes[0].set_ylabel("held-out loss")
    axes[0].set_title(f"Training from scratch on {res['source']} (mean of {res['seeds']} seeds)", fontsize=10, loc="left", color=INK)
    axes[0].legend(fontsize=8, frameon=False)
    s = res["summary"]
    ks = list(cols)
    axes[1].bar(range(3), [s[k]["held_mean"] for k in ks], yerr=[s[k]["held_sd"] for k in ks],
                color=[cols[k] for k in ks], capsize=4)
    lo = min(s[k]["held_mean"] for k in ks)
    hi = max(s[k]["held_mean"] for k in ks)
    axes[1].set_ylim(lo - 0.6 * (hi - lo + 0.01), hi + 0.4 * (hi - lo + 0.01))
    axes[1].set_xticks(range(3), ["dense 512", "MoE 8x256", "dense 2048"])
    axes[1].set_title("Final held-out loss", fontsize=10, loc="left", color=INK)
    fig.tight_layout(); fig.savefig(out / "tiny-training.png"); plt.close(fig)

    lay = res["inside"]["layers"]
    fig, ax = plt.subplots(figsize=(6, 2.6))
    im = ax.imshow([[100 * x for x in ly["load"]] for ly in lay], cmap="Greens", aspect="auto")
    ax.set_xlabel("expert"); ax.set_ylabel("layer"); ax.grid(False)
    ax.set_title("Share of routing slots per expert (%), held-out text", fontsize=10, loc="left", color=INK)
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout(); fig.savefig(out / "tiny-load.png"); plt.close(fig)


def granite(res, out):
    sw = res["sweep"]
    tm = list(res["timing"].values())
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    tk = [(r, t) for r, t in zip(sw, tm) if r["mode"] == "topk"]
    tp = [(r, t) for r, t in zip(sw, tm) if r["mode"] == "topp"]
    for ax, key, title in ((axes[0], "ppl", "Held-out perplexity"), (axes[1], "facts", "Capitals accuracy")):
        ax.plot([r["experts_per_token"] for r, _ in tk], [r[key] for r, _ in tk], "-o", color=C["coactivation"], label="top-k")
        ax.plot([r["experts_per_token"] for r, _ in tp], [r[key] for r, _ in tp], "s", color=C["trace"], label="adaptive top-p")
        for i, (r, _) in enumerate(tp):
            ax.annotate(f"p={r['p']}", (r["experts_per_token"], r[key]), fontsize=7, color=C["trace"],
                        xytext=[(4, 4), (-34, 8), (4, -12)][i % 3], textcoords="offset points")
        ax.set_xlabel("experts run per token (of 32; trained with 8)")
        ax.set_title(title, fontsize=10, loc="left", color=INK)
    axes[0].set_yscale("log"); axes[0].legend(fontsize=8, frameon=False)
    axes[2].plot([r["experts_per_token"] for r, _ in tk], [t["speedup_8x128"] for _, t in tk], "-o", color=C["coactivation"], label="measured, 8 x 128")
    tot0 = tk[0][0]["expert_gflops_per_token"] + tk[0][0]["other_gflops_per_token"]
    axes[2].plot([r["experts_per_token"] for r, _ in tk],
                 [tot0 / (r["expert_gflops_per_token"] + r["other_gflops_per_token"]) for r, _ in tk], ":", color=MUTED,
                 label="if time followed FLOPs")
    axes[2].plot([r["experts_per_token"] for r, _ in tp], [t["speedup_8x128"] for _, t in tp], "s", color=C["trace"])
    axes[2].axhline(1, color=INK, lw=1, ls="--")
    axes[2].set_xlabel("experts run per token"); axes[2].set_title("Speed-up vs top-8 (CPU)", fontsize=10, loc="left", color=INK)
    axes[2].legend(fontsize=8, frameon=False)
    fig.suptitle(f"{res['model'].split('/')[-1]}: keep every weight, run fewer experts at inference", x=0.01, ha="left",
                 fontsize=11, color=INK)
    fig.tight_layout(); fig.savefig(out / "granite-fewer-experts.png"); plt.close(fig)

    rt = res["routing"]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    im = ax.imshow([[100 * x for x in r["load"]] for r in rt], cmap="Greens", aspect="auto")
    ax.set_xlabel("expert"); ax.set_ylabel("layer"); ax.grid(False)
    ax.set_title("Share of routing slots per expert (%), held-out text (even would be 3.1%)", fontsize=10, loc="left", color=INK)
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout(); fig.savefig(out / "granite-load.png"); plt.close(fig)


def main():
    g, t, gr, out = (Path(x) for x in sys.argv[1:5])
    out.mkdir(parents=True, exist_ok=True)
    for fn, d in ((gpt2, g), (tiny, t), (granite, gr)):
        if (d / "results.json").exists():
            fn(json.loads((d / "results.json").read_text()), out)
    print("wrote", sorted(p.name for p in out.glob("*.png")))


if __name__ == "__main__":
    main()

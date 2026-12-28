"""Charts for the trace-guided edits report, from trace_guided_edit.py's results.json.

usage: python experiments/plot_trace_guided_edit.py results.json out_dir
"""
import json
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COL = {"trace_task": "#1f6f8b", "trace_general": "#7a5195", "magnitude": "#d17a22", "random": "#888888"}
LAB = {"trace_task": "trace scores (tests)", "trace_general": "trace scores (general text)",
       "magnitude": "weight magnitude", "random": "random (3 seeds, range)"}


def series(rows, method, key):
    xs = sorted({r["frac"] for r in rows})
    if method == "random":
        out = []
        for x in xs:
            vals = [key(r) for r in rows if r["frac"] == x and r["method"].startswith("random")]
            out.append((x, statistics.mean(vals), min(vals), max(vals)))
        return out
    return [(r["frac"], key(r), None, None) for r in sorted(rows, key=lambda r: r["frac"]) if r["method"] == method]


def panel(ax, rows, key, title, base, log=False):
    for m in ("trace_task", "trace_general", "magnitude", "random"):
        s = series(rows, m, key)
        if not s:
            continue
        xs = [0] + [p[0] for p in s]; ys = [base] + [p[1] for p in s]
        ax.plot(xs, ys, marker="o", ms=3, lw=1.8, color=COL[m], label=LAB[m])
        if m == "random":
            ax.fill_between(xs, [base] + [p[2] for p in s], [base] + [p[3] for p in s], color=COL[m], alpha=0.18, lw=0)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("share removed")
    if log:
        ax.set_yscale("log")
    ax.grid(alpha=0.25)


def main() -> None:
    r = json.load(open(sys.argv[1]))
    out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    b = r["base"]
    for kind, label in (("head", "attention heads"), ("neuron", "MLP neurons"), ("layer", "whole layers")):
        rows = r["curves"][kind]
        fig, axs = plt.subplots(1, 3, figsize=(12.5, 3.6))
        panel(axs[0], rows, lambda c: c["ioi"]["acc"], "IOI accuracy (held-out templates)", b["ioi"]["acc"])
        panel(axs[1], rows, lambda c: c["facts"], "capitals accuracy (held-out)", b["facts"])
        panel(axs[2], rows, lambda c: c["ppl"], "wikitext-2 perplexity (log scale, lower is better)", b["ppl"], log=True)
        axs[0].set_ylim(0, 1.02); axs[1].set_ylim(0, max(0.05, b["facts"] * 1.3))
        axs[0].legend(fontsize=7.5, loc="lower left")
        fig.suptitle(f"Removing {label} from GPT-2 small, least important first", fontsize=11)
        fig.tight_layout()
        fig.savefig(out / f"prune-{kind}.png", dpi=150)
        plt.close(fig)

    # cost: weights and CPU time against held-out task accuracy, for trace-ranked removal
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    for kind, mk in (("head", "o"), ("neuron", "s"), ("layer", "^")):
        rows = [c for c in r["curves"][kind] if c["method"] == "trace_task"]
        ax.scatter([c["ms"] for c in rows], [(c["ioi"]["acc"] + c["facts"]) / 2 for c in rows], marker=mk,
                   label=f"{kind}s removed (trace scores)", s=28)
    ex = [e for e in r["exits"] if "ms" in e]
    ax.scatter([e["ms"] for e in ex], [(e["ioi"]["acc"] + e["facts"]) / 2 for e in ex], marker="x", color="k",
               label="early exit (fewer layers run)")
    ax.scatter([b["ms"]], [(b["ioi"]["acc"] + b["facts"]) / 2], marker="*", s=140, color="#c0392b", label="full model")
    ax.set_xlabel("CPU time for one 64-token pass (ms)")
    ax.set_ylabel("mean held-out accuracy (IOI, capitals)")
    ax.grid(alpha=0.25); ax.legend(fontsize=7.5)
    fig.tight_layout(); fig.savefig(out / "cost.png", dpi=150); plt.close(fig)

    # fine-tuning arms
    arms = ["most_involved", "least_involved", "random", "full"]
    cells = [("train", "train"), ("held_templates", "same facts,\nnew wording"),
             ("held_countries", "new countries"), ("held_both", "new countries,\nnew wording")]
    fig, axs = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw={"width_ratios": [3, 1.2]})
    w = 0.2
    base_cells = b["facts_cells"]
    for i, (c, lab) in enumerate(cells):
        axs[0].plot([i - 0.45, i + 0.45], [base_cells[c]] * 2, color="k", lw=1, ls="--")
    for j, arm in enumerate(arms):
        rows = [f for f in r["finetune"] if f["arm"] == arm]
        for i, (c, _) in enumerate(cells):
            vals = [f["facts_cells"][c] for f in rows]
            x = i + (j - 1.5) * w
            axs[0].bar(x, statistics.mean(vals), w * 0.9, color=["#1f6f8b", "#9bbcc9", "#888888", "#d17a22"][j],
                       label=arm.replace("_", " ") if i == 0 else None)
            axs[0].errorbar(x, statistics.mean(vals), yerr=[[statistics.mean(vals) - min(vals)],
                                                              [max(vals) - statistics.mean(vals)]], color="k", lw=0.8)
    axs[0].set_xticks(range(len(cells))); axs[0].set_xticklabels([c[1] for c in cells], fontsize=8.5)
    axs[0].set_ylabel("capitals accuracy"); axs[0].set_title("Fine-tuning on train capitals (dashed: before)", fontsize=10)
    axs[0].legend(fontsize=7.5); axs[0].grid(alpha=0.25, axis="y")
    for j, arm in enumerate(arms):
        vals = [f["ppl"] for f in r["finetune"] if f["arm"] == arm]
        axs[1].bar(j, statistics.mean(vals), 0.7, color=["#1f6f8b", "#9bbcc9", "#888888", "#d17a22"][j])
    axs[1].axhline(b["ppl"], color="k", ls="--", lw=1)
    axs[1].set_xticks(range(len(arms))); axs[1].set_xticklabels([a.replace("_", "\n") for a in arms], fontsize=8)
    axs[1].set_title("perplexity after (side effect)", fontsize=10); axs[1].grid(alpha=0.25, axis="y")
    lo = min(b["ppl"], min(f["ppl"] for f in r["finetune"]))
    axs[1].set_ylim(lo * 0.95, max(f["ppl"] for f in r["finetune"]) * 1.03)
    fig.tight_layout(); fig.savefig(out / "finetune.png", dpi=150); plt.close(fig)

    # score check: estimated vs real mean-ablation effect, per head
    fig, ax = plt.subplots(figsize=(4.6, 3.8))
    for kind, col in (("ioi", "#1f6f8b"), ("fact", "#d17a22")):
        if "points" in r["check"][kind]:
            p = r["check"][kind]["points"]
            ax.scatter([q[0] for q in p], [q[1] for q in p], s=9, color=col, alpha=0.7,
                       label=f"{kind} (Spearman {r['check'][kind]['spearman_abs']})")
    lim = ax.get_xlim()
    ax.plot(lim, lim, color="k", lw=0.8, ls=":")
    ax.set_xlabel("trace estimate (mean |effect|)"); ax.set_ylabel("real mean ablation (mean |effect|)")
    ax.set_title("Heads: estimate vs real", fontsize=10); ax.legend(fontsize=7.5); ax.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(out / "score-check.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()

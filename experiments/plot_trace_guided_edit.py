"""Charts for the trace-guided edits report, from trace_guided_edit.py's results.json.

usage: python experiments/plot_trace_guided_edit.py results.json out_dir [latency_results.json [steer_results.json]]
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

    # cost: clean interleaved timings (trace_guided_latency.py) when given, against held-out accuracy
    if len(sys.argv) > 3:
        lat = json.load(open(sys.argv[3]))["rows"]
        fig, ax = plt.subplots(figsize=(8.6, 4.6))
        ys = list(range(len(lat)))[::-1]
        for y, row in zip(ys, lat):
            full = row["variant"] == "full model"
            ax.barh(y, row["speedup_8x128"] - 1, left=1, color="#c0392b" if full else "#1f6f8b", height=0.6)
            ax.text(max(row["speedup_8x128"], 1) + 0.004, y, f"IOI {row['ioi']:.0%}, capitals {row['capitals']:.0%}",
                    va="center", fontsize=7.5)
        ax.set_yticks(ys); ax.set_yticklabels([row["variant"] for row in lat], fontsize=8)
        ax.set_xlim(0.99, 1.25)
        ax.set_xlabel("CPU speed-up on 8 x 128 tokens (median of 15 interleaved rounds)")
        ax.set_title("How much faster the trace-guided variants are, and what they keep", fontsize=10)
        ax.grid(alpha=0.25, axis="x")
        fig.tight_layout(); fig.savefig(out / "cost.png", dpi=150); plt.close(fig)

    # steering (trace_guided_steer.py) when given
    if len(sys.argv) > 4:
        st_ = json.load(open(sys.argv[4]))
        rows = [("none", st_["base"]["facts"], st_["base"]["ioi"], st_["base"]["ppl"])]
        for name in ("trace", "unembed", "random0", "random1", "random2"):
            x = st_["steer"][name]
            rows.append((name, x["facts"], x["ioi"], x["ppl_every_position"]))
        cells2 = [("train", "train"), ("held_countries", "new countries"), ("held_templates", "new wording"),
                  ("held_both", "both new")]
        fig, axs = plt.subplots(1, 2, figsize=(12, 4.3), gridspec_kw={"width_ratios": [3, 1.4]})
        cols = ["#444444", "#1f6f8b", "#d17a22", "#bbbbbb", "#aaaaaa", "#999999"]
        labs = ["no steering", "trace direction", "answer-token direction", "random 1", "random 2", "random 3"]
        w = 0.13
        for j, (name, f, ioi, pp) in enumerate(rows):
            for i, (c, _) in enumerate(cells2):
                axs[0].bar(i + (j - 2.5) * w, f[c], w * 0.92, color=cols[j], label=labs[j] if i == 0 else None)
        axs[0].set_xticks(range(len(cells2))); axs[0].set_xticklabels([c[1] for c in cells2])
        axs[0].set_ylabel("capitals accuracy"); axs[0].legend(fontsize=7, ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.1))
        axs[0].set_title("Steering on capitals questions (layer and scale chosen on train)", fontsize=10)
        axs[0].grid(alpha=0.25, axis="y")
        axs[1].bar(range(len(rows)), [r_[2] for r_ in rows], color=cols)
        axs[1].set_xticks(range(len(rows))); axs[1].set_xticklabels(["none", "trace", "answer", "r1", "r2", "r3"],
                                                                    fontsize=8)
        axs[1].set_ylim(0, 1.05); axs[1].set_title("side effect: IOI accuracy if always on", fontsize=10)
        axs[1].grid(alpha=0.25, axis="y")
        fig.tight_layout(); fig.savefig(out / "steering.png", dpi=150); plt.close(fig)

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
    axs[1].set_yscale("log")
    for j, arm in enumerate(arms):
        v = statistics.mean(f["ppl"] for f in r["finetune"] if f["arm"] == arm)
        axs[1].text(j, v * 1.15, f"{v:,.0f}", ha="center", fontsize=8)
    axs[1].set_title("perplexity after, log scale (dashed: before)", fontsize=10); axs[1].grid(alpha=0.25, axis="y")
    axs[1].set_ylim(30, max(f["ppl"] for f in r["finetune"]) * 4)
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

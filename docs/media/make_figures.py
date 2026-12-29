"""Draw the README's figures from real run data in docs/media/data/ and results/.

    uv run python docs/media/make_figures.py      # writes docs/media/*.png

- trace-eiffel.png: one trace (experiments/first_traces.py, 23 Dec 2026): per layer, how hard the SAE features pushed
  toward GPT-2 small's answer " London", and the proof that switched the top five off.
- ioi-heads.png: all 144 heads on the 32 name-swap prompts (experiments/ioi_head_checks.py, run r23, 28 Dec 2026),
  mean-ablated, with the heads Wang et al. (2022) named.
- otel-trace.png: the same Eiffel trace sent through the real OpenTelemetry exporter (in-memory, no collector), drawn
  the way Jaeger lays a trace out, with layer lengths estimated from experiments/time_layers.py on an Intel Mac.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "docs" / "media"
DATA = OUT / "data"

INK, GREY, RULE = "#101418", "#5B6470", "#E3E6EA"
TOWARD, AGAINST, AMBER = "#0B8F8C", "#C2185B", "#D99A1E"
plt.rcParams.update({"font.family": ["Inter", "DejaVu Sans"], "font.size": 12, "text.color": INK,
                     "axes.edgecolor": RULE, "axes.labelcolor": INK, "xtick.color": GREY, "ytick.color": GREY,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.facecolor": "white"})


def short(label: str | None, n: int = 46) -> str:
    label = (label or "(no label)").strip()
    return label if len(label) <= n else label[: n - 1].rstrip() + "…"


def trace_eiffel():
    r = json.loads((DATA / "eiffel-trace.json").read_text())["result"]
    layers = r["trace"]["layers"]
    fig = plt.figure(figsize=(13, 8), dpi=150)
    ax = fig.add_axes([0.08, 0.21, 0.38, 0.64])
    ys = list(range(len(layers)))[::-1]
    for y, L in zip(ys, layers):
        pos = sum(f["attribution"] for f in L["features"] if f["attribution"] > 0)
        neg = sum(f["attribution"] for f in L["features"] if f["attribution"] < 0)
        ax.barh(y, pos, color=TOWARD, height=0.62)
        ax.barh(y, neg, color=AGAINST, height=0.62)
    ax.axvline(0, color=INK, lw=1)
    ax.set_yticks(ys, [f"layer {L['layer']}" for L in layers])
    ax.set_xlabel('push toward " London" (sum over the layer\'s top features)')
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.6, len(layers) - 0.4)
    fig.text(0.08, 0.94, "One trace: why GPT-2 small says \u201cLondon\u201d", fontsize=20, weight="bold")
    fig.text(0.08, 0.905, "\u201cThe Eiffel Tower is in the city of\u201d \u2192 \" London\" 8.1%, \" Paris\" 6.9%. "
             "Teal pushes toward London, magenta away.", color=GREY)
    # right: strongest pushing feature per layer, with the count of active features
    x0 = 0.50
    fig.text(x0, 0.86, "top push", color=GREY, fontsize=11)
    fig.text(x0 + 0.075, 0.86, "its Neuronpedia label (a hypothesis)", color=GREY, fontsize=11)
    fig.text(0.965, 0.86, "active", color=GREY, fontsize=11, ha="right")
    top5 = set(r["proof"]["features"])
    for i, L in enumerate(layers):
        f = max(L["features"], key=lambda f: f["attribution"])
        yf = 0.85 - (i + 0.62) * (0.64 / len(layers))
        hot = f"L{f['layer']}:{f['id']}" in top5
        fig.text(x0, yf, f"{f['attribution']:+.2f}", color=TOWARD if f["attribution"] > 0 else AGAINST,
                 weight="bold" if hot else "normal")
        fig.text(x0 + 0.075, yf, ("\u25cf " if hot else "") + short(f["label"], 44),
                 color=INK if hot else GREY, weight="bold" if hot else "normal")
        fig.text(0.965, yf, str(L["active"]), ha="right", color=GREY)
    p = r["proof"]
    fig.text(0.08, 0.085, f"Proof: switching off the five features marked \u25cf drops \" London\" from "
             f"{p['probability_before']:.3f} to {p['probability_after']:.3f}, and \" Paris\" becomes the top answer.\n"
             f"Five random active features, 10 times: \" London\" rose by {-p['control_drop_mean']:.3f} on average.",
             fontsize=12, wrap=True)
    fig.text(0.08, 0.03, "Data: experiments/first_traces.py on an Intel Mac CPU, 23 Dec 2026 "
             "(docs/media/data/eiffel-trace.json).", fontsize=10, color=GREY)
    fig.savefig(OUT / "trace-eiffel.png")
    plt.close(fig)


ROLES = {"9.9": "name mover", "9.6": "name mover", "10.0": "name mover", "10.7": "negative name mover",
         "11.10": "negative name mover", "7.3": "S-inhibition", "7.9": "S-inhibition", "8.6": "S-inhibition",
         "8.10": "S-inhibition", "5.5": "induction", "6.9": "induction", "0.1": "duplicate token",
         "3.0": "duplicate token", "2.2": "previous token", "4.11": "previous token"}


def ioi_heads():
    d = json.loads((ROOT / "results" / "2026-12-28" / "ioi_head_checks.json").read_text())
    import numpy as np
    m = np.zeros((12, 12))
    for h in d["heads"]:
        L, H = map(int, h["head"].split("."))
        m[L, H] = h["mean"]
    lim = float(np.abs(m).max())
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("mt", [AGAINST, "#F7F7F8", TOWARD])
    fig = plt.figure(figsize=(12, 7.6), dpi=150)
    ax = fig.add_axes([0.07, 0.13, 0.50, 0.72])
    im = ax.imshow(m, cmap=cmap, vmin=-lim, vmax=lim, origin="upper")
    ax.set_xticks(range(12)); ax.set_yticks(range(12))
    ax.set_xlabel("head"); ax.set_ylabel("layer")
    for name, role in ROLES.items():
        L, H = map(int, name.split("."))
        ax.add_patch(Rectangle((H - 0.5, L - 0.5), 1, 1, fill=False, ec=INK, lw=1.6))
    L, H = 0, 9
    ax.add_patch(Rectangle((H - 0.5, L - 0.5), 1, 1, fill=False, ec=AMBER, lw=2.4, ls="--"))
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("drop in logit diff (right name \u2212 wrong name) when mean-ablated")
    fig.text(0.07, 0.93, "Which of GPT-2 small's 144 heads matter for \u201cJohn gave a drink to \u2026 Mary\u201d", fontsize=18,
             weight="bold")
    fig.text(0.07, 0.895, f"32 prompts, each head replaced by its average (mean ablation). The whole logit difference "
             f"averages {d['mean_logit_diff']:.2f}.", color=GREY)
    x0 = 0.66
    rows = [("Outlined", "a head in Wang et al. (2022)'s circuit"), ("9.9, 9.6, 10.0", "name movers: copy the right name. Pale here:\nthe rest of the model makes up for them"),
            ("7.3, 7.9, 8.6, 8.10", "S-inhibition: say \u201cnot John\u201d"),
            ("10.7, 11.10", "negative name movers: push back"),
            ("Dashed (0.9)", "looked decisive when zeroed (\u22123.02);\nmean-ablated it barely matters (\u22120.04)")]
    y = 0.83
    for a, b in rows:
        fig.text(x0, y, a, weight="bold", fontsize=12, va="top")
        fig.text(x0, y - 0.034, b, color=GREY, fontsize=11, va="top", linespacing=1.45)
        y -= 0.092 + 0.034 * b.count("\n")
    fig.text(0.07, 0.02, "Data: experiments/ioi_head_checks.py, run r23 on an Intel Mac CPU, 28 Dec 2026. "
             "Report: docs/reports/2026-12-28-ioi-head-0-9.md", fontsize=10, color=GREY)
    fig.savefig(OUT / "ioi-heads.png")
    plt.close(fig)


def otel_trace():
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from model_terrarium.core import Feature, Trace
    from model_terrarium.export import to_otel
    import inspect
    r = json.loads((DATA / "eiffel-trace.json").read_text())["result"]["trace"]
    fields = inspect.signature(Feature).parameters
    layers = [{**L, "features": [Feature(**{k: v for k, v in f.items() if k in fields}) for f in L["features"]]}
              for L in r["layers"]]
    t = Trace(r["prompt"], r["tokens"], [tuple(p) for p in r["prediction"]], r["target"], layers)
    exp = InMemorySpanExporter()
    to_otel(t, None, model="gpt2-small", exporter=exp,
            timings=str(DATA / "layer_timings_gpt2-small_intel-mac.json"))
    spans = sorted(exp.get_finished_spans(), key=lambda s: (s.parent is not None, s.start_time))
    t0 = spans[0].start_time
    total = (spans[0].end_time - t0) / 1e6
    fig = plt.figure(figsize=(14, 7.4), dpi=150)
    ax = fig.add_axes([0.10, 0.12, 0.50, 0.74])
    for i, s in enumerate(spans):
        st, du = (s.start_time - t0) / 1e6, (s.end_time - s.start_time) / 1e6
        ax.barh(i, du, left=st, color=INK if s.parent is None else TOWARD, height=0.6)
        ax.text(-total * 0.02, i, ("" if s.parent is None else "   ") + s.name, ha="right", va="center", fontsize=11)
        ax.text(st + du + total * 0.01, i, f"{du:.1f} ms", va="center", fontsize=9, color=GREY)
    ax.set_yticks([]); ax.invert_yaxis(); ax.set_xlim(0, total * 1.12)
    ax.set_xlabel("ms (layer lengths estimated from a 100-prompt CPU benchmark, not measured for this request)")
    fig.text(0.02, 0.93, "The same trace as OpenTelemetry spans, laid out like Jaeger", fontsize=18, weight="bold")
    fig.text(0.02, 0.895, "service model-terrarium \u00b7 one root span \u201cforward\u201d \u00b7 one child span per layer",
             color=GREY)
    s7 = next(s for s in spans if s.name == "layer 7")
    keys = ["model_terrarium.layer", "model_terrarium.active_features", "model_terrarium.unexplained_variance",
            "model_terrarium.attribution_sum", "model_terrarium.top_feature.id", "model_terrarium.top_feature.attribution",
            "model_terrarium.top_feature.label", "model_terrarium.timing", "model_terrarium.timing_source"]
    fig.text(0.66, 0.84, "layer 7 \u00b7 tags", weight="bold", fontsize=13)
    y = 0.80
    for k in keys:
        v = s7.attributes.get(k)
        if v is None:
            continue
        if isinstance(v, float):
            v = f"{v:.4g}"
        v = short(str(v), 40)
        fig.text(0.66, y, k.replace("model_terrarium.", ""), color=GREY, fontsize=10.5, family="DejaVu Sans Mono")
        fig.text(0.66, y - 0.028, v, fontsize=11)
        y -= 0.068
    fig.text(0.66, y - 0.01, f"+ {len(s7.events)} events, one per feature", color=GREY, fontsize=10.5)
    fig.savefig(OUT / "otel-trace.png")
    plt.close(fig)


if __name__ == "__main__":
    trace_eiffel()
    ioi_heads()
    otel_trace()
    print("wrote", *(p.name for p in sorted(OUT.glob("*.png"))))

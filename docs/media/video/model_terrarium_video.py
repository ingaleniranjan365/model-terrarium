"""model-terrarium explained in about three minutes: one real trace, its proof, the name-swap heads, the head 0.9 lesson,
and where the results go. Every number is from a published run:

- Eiffel Tower trace and proof: experiments/first_traces.py, 23 Dec 2026 (docs/media/data/eiffel-trace.json).
- Name-swap heads and head 0.9: experiments/ioi_head_checks.py, run r23, 28 Dec 2026
  (results/2026-12-28/ioi_head_checks.json; docs/reports/2026-12-28-ioi-head-0-9.md).
- Layer timings: experiments/time_layers.py on an Intel Mac (docs/media/data/layer_timings_gpt2-small_intel-mac.json).

    python3 docs/media/video/model_terrarium_video.py                 # whole video
    python3 docs/media/video/model_terrarium_video.py proof           # render one scene again and reassemble
    python3 docs/media/video/model_terrarium_video.py stills proof@6  # a still to check a frame
Needs cairocffi, numpy, kokoro-onnx (voice files in $KOKORO_DIR) and ffmpeg. Output: $VIDEO_OUT.
"""
import json
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from engine import *  # noqa: E402,F401,F403

ROOT = Path(__file__).resolve().parents[3]
EIFFEL = json.loads((ROOT / "docs/media/data/eiffel-trace.json").read_text())["result"]
IOI = json.loads((ROOT / "results/2026-12-28/ioi_head_checks.json").read_text())
TOWARD = TEAL
AGAINST = PINK
MT = TEAL


def layer_push(L):
    pos = sum(f["attribution"] for f in L["features"] if f["attribution"] > 0)
    neg = sum(f["attribution"] for f in L["features"] if f["attribution"] < 0)
    return pos, neg


# ---------------------------------------------------------------- title
def d_title(c, t, s):
    title_card(c, s, "model-terrarium", "observability for what happens inside a language model", MT)


title = Scene("title", [
    ("model terrarium is observability for what happens inside a language model.",
     "model-terrarium: observability for what happens inside a language model."),
], d_title, tail=1.0)


# ---------------------------------------------------------------- outside view
def d_outside(c, t, s):
    a = s.p(0, -0.3)
    label_box(c, 400, 430, 620, 150, "\u201cThe Eiffel Tower is in the city of\u201d", BLUE, a, size=30)
    box(c, W / 2, 430, 300, 300, GREY, s.p(0, 0.8), fill=0.06)
    text(c, "GPT-2 small", W / 2, 400, 34, WHITE, s.p(0, 1.0), bold=True)
    text(c, "124M weights", W / 2, 450, 28, GREY, s.p(0, 1.2))
    arrow(c, 712, 430, 805, 430, GREY, s.p(0, 0.6))
    arrow(c, 1115, 430, 1210, 430, GREY, s.p(1, -0.2))
    preds = [(" London", 0.0805, RED), (" Paris", 0.0687, GREEN), (" Amsterdam", 0.0314, GREY), (" Berlin", 0.0248, GREY)]
    for i, (tok, p, col) in enumerate(preds):
        q = s.p(1, 0.2 * i)
        y = 320 + 75 * i
        text(c, tok, 1250, y, 34, WHITE, q, anchor="l", bold=i < 2)
        rrect(c, 1470, y - 16, 900 * p * q * 4, 32, 8)
        c.set_source_rgba(*col, 0.85 * q)
        c.fill()
        text(c, f"{p * 100:.1f}%", 1480 + 900 * p * 4 + 10, y, 28, GREY, q, anchor="l")
    if s.p(2, 0) > 0:
        q = s.p(2, 0)
        text(c, "Why London?", W / 2, 760, 64, YELLOW, q, bold=True)
        text(c, "From outside you only see the answer.", W / 2, 840, 34, GREY, s.p(2, 0.6))


outside = Scene("outside", [
    ("Ask G P T 2 small where the Eiffel Tower is.", "Ask GPT-2 small where the Eiffel Tower is."),
    "It answers London, eight percent, just ahead of Paris at seven.",
    "Why? From the outside, all you get is the answer.",
], d_outside, tail=0.8)


# ---------------------------------------------------------------- request
def d_request(c, t, s):
    a = s.p(0, -0.3)
    x0, w = 260, 1400 / 12
    for i in range(12):
        q = s.p(0, 0.08 * i)
        x = x0 + w * i + w / 2
        box(c, x, 420, w - 18, 220, BLUE, q, fill=0.10, r=12)
        text(c, f"L{i}", x, 420, 28, WHITE, q, bold=True)
    arrow(c, 150, 420, x0 - 4, 420, GREY, a)
    text(c, "prompt", 150, 360, 28, GREY, a)
    arrow(c, x0 + 1400 + 4, 420, x0 + 1400 + 110, 420, GREY, a)
    text(c, "answer", x0 + 1400 + 80, 360, 28, GREY, a)
    # residual stream line
    q = s.p(1, 0)
    if q > 0:
        line(c, x0, 560, x0 + 1400 * q, 560, TEAL, 6, 0.9)
        text(c, "residual stream: 768 numbers per token, passed layer to layer", W / 2, 610, 30, TEAL, s.p(1, 0.6))
    q2 = s.p(2, 0)
    if q2 > 0:
        for i in range(12):
            x = x0 + w * i + w / 2
            circle(c, x, 560, 12 * ease(s.p(2, 0.06 * i)), YELLOW)
            line(c, x, 548, x, 530, YELLOW, 3, ease(s.p(2, 0.06 * i)))
        text(c, "read-only hooks: one span per layer", W / 2, 700, 38, YELLOW, s.p(2, 0.8), bold=True)
    q3 = s.p(3, 0)
    if q3 > 0:
        text(c, "like a request through services", W / 2, 230, 40, WHITE, q3)


request = Scene("request", [
    "Inside, one forward pass goes through twelve layers, in order.",
    ("The state that flows between them is the residual stream: seven hundred and sixty eight numbers per token.",
     "The state that flows between them is the residual stream: 768 numbers per token."),
    ("model terrarium hooks every layer, read only, and makes one span per layer.",
     "model-terrarium hooks every layer, read-only, and makes one span per layer."),
    ("So a forward pass looks like a request going through services.", "A forward pass looks like a request going through services."),
], d_request, tail=0.8)


# ---------------------------------------------------------------- features
def d_features(c, t, s):
    a = s.p(0, -0.3)
    # 768 numbers as a dense strip
    import random
    rnd = random.Random(3)
    for k in range(96):
        v = rnd.uniform(-1, 1)
        col = TEAL if v > 0 else PINK
        rrect(c, 200 + k * 8, 300, 6, 120 * abs(v) * a, 2)
        c.set_source_rgba(*col, 0.8 * a)
        c.fill()
    text(c, "768 numbers: no single one means anything", 584, 470, 28, GREY, a)
    q = s.p(1, 0)
    arrow(c, 1010, 360, 1150, 360, GREY, q, label="sparse autoencoder", lsize=22, loff=40)
    feats = [("specific cities", 30.4), ("places or locations", 19.8), ("governments", 9.5), ("universities", 3.4),
             ("time and events", 1.0)]
    for i, (lab, act) in enumerate(feats):
        qq = s.p(1, 0.5 + 0.25 * i)
        y = 250 + 70 * i
        rrect(c, 1225, y - 18, 14 * act * qq, 36, 8)
        c.set_source_rgba(*YELLOW, 0.85 * qq)
        c.fill()
        text(c, lab, 1225 + 14 * act * qq + 16, y, 28, WHITE, qq, anchor="l")
    text(c, "a few dozen active, out of 24,576", 1400, 640, 28, GREY, s.p(1, 1.8))
    text(c, "(features from this trace, across layers)", 1400, 685, 24, GREY, s.p(1, 2.0))
    q3 = s.p(2, 0)
    if q3 > 0:
        pill(c, W / 2, 800, "labels are hypotheses", YELLOW, q3, size=34, mono=False)


features = Scene("features", [
    "But those numbers are hard to read. No single one means anything.",
    ("So for each layer, a sparse autoencoder splits the vector into a few dozen active features, out of twenty four thousand, many of them readable.",
     "So for each layer, a sparse autoencoder splits the vector into a few dozen active features, out of 24,576, many of them readable."),
    "Their labels come from Neuronpedia, and they're hypotheses, not findings.",
], d_features, tail=0.8)


# ---------------------------------------------------------------- push
def d_push(c, t, s):
    layers = EIFFEL["trace"]["layers"]
    x0, scale = 760, 130
    text(c, "push toward \u201c London\u201d, per layer", W / 2, 110, 40, WHITE, s.p(0, -0.3), bold=True)
    line(c, x0, 152, x0, 152 + 12 * 54, GREY, 2, s.p(0, 0))
    for i, L in enumerate(layers):
        q = s.p(1, 0.12 * i)
        y = 178 + 54 * i
        pos, neg = layer_push(L)
        text(c, f"layer {i}", x0 - 300, y, 26, GREY, q, anchor="r")
        rrect(c, x0, y - 18, pos * scale * q, 36, 6)
        c.set_source_rgba(*TOWARD, 0.9 * q)
        c.fill()
        rrect(c, x0 + neg * scale * q, y - 18, -neg * scale * q, 36, 6)
        c.set_source_rgba(*AGAINST, 0.9 * q)
        c.fill()
        if i >= 7:
            f = max(L["features"], key=lambda f: f["attribution"])
            lab = (f["label"] or "")[:34]
            text(c, lab, x0 + 3.2 * scale, y, 24, YELLOW, s.p(2, 0.15 * (i - 7)), anchor="l")
    q = s.p(0, 0)
    text(c, "one backward pass: push = activation \u00d7 slope", W / 2, 830, 30, GREY, q)
    if s.p(2, 0) > 0:
        text(c, "generic \u201ca city goes here\u201d features, not Paris-specific", W / 2, 885, 34, YELLOW, s.p(2, 1.0))


push = Scene("push", [
    "Which features mattered? One backward pass from the answer gives every feature a push: its activation times the slope.",
    "Teal pushes toward London, pink away. The push builds in the later layers.",
    "And the features doing it are generic: a city goes here. Not Paris.",
], d_push, tail=0.9)


# ---------------------------------------------------------------- proof
def d_proof(c, t, s):
    p = EIFFEL["proof"]
    text(c, "switch them off, for real, and rerun", W / 2, 130, 44, WHITE, s.p(0, -0.3), bold=True)
    for i, k in enumerate(p["features"]):
        q = s.p(0, 0.3 + 0.15 * i)
        x = 460 + 250 * i
        pill(c, x, 225, k, YELLOW, q, size=30)
        cross(c, x, 225, 50, RED, s.p(0, 1.2 + 0.15 * i), lw=6)

    def bars(x, before, after, cap, q, col):
        hb, ha = 2800 * before, 2800 * after
        rrect(c, x - 70, 700 - hb * q, 60, hb * q, 6)
        c.set_source_rgba(*GREY, 0.7 * q)
        c.fill()
        qa = q * s.p(1, 0.8)
        rrect(c, x + 10, 700 - ha * qa, 60, ha * qa, 6)
        c.set_source_rgba(*col, 0.9 * qa)
        c.fill()
        text(c, f"{before:.3f}", x - 40, 700 - hb * q - 28, 26, GREY, q)
        text(c, f"{after:.3f}", x + 40, 700 - ha * qa - 28, 26, col, qa)
        text(c, cap, x, 745, 28, WHITE, q)

    bars(650, p["probability_before"], p["probability_after"], "top five off", s.p(1, 0), RED)
    rnd_after = p["probability_before"] - p["control_drop_mean"]
    bars(1270, p["probability_before"], rnd_after, "five random off (10 times)", s.p(2, 0), GREEN)
    text(c, "P(\u201c London\u201d)  before | after", 960, 795, 26, GREY, s.p(1, 0))
    if s.p(3, 0) > 0:
        pill(c, W / 2, 870, "verdict: causal.  \u201c Paris\u201d becomes the top answer", GREEN, s.p(3, 0), size=32, mono=False)


proof = Scene("proof", [
    ("A push is an estimate. So model terrarium checks it: switch the top five features off, for real, and run the prompt again.",
     "A push is an estimate. So model-terrarium checks it: switch the top five features off, for real, and run the prompt again."),
    "London drops from eight percent to under one.",
    "Switch off five random features instead, ten times, and London goes up, not down.",
    "So the explanation is causal. And with the generic city features gone, Paris becomes the top answer.",
], d_proof, tail=1.0)


# ---------------------------------------------------------------- heads
HEADS = {h["head"]: h for h in IOI["heads"]}


def grid(c, cx, cy, cell, val, a, hi=(), dashed=()):
    lim = 1.5
    for L in range(12):
        for H in range(12):
            v = val(f"{L}.{H}")
            x = cx + (H - 6) * cell
            y = cy + (L - 6) * cell
            col = TOWARD if v > 0 else AGAINST
            rrect(c, x + 2, y + 2, cell - 4, cell - 4, 4)
            c.set_source_rgba(*mix(DIM, col, min(1, abs(v) / lim)), a)
            c.fill()
    for name in hi:
        L, H = map(int, name.split("."))
        rrect(c, cx + (H - 6) * cell, cy + (L - 6) * cell, cell, cell, 5)
        c.set_source_rgba(*WHITE, a)
        c.set_line_width(3)
        c.stroke()
    for name in dashed:
        L, H = map(int, name.split("."))
        rrect(c, cx + (H - 6) * cell, cy + (L - 6) * cell, cell, cell, 5)
        c.set_source_rgba(*YELLOW, a)
        c.set_line_width(4)
        c.set_dash([8, 6])
        c.stroke()
        c.set_dash([])


def d_heads(c, t, s):
    a = s.p(0, -0.3)
    text(c, "\u201cWhen Mary and John went to the store, John gave a drink to\u201d \u2192 \u201c Mary\u201d", W / 2, 110, 36,
         WHITE, a, bold=True)
    q = s.p(1, 0)
    grid(c, 560, 515, 50, lambda k: HEADS[k]["dla"] * 0.5, q, hi=("9.9", "9.6") if s.p(2, 0) > 0.5 else ())
    text(c, "144 heads: 12 layers \u00d7 12 \u00b7 direct push toward Mary", 560, 850, 26, GREY, q)
    if s.p(2, 0) > 0:
        e = s.p(2, 0)
        text(c, "9.9 and 9.6: the top two", 1300, 330, 40, WHITE, e, bold=True)
        text(c, "a 2022 paper named them \u201cname movers\u201d", 1300, 390, 30, GREY, s.p(2, 0.5))
        text(c, "(Wang et al., Interpretability in the Wild)", 1300, 435, 26, GREY, s.p(2, 0.8))
    if s.p(3, 0) > 0:
        e = s.p(3, 0)
        att = IOI["name_mover_attention_clean"]["9.9"]
        text(c, "head 9.9 reads from \u201c to\u201d:", 1300, 560, 32, WHITE, e)
        for i, (lab, v, col) in enumerate([("Mary", att["to_IO"], TEAL), ("John", att["to_S"], PINK)]):
            qq = s.p(3, 0.4 + 0.3 * i)
            y = 630 + 70 * i
            text(c, lab, 1080, y, 30, WHITE, qq, anchor="l")
            rrect(c, 1200, y - 18, 560 * v * qq, 36, 8)
            c.set_source_rgba(*col, 0.9 * qq)
            c.fill()
            text(c, f"{v * 100:.0f}%", 1210 + 560 * v, y, 28, GREY, qq, anchor="l")
        text(c, "and copies Mary toward the answer", 1300, 800, 30, TEAL, s.p(3, 1.4))


heads = Scene("heads", [
    "The same push works on the model's own parts. Take a name swap: John gave a drink to, Mary.",
    ("G P T 2 small has a hundred and forty four attention heads. model terrarium scores every one.",
     "GPT-2 small has 144 attention heads. model-terrarium scores every one."),
    ("Two stand out: nine point nine and nine point six. A twenty twenty two paper found these same heads by hand, and called them name movers.",
     "Two stand out: 9.9 and 9.6. A 2022 paper found these same heads by hand, and called them name movers."),
    ("Head nine point nine looks back from the last word, mostly at Mary, and copies her toward the answer.",
     "Head 9.9 looks back from the last word, mostly at Mary, and copies her toward the answer."),
], d_heads, tail=0.9)


# ---------------------------------------------------------------- lesson
def d_lesson(c, t, s):
    a = s.p(0, -0.3)
    text(c, "a surprise: head 0.9", W / 2, 95, 44, YELLOW, a, bold=True)
    q1 = s.p(0, 0.6)
    grid(c, 520, 545, 48, lambda k: HEADS[k]["zero"] * 0.5, q1, dashed=("0.9",))
    text(c, "zeroed", 520, 862, 32, WHITE, q1, bold=True)
    text(c, f"head 0.9: drop {HEADS['0.9']['zero']:.2f} of {IOI['mean_logit_diff']:.2f}  \u2192  rank 1", 520, 900, 26, GREY, q1)
    q2 = s.p(2, 0)
    grid(c, 1400, 545, 48, lambda k: HEADS[k]["mean"] * 0.5, q2, dashed=("0.9",),
         hi=("9.9", "9.6", "10.0", "8.10", "8.6", "7.9", "7.3") if s.p(3, 0) > 0.3 else ())
    text(c, "mean-ablated", 1400, 862, 32, WHITE, q2, bold=True)
    text(c, f"head 0.9: drop {HEADS['0.9']['mean']:.2f}  \u2192  rank 30", 1400, 900, 26, GREY, q2)
    if s.p(1, 0) > 0 and s.p(2, 0) < 1:
        text(c, "it writes almost the same vector every time;", 960, 158, 30, GREY, s.p(1, 0) * (1 - s.p(2, 0)))
        text(c, "zero it, and every later layer breaks", 960, 196, 30, GREY, s.p(1, 0.3) * (1 - s.p(2, 0)))


lesson = Scene("lesson", [
    ("Then a surprise. Across thirty two prompts, the link store said the most decisive head was zero point nine. It isn't in the paper.",
     "Then a surprise. Across 32 prompts, the link store said the most decisive head was 0.9. It isn't in the paper."),
    "Cross checks showed why. Zeroing it removes a vector it writes on almost every input, and every later layer breaks.",
    "Replace it with its average instead, the paper's method, and it barely matters.",
    ("With that fix, and controls from the same layer, fourteen of the top fifteen heads are the paper's circuit. The tool now does it that way.",
     "With that fix, and controls from the same layer, 14 of the top 15 heads are the paper's circuit. The tool now does it that way."),
], d_lesson, tail=1.0)


# ---------------------------------------------------------------- outputs
def d_outputs(c, t, s):
    a = s.p(0, -0.3)
    tim = json.loads((ROOT / "docs/media/data/layer_timings_gpt2-small_intel-mac.json").read_text())
    ms = [L["mean_ms"] for L in tim["layers"]]
    total = sum(ms)
    x0, wpx = 240, 820
    text(c, "OpenTelemetry: one span per layer", x0, 170, 34, WHITE, a, anchor="l", bold=True)
    rrect(c, x0, 220, wpx * a, 26, 5)
    c.set_source_rgba(*WHITE, 0.85 * a)
    c.fill()
    text(c, "forward", x0 - 20, 233, 22, GREY, a, anchor="r")
    acc = 0
    for i, m in enumerate(ms):
        q = s.p(0, 0.4 + 0.08 * i)
        rrect(c, x0 + wpx * acc / total, 262 + 34 * i, wpx * m / total * q, 24, 5)
        c.set_source_rgba(*TEAL, 0.9 * q)
        c.fill()
        text(c, f"layer {i}", x0 - 20, 274 + 34 * i, 22, GREY, q, anchor="r")
        acc += m
    tags = [("top_feature.key", "L7:22064"), ("attribution_sum", "1.59"), ("unexplained_variance", "0.037"),
            ("timing", "estimated")]
    for i, (k, v) in enumerate(tags):
        q = s.p(1, 0.2 * i)
        text(c, k, x0, 690 + 44 * i, 24, GREY, q, anchor="l", mono=True)
        text(c, v, x0 + 380, 690 + 44 * i, 26, WHITE, q, anchor="l")
    text(c, "searchable in Jaeger or Grafana", x0, 875, 28, TEAL, s.p(1, 1.0), anchor="l")
    # link store
    q = s.p(2, 0)
    if q > 0:
        X = 1250
        text(c, "link store: many prompts, one file", X, 170, 34, WHITE, q, anchor="l", bold=True)
        rows = [("head 8.10", 24, 24), ("head 10.0", 16, 15), ("head 9.9", 14, 13), ("head 5.5", 8, 8)]
        for i, (n, top, held) in enumerate(rows):
            qq = s.p(2, 0.4 + 0.2 * i)
            y = 260 + 64 * i
            text(c, n, X, y, 26, WHITE, qq, anchor="l")
            rrect(c, X + 170, y - 14, 11 * top * qq, 28, 6)
            c.set_source_rgba(*BLUE, 0.35 * qq)
            c.fill()
            rrect(c, X + 170, y - 6, 11 * held * qq, 12, 4)
            c.set_source_rgba(*GREEN, 0.95 * qq)
            c.fill()
            text(c, f"{top} runs \u00b7 held {held}/{top}", X + 180 + 11 * top, y, 22, GREY, qq, anchor="l")
        text(c, "\u201cevery run where head 9.9 mattered\u201d", X, 580, 28, YELLOW, s.p(3, 0), anchor="l")
        text(c, "one static page: model-terrarium links view", X, 640, 28, GREY, s.p(3, 0.5), anchor="l")


outputs = Scene("outputs", [
    "Every trace can go out as OpenTelemetry: a span per layer, with its features as typed tags.",
    "So Jaeger or Grafana can search and filter on what happened inside, like any request.",
    "And the link store keeps results across many prompts, with the evidence for each link.",
    ("So you can ask: in which runs did head nine point nine decide the answer? And browse it all as one page.",
     "So you can ask: in which runs did head 9.9 decide the answer? And browse it all as one page."),
], d_outputs, tail=0.9)


# ---------------------------------------------------------------- end
def d_end(c, t, s):
    a = s.p(0, -0.3)
    for i, w in enumerate(["trace", "prove", "export", "link"]):
        q = s.p(0, 0.2 * i)
        pill(c, 480 + 320 * i, 330, w, TEAL, q, size=40, mono=False)
    e = s.p(1, 0)
    if e > 0:
        text(c, "model-terrarium", W / 2, 560, 96, WHITE, e, bold=True)
        pill(c, W / 2, 680, "github.com/ingaleniranjan365/model-terrarium", TEAL, s.p(1, 0.4), size=36)
        text(c, "GPT-2 small, on a laptop CPU \u00b7 labels are hypotheses until a proof backs them", W / 2, 780, 30, GREY,
             s.p(1, 0.9))


end = Scene("end", [
    ("Trace, prove, export, and link. Observability for model internals, on a laptop C P U.",
     "Trace, prove, export, and link. Observability for model internals, on a laptop CPU."),
    ("model terrarium is on GitHub.", "model-terrarium is on GitHub."),
], d_end, tail=2.5)

SCENES = [title, outside, request, features, push, proof, heads, lesson, outputs, end]

if __name__ == "__main__":
    out = os.environ.get("VIDEO_OUT", "/home/claude/out/model-terrarium-video/model-terrarium-explainer.mp4")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if len(sys.argv) > 1 and sys.argv[1] == "stills":
        pts = [x.split("@") for x in sys.argv[2:]]
        print("\n".join(render(SCENES, out, stills=[(n, float(tt)) for n, tt in pts])))
        for sc in SCENES:
            print(sc.name, round(sc.T, 1), [round(x, 1) for x in sc.cues])
    else:
        render(SCENES, out, only=sys.argv[1:] or None)

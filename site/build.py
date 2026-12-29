"""Build the static site: site/src/ -> site/public/, with the trace and proof filled in from the run data and the
pictures copied from docs/media/. Nothing is fetched; the page makes no third-party requests.

    python3 site/build.py          # then: python3 -m http.server -d site/public 8000
"""
import html
import json
import shutil
from pathlib import Path

SITE = Path(__file__).resolve().parent
ROOT = SITE.parent
PUBLIC = SITE / "public"
MEDIA = ROOT / "docs" / "media"


def trace_rows(r):
    layers = r["trace"]["layers"]
    hot = set(r["proof"]["features"])
    sums = [(sum(f["attribution"] for f in L["features"] if f["attribution"] > 0),
             sum(f["attribution"] for f in L["features"] if f["attribution"] < 0)) for L in layers]
    lo = min(n for _, n in sums)
    hi = max(p for p, _ in sums)
    span = hi - lo
    zero = -lo / span * 100
    out = ['<div class="waterfall" role="table" aria-label="Push toward London per layer">',
           '<div class="span head" role="row"><span role="columnheader">span</span>'
           '<span role="columnheader">push toward \u201cLondon\u201d: away | toward</span>'
           '<span role="columnheader">strongest feature (label is a hypothesis)</span></div>']
    for L, (p, n) in zip(layers, sums):
        f = max(L["features"], key=lambda f: f["attribution"])
        is_hot = f"L{f['layer']}:{f['id']}" in hot
        label = html.escape((f["label"] or "(no label)").strip())
        out.append(
            f'<div class="span{" hot" if is_hot else ""}" role="row">'
            f'<span class="name" role="rowheader">layer {L["layer"]}</span>'
            f'<span class="track" role="cell" aria-label="toward {p:.2f}, away {n:.2f}">'
            f'<span class="neg" style="left:{zero + n / span * 100:.2f}%;width:{-n / span * 100:.2f}%"></span>'
            f'<span class="pos" style="left:{zero:.2f}%;width:{p / span * 100:.2f}%"></span>'
            f'<span class="axis" style="left:{zero:.2f}%"></span></span>'
            f'<span class="feat" role="cell"><b>{f["attribution"]:+.2f}</b> {label}</span></div>')
    out.append("</div>")
    out.append('<div class="legend"><span><i style="background:var(--toward)"></i>pushes toward \u201cLondon\u201d</span>'
               '<span><i style="background:var(--away)"></i>pushes away</span>'
               f'<span>{len(hot)} strongest features, layers 7\u201311, are switched off below</span></div>')
    return "\n    ".join(out)


def proof_rows(r):
    p = r["proof"]
    rnd = p["probability_before"] - p["control_drop_mean"]
    return "\n        ".join([
        f'<tr><th scope="row">the top {len(p["features"])} features</th><td class="num">{p["probability_before"]:.3f}</td>'
        f'<td class="num big away">{p["probability_after"]:.3f}</td><td>\u201c{html.escape(p["top_token_after"]).replace(" ", "&nbsp;")}\u201d</td></tr>',
        f'<tr><th scope="row">5 random active features, {p["controls"]} times (mean)</th>'
        f'<td class="num">{p["probability_before"]:.3f}</td><td class="num big">{rnd:.3f}</td><td>\u201c&nbsp;London\u201d</td></tr>'])


def main():
    r = json.loads((MEDIA / "data" / "eiffel-trace.json").read_text())["result"]
    page = (SITE / "src" / "index.html").read_text()
    page = page.replace("<!--TRACE-->", trace_rows(r)).replace("<!--PROOF-->", proof_rows(r))
    PUBLIC.mkdir(exist_ok=True)
    (PUBLIC / "media").mkdir(exist_ok=True)
    (PUBLIC / "index.html").write_text(page)
    shutil.copy(SITE / "src" / "style.css", PUBLIC / "style.css")
    for name in ["architecture.svg", "architecture-phone.svg", "ioi-heads.png", "otel-trace.png", "viewer.png"]:
        shutil.copy(MEDIA / name, PUBLIC / "media" / name)
    missing = [n for n in ["explainer.mp4", "poster.jpg"] if not (PUBLIC / "media" / n).exists()]
    print("built", PUBLIC / "index.html", "| missing video files: " + ", ".join(missing) if missing else "")


if __name__ == "__main__":
    main()

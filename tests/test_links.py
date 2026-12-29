"""The cross-prompt link store on a tiny random model: no downloads."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from model_terrarium import links  # noqa: E402
from model_terrarium.testing import tiny_lens  # noqa: E402
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter  # noqa: E402

lens = tiny_lens()
m = lens.model
db = Path(tempfile.mkdtemp()) / "runs.sqlite"
store = links.Store(str(db))

prompts = [" a b c d a b", " e f g e f", " h i j h i j", " k l m n k l"]
ids = [links.record(store, lens, p, wrong=" a", model_name="tiny", top=4, neurons=6, prove_top=2, controls=4,
                    features=True) for p in prompts]
assert ids == [1, 2, 3, 4], ids

n_heads = m.cfg.n_layers * m.cfg.n_heads
count = lambda q, *a: store.db.execute(q, a).fetchone()[0]  # noqa: E731
assert count("SELECT COUNT(*) FROM runs") == 4
# every head gets a push per run, ranked 1..n
assert count("SELECT COUNT(*) FROM links l JOIN components c ON c.id=l.component_id WHERE l.kind='pushes_toward' AND c.kind='head'") == 4 * n_heads
assert count("SELECT MIN(rank) FROM links WHERE kind='pushes_toward'") == 1
assert count("SELECT COUNT(DISTINCT component_id) FROM links l JOIN components c ON c.id=l.component_id WHERE c.kind='head'") == n_heads
# reads: shares in [0, 1] on tokens that exist; confirmed_by: controls and a p-value
for r in store.db.execute("SELECT * FROM links WHERE kind='reads'"):
    assert 0 <= r["value"] <= 1 and r["token"] is not None and r["token_pos"] >= 0
ev = store.db.execute("SELECT * FROM links WHERE kind='confirmed_by'").fetchall()
assert len(ev) >= 4 * 2 and all(e["controls"] and 0 < e["p_value"] <= 1 and e["verdict"] for e in ev)
assert count("SELECT COUNT(*) FROM components WHERE kind='feature'") > 0

# the push of a head estimates the drop from zeroing it: check the first-order estimate against the real drop on one
# head with a tiny effect scale (a linear check would be exact only for a linear model, so only the sign is asserted
# where the drop is clearly non-zero)
run1 = store.run_view(1)
assert run1["metric"] == "logit_diff" and run1["components"]["head"][0]["rank"] == 1
for c in run1["components"]["head"]:
    if "confirmed_by" in c and abs(c["confirmed_by"]["drop"]) > 0.05 and abs(c["pushes_toward"]) > 0.05:
        assert (c["confirmed_by"]["drop"] > 0) == (c["pushes_toward"] > 0), c

top = store.top_components("head", top=3)
assert top and top[0]["top_runs"] >= top[-1]["top_runs"] and top[0]["runs"] == 4
spec = top[0]["name"]
rows = store.runs_for(spec, top=3)
assert rows and all(r["rank"] <= 3 or r["drop_"] is not None for r in rows)
assert links.parse("head 9.9") == ("head", 9, 9) and links.parse("feature L8:1234") == ("feature", 8, 1234)

# OpenTelemetry: one root span and one span per top component
exp = InMemorySpanExporter()
tid = store.to_otel(1, exporter=exp, top=3)
spans = exp.get_finished_spans()
assert len(tid) == 32 and spans[-1].name == "answer" and any(s.name.startswith("head ") for s in spans)
assert any("model_terrarium.ablation.verdict" in s.attributes for s in spans)
root = spans[-1]
kids = [s for s in spans if s is not root]
assert root.attributes["model_terrarium.timing"] == "synthetic" and isinstance(root.attributes["model_terrarium.metric_value"], float)
assert all(s.end_time - s.start_time == 1_000_000 for s in kids)
assert sorted(s.start_time for s in kids) == [root.start_time + i * 1_000_000 for i in range(len(kids))]
assert root.end_time == root.start_time + len(kids) * 1_000_000
assert all(isinstance(s.attributes["model_terrarium.pushes_toward"], float) for s in kids)
assert any(isinstance(s.attributes.get("model_terrarium.reads.top_share"), float) for s in kids)

# the viewer: one self-contained page whose embedded data matches the store
html = store.view_html(title="tiny <runs>")
assert html.startswith("<!DOCTYPE html>") and "tiny &lt;runs&gt;" in html and "hypothesis" in html
assert "<script src" not in html and "<link" not in html  # nothing fetched
blob = html.split('<script type="application/json" id="data">', 1)[1].split("</script>", 1)[0]
data = json.loads(blob)
assert [r["id"] for r in data["runs"]] == [1, 2, 3, 4] and data["runs"][0]["prompt"] == prompts[0]
byname = {c["name"]: c for c in data["components"]}
assert top[0]["name"] in byname and byname[top[0]["name"]]["tested"] == top[0]["tested"]
assert byname[top[0]["name"]]["confirmed"] == top[0]["confirmed"]
assert abs(byname[top[0]["name"]]["mean_push"] - top[0]["mean_push"]) < 1e-9
held = [l for r in data["runs"] for l in r["links"] if "proof" in l]
assert len(held) == len(ev) and all(isinstance(l["proof"]["held"], bool) for l in held)
assert any(l.get("reads") for r in data["runs"] for l in r["links"])
assert {c["kind"] for c in data["components"]} == {"head", "neuron", "feature"}
store.close()

# the query CLI works on the file
out = subprocess.run([sys.executable, "-m", "model_terrarium.cli", "links", "top", "--db", str(db)], capture_output=True,
                     text=True, cwd=Path(__file__).resolve().parents[1] / "src")
assert out.returncode == 0, out.stderr
assert json.loads(out.stdout)[0]["name"].startswith("head ")
out = subprocess.run([sys.executable, "-m", "model_terrarium.cli", "links", "run", "2", "--db", str(db)], capture_output=True,
                     text=True, cwd=Path(__file__).resolve().parents[1] / "src")
assert out.returncode == 0 and json.loads(out.stdout)["id"] == 2, out.stderr
page = db.parent / "out" / "viewer.html"
out = subprocess.run([sys.executable, "-m", "model_terrarium.cli", "links", "view", "--db", str(db), "--out", str(page)],
                     capture_output=True, text=True, cwd=Path(__file__).resolve().parents[1] / "src")
assert out.returncode == 0 and page.exists() and "runs.sqlite" in page.read_text(), out.stderr
out = subprocess.run([sys.executable, "-m", "model_terrarium.cli", "links", "view", "--db", str(db.parent / "missing.sqlite")],
                     capture_output=True, text=True, cwd=Path(__file__).resolve().parents[1] / "src")
assert out.returncode != 0 and not (db.parent / "missing.sqlite").exists()
s2 = links.Store()
ref = [" a b c d e f", " g h i j k l", " m n o p q r"]  # same length as the prompt below: per-position means
means = links.means_from(m, ref)
assert means["blocks.0.attn.hook_z"].shape == (7, m.cfg.n_heads, m.cfg.d_head)
rid = links.record(s2, m, " a b c d a b", wrong=" a", model_name="tiny", top=4, neurons=6, prove_top=2, controls=3,
                   means=means)
ev = s2.db.execute("SELECT verdict FROM links WHERE kind='confirmed_by'").fetchall()
assert ev and all("[mean ablation, controls from the same layer]" in e[0] for e in ev)
# the mean-ablation push estimates the real mean-ablation drop: same sign where both are clearly non-zero
for c in s2.run_view(rid)["components"]["head"]:
    if "confirmed_by" in c and abs(c["confirmed_by"]["drop"]) > 0.05 and abs(c["pushes_toward"]) > 0.05:
        assert (c["confirmed_by"]["drop"] > 0) == (c["pushes_toward"] > 0), c
# mean-ablating with a head's own mean on the same prompt changes nothing
own = links.means_from(m, [" a b c d a b"])
s3 = links.Store()
rid3 = links.record(s3, m, " a b c d a b", wrong=" a", model_name="tiny", top=4, neurons=6, prove_top=2, controls=3, means=own)
assert all(abs(r[0]) < 1e-4 for r in s3.db.execute("SELECT value FROM links WHERE kind IN ('confirmed_by','pushes_toward')"))
try:
    links.record(s3, m, " a b", wrong=" a", model_name="tiny", means=means)
    raise AssertionError("per-position means on a prompt of another length should fail")
except ValueError:
    pass
# the CLI with the tiny preset (no download) and --means-from: proofs say mean ablation
tsv = db.parent / "p.tsv"
tsv.write_text("When Mary and John went to the store, John gave a drink to\t Mary\t John\n")
refs = db.parent / "refs.txt"
refs.write_text("When Anna and Tom went to the store, Kim gave a drink to\nWhen Lee and Sam went to the park, Ann gave a ball to\n")
db4 = db.parent / "cli.sqlite"
out = subprocess.run([sys.executable, "-m", "model_terrarium.cli", "links", "batch", str(tsv), "--db", str(db4), "--preset", "tiny",
                      "--means-from", str(refs), "--prove-top", "2", "--controls", "2"],
                     capture_output=True, text=True, cwd=Path(__file__).resolve().parents[1] / "src")
assert out.returncode == 0, out.stderr[-2000:]
s4 = links.Store(str(db4))
ev = s4.db.execute("SELECT verdict FROM links WHERE kind='confirmed_by'").fetchall()
assert ev and all("[mean ablation" in e[0] for e in ev), ev
s4.close()
print("ALL OK (links)")

"""Turns a run of experiments/switchboard.py into the demo's data.json: picks the sentences to show and names them.

Three of the 14 measured sentences are left out because GPT-2 small has no clear answer to them (its top word gets under
5%). All 14 are in docs/reports/2026-12-29-switchboard.md.

    python3 space/build_data.py /path/to/results.json
"""
import json
import sys
from pathlib import Path

SHOW = {  # sentence -> its button, in the order shown: the clearest effects first
    "Once upon a": "Once upon a",
    "When Mary and John went to the store, John gave a drink to": "Mary and John",
    "1, 2, 3, 4,": "Counting",
    "Monday, Tuesday, Wednesday,": "Weekdays",
    "She put the key in the lock and opened the": "Lock and key",
    "I went to the bank to deposit some": "At the bank",
    "To be or not to be, that is the": "To be or not to be",
    "def add(a, b): return a +": "Python code",
    "The opposite of hot is": "Opposites",
    "The Eiffel Tower is in the city of": "Eiffel Tower",
    "The capital of Japan is": "Capital of Japan",
}

run = json.loads(Path(sys.argv[1]).read_text())
by = {r["prompt"]: r for r in run["runs"]}
runs = [{"name": name, **by[p]} for p, name in SHOW.items() if p in by]
for r in runs:
    r.pop("tokens")
out = Path(__file__).with_name("data.json")
out.write_text(json.dumps({"meta": run["meta"], "runs": runs}, ensure_ascii=False, separators=(",", ":")))
print(f"{out}: {len(runs)} sentences, {out.stat().st_size / 1000:.0f} KB")

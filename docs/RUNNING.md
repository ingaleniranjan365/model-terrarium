# Running model-terrarium locally

Everything here runs on a laptop CPU. No GPU, no paid service.

## Install

You need [uv](https://docs.astral.sh/uv/) and Python 3.11 or 3.12 (uv fetches one if needed).

```bash
git clone https://github.com/ingaleniranjan365/model-terrarium && cd model-terrarium
uv sync
```

The versions are pinned so the same lock works everywhere, including Intel Macs: PyTorch 2.2 (the last release
with Intel macOS wheels), NumPy below 2, TransformerLens 2 and SAELens 5.

## Try the commands without a download

```bash
uv run model-terrarium trace "The Eiffel Tower is in the city of" --preset tiny --offline
uv run model-terrarium prove "The Eiffel Tower is in the city of" --preset tiny --offline --top 3
printf 'When Mary and John went to the store, John gave a drink to\t Mary\t John\n' > prompts.tsv
uv run model-terrarium links batch prompts.tsv --db tiny.sqlite --preset tiny
uv run model-terrarium links view --db tiny.sqlite --out tiny.html
```

`tiny` is a 3-layer random model with random SAEs and a word-level stand-in tokenizer. Its predictions print as `?`
and its numbers mean nothing. It exists so you can check the commands, and so the tests run anywhere.

## A real model

```bash
uv run model-terrarium trace "The Eiffel Tower is in the city of"
```

- **Downloads:** GPT-2 small and its 12 SAEs (`gpt2-small-res-jb`), about 2 GB, from Hugging Face, once. They go in
  the Hugging Face cache (`~/.cache/huggingface`).
- **First load:** about 15 minutes on an Intel Mac including the downloads; later loads take seconds to a minute.
- **One trace:** seconds of compute per prompt on a laptop CPU. The first time, fetching each feature's label from
  Neuronpedia adds a minute or two. A `prove` with 10 controls reruns the prompt about 12 times.
- **Labels:** fetched from Neuronpedia's API and cached in `~/.cache/model-terrarium/labels.json` (or `$MODEL_TERRARIUM_CACHE`).
  `--offline` uses only cached labels.
- **Fewer layers:** `--layers 6,7,8,9,10,11` loads only those SAEs.
- **Gemma 2 2B** (`--preset gemma-2-2b`, Gemma Scope SAEs) works but is slow on a CPU and needs more than 10 GB of RAM (2.6 billion weights in 32-bit floats).
  Hugging Face asks you to accept Gemma's licence first.

## See a trace in Jaeger

Run Jaeger locally (Docker), then send a trace to its OTLP port:

```bash
docker run --rm -p 16686:16686 -p 4318:4318 jaegertracing/jaeger:latest
uv run model-terrarium trace "The Eiffel Tower is in the city of" --otlp http://localhost:4318
# open http://localhost:16686, service "model-terrarium"; the command prints otel_trace_id to search for
```

Any OTLP/HTTP endpoint works the same way: an OpenTelemetry Collector, Grafana Tempo, or a vendor's endpoint.

**Span lengths.** By default every layer span lasts 1 ms and is tagged `model_terrarium.timing = "synthetic"`. For
estimated lengths, benchmark your machine once and put the result where the CLI looks:

```bash
uv run python experiments/time_layers.py --out /tmp/timings      # 100 prompts, a few minutes
mkdir -p ~/.model-terrarium && cp /tmp/timings/layer_timings.json ~/.model-terrarium/
# or point at any file: export MODEL_TERRARIUM_TIMINGS=/path/to/layer_timings.json; --timings none turns it off
```

## Many prompts: the link store

```bash
uv run model-terrarium links batch prompts.tsv --db runs.sqlite --means-from refs.txt
uv run model-terrarium links top --db runs.sqlite                     # heads that decided the answer most often
uv run model-terrarium links component "head 9.9" --db runs.sqlite    # every run where it mattered
uv run model-terrarium links run 1 --db runs.sqlite --otlp http://localhost:4318   # one run as a trace
uv run model-terrarium links view --db runs.sqlite --out viewer.html  # one static page
```

- `prompts.tsv`: one prompt per line, optionally followed by a tab and the answer to explain, and a tab and a wrong
  answer. With a wrong answer, the metric is logit(answer) − logit(wrong), which is what you want for comparisons
  such as name swaps.
- `refs.txt`: reference prompts for mean ablation, one per line. Prompts like yours with the answer removed work
  well, such as the same templates with three different names. If they have the same number of tokens as your
  prompts, the means are per position. Without `--means-from`, proofs zero parts out, which can overstate early
  layers ([why](reports/2026-12-28-ioi-head-0-9.md)).
- From Python: `links.Store`, `links.record(store, model, prompt, answer=..., wrong=..., means=links.means_from(model,
  refs))`, then `store.top_components("head")`, `store.runs_for("head 9.9")`, `store.view_html("viewer.html")`.

## From Python

```python
from model_terrarium import core, export

lens = core.load("gpt2-small")                       # or core.load("tiny") with no download
t = core.trace(lens, "The Eiffel Tower is in the city of", top_k=8)
export.add_labels(t, "gpt2-small")
top = [f for f in t.top(5, by="attribution") if f.attribution > 0]
print(core.prove(lens, t.prompt, top)["verdict"])
export.to_otel(t, "http://localhost:4318", model="gpt2-small")
```

## Experiments

Each file in [experiments/](../experiments/) is one question, with its method in the docstring. Most take an output
folder:

```bash
uv run python experiments/ioi_head_checks.py --out /tmp/ioi
```

They write `results.json` (and pictures where relevant) to that folder. Results that count are copied into
[RESULTS.md](../RESULTS.md) with the date, machine and versions, and longer ones get a [report](reports/README.md).
The runs so far were queued one at a time on an Intel Mac, so each result says which machine it came from.

## Tests

The tests use the tiny model, so they need no download:

```bash
for f in tests/test_*.py; do uv run python "$f" || break; done
```

Each prints `ALL OK (...)` or a short `ok` line when it passes.

## Pictures in the docs

`uv run python docs/media/make_figures.py` redraws the README's charts from the run data in `docs/media/data/` and
`results/`. The explainer video's script is in `docs/media/video/` ([how to render](media/README.md)).

# modeltrace

![GPT-2 small, every layer and every attention head, real activations](media/gpt2-every-layer.gif)

*GPT-2 small reading "When Mary and John went to the store, John gave a drink to". Each column is one of its 12 layers: the 12 small squares are that layer's 12 attention heads (who each token looks at), the amber band is its MLP neurons firing, and the bottom band is the residual stream. On the right, its answer: " Mary", 68%. Real activations, drawn by [experiments/render_every_layer.py](experiments/render_every_layer.py) from [experiments/export_walkthrough_ioi.py](experiments/export_walkthrough_ioi.py). Full-size still: [media/gpt2-every-layer.png](media/gpt2-every-layer.png).*

Observability for what happens inside a language model: for each prompt, a trace of the readable features that fired
at each layer, sent as OpenTelemetry spans, so Jaeger or Grafana can show a forward pass like a request. And a causal
check of what actually mattered.

Status: early (started 23 Dec 2026). Works on GPT-2 small with its open sparse autoencoders, on a laptop CPU.

## What it does

- **Trace.** It runs the prompt once and reads the residual stream at each layer. It splits that into
  sparse-autoencoder (SAE) features and ranks them two ways:
  - **activation:** how strongly each feature fired;
  - **attribution:** how much it pushed the model towards its prediction.

  Each feature gets Neuronpedia's description, marked as a hypothesis.
- **Prove.** It switches the top features off, reruns the prompt, and measures how far the prediction drops. As a
  control, it does the same with as many random active features. A feature only counts as an explanation when
  removing it does clearly more damage than the control.
- **Export.** One OpenTelemetry trace per prompt: a root span for the forward pass and a child span per layer. Each
  layer span carries its features as typed, searchable attributes (`modeltrace.feature.<rank>.id`, `.activation`,
  `.attribution`, `.label`, ranked by push; `modeltrace.top_feature.*`; `modeltrace.attribution_sum`;
  `modeltrace.unexplained_variance`) and as one event per feature, so Jaeger or Grafana can search and filter on the
  numbers. Span lengths are estimates, not measured per request: give `to_otel` a `timings` file from
  [experiments/time_layers.py](experiments/time_layers.py) (mean per-layer CPU time over 100 prompts) and each layer
  span lasts that layer's benchmark mean, tagged `modeltrace.timing = "estimated"` with a `modeltrace.timing_source`
  saying where the numbers came from. The CLI picks the file up from `$MODELTRACE_TIMINGS` or
  `~/.modeltrace/layer_timings.json`. Without one (or with `--timings none`) every layer gets 1 ms, tagged
  `"synthetic"`: order is real, lengths are not. Pass a W3C `traceparent` (or an OpenTelemetry context) as `parent` to put the model's spans under an
  application's request span. Or JSON.
- **Link store (`modeltrace links`).** Records many prompts into one SQLite file as linked objects: each run's answer,
  every attention head's estimated push toward it, the top MLP neurons, what the top heads read (their attention from
  the predicting token), and ablation evidence for the top heads and neurons against random controls from the same
  layer. Ablation is zeroing by default, or mean ablation over reference prompts (`means=links.means_from(model,
  prompts)`), which is fairer to early components: see
  [why head 0.9 looked decisive and wasn't](docs/reports/2026-12-28-ioi-head-0-9.md). Then you
  can ask questions that span prompts: which heads decided the answer most often, every run where head 9.9 mattered,
  one run as a linked view (or as an OpenTelemetry trace). `modeltrace links view` writes the store as one static
  HTML page, with the data embedded and nothing fetched: components ranked across runs (how often each was a top push,
  its mean push, how often the switch-off proof held), every run where one component mattered (its push, the token it
  read most, the drop when switched off next to the random controls), and one run's prompt, top components and answer
  as a diagram. It is a first version: pushes are first-order estimates, ablation is one component at a time, and it
  does not yet compare runs over time or across models.

```bash
uv sync
uv run modeltrace trace "The Eiffel Tower is in the city of"
uv run modeltrace prove "The Eiffel Tower is in the city of" --top 5
uv run modeltrace trace "The Eiffel Tower is in the city of" --otlp http://localhost:4318   # to Jaeger, Grafana...
uv run modeltrace links record "When Mary and John went to the store, John gave a drink to" --wrong " John" --db runs.sqlite
uv run modeltrace links batch prompts.tsv --db runs.sqlite      # one prompt per line, optional tab-separated answer and wrong token
uv run modeltrace links top --db runs.sqlite                     # heads that decided the answer most often
uv run modeltrace links component "head 9.9" --db runs.sqlite    # every run where it mattered
uv run modeltrace links view --db runs.sqlite --out viewer.html  # one static page to browse the store
```

Models and SAEs download from Hugging Face on first use: GPT-2 small and `gpt2-small-res-jb`, about 2 GB. A
`gemma-2-2b` preset uses Google DeepMind's Gemma Scope SAEs.

## Principles

These carry over from [prodproxy](https://github.com/ingaleniranjan365/prodproxy) and
[otel-attach](https://github.com/ingaleniranjan365/otel-attach):

- **Read-only by default.** Hooks only read. Switching features off happens only in `prove`, and the result says so.
- **Prove, don't assert.** An explanation counts when an intervention backs it, compared with a random control.
- **Honest labels.** Feature names are hypotheses, and every result reports how much of each layer the SAE fails to
  explain (`unexplained_variance`).
- **Runs on a laptop.** Small open models, CPU only.

New to interpretability? [docs/CONCEPTS.md](docs/CONCEPTS.md) explains what a trace shows, for engineers. Plans: [docs/ROADMAP.md](docs/ROADMAP.md). Reports on
specific questions: [docs/reports/](docs/reports/).

## Where it's going

1. **Traces and proof** for small open models (this).
2. **Software as a model.** Train a tiny model to imitate a piece of software whose code we have, such as an LSM-tree
   key lookup, and use traces to see whether it learned the real rule or a shortcut. The code is the judge.
3. **Physics.** Models trained on simulated systems, such as orbits, predict well without learning the law. Can
   traces show when the true law is in there?

Built on [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens),
[SAELens](https://github.com/jbloomAus/SAELens) and [Neuronpedia](https://www.neuronpedia.org).

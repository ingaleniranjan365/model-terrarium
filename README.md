# model-terrarium

[Website](https://ingaleniranjan365.github.io/model-terrarium/) · [Try it in your browser](https://huggingface.co/spaces/iniranjan/model-terrarium) · [PyPI](https://pypi.org/project/model-terrarium/) ·
[How it works, step by step](https://niranjan-ingale.web.app/writing/model-terrarium/)

Formerly modeltrace.

![GPT-2 small, every layer and every attention head, real activations](media/gpt2-every-layer.gif)

*GPT-2 small reading "When Mary and John went to the store, John gave a drink to". Each column is one of its 12 layers:
the 12 small squares are that layer's attention heads, the amber band is its MLP neurons firing, and the bottom band
is the residual stream. On the right, its answer: " Mary", 68%. Real activations
([render_every_layer.py](experiments/render_every_layer.py)).*

**Observability for what happens inside a language model.** For each prompt, model-terrarium records which readable
features fired at each layer and how hard each one pushed the model toward its answer. It then checks the
explanation by switching those parts off, against random controls. The result goes out as OpenTelemetry spans, so
Jaeger or Grafana can show a forward pass like a request, and into a store you can query across many prompts.

**[Try it in your browser](https://huggingface.co/spaces/iniranjan/model-terrarium):** pick a sentence, switch off the
features behind GPT-2's answer, and see what it says then.

It runs on a laptop CPU, on GPT-2 small with its open sparse autoencoders. Status: early, started 23 Dec 2026.

## Try it in a minute, with no model download

The `tiny` preset is a small random model with random sparse autoencoders, so every command runs anywhere. Its
numbers mean nothing; it's for trying the commands.

```bash
uvx model-terrarium trace "The Eiffel Tower is in the city of" --preset tiny --offline
uvx model-terrarium prove "The Eiffel Tower is in the city of" --preset tiny --offline --top 3
```

[uv](https://docs.astral.sh/uv/) fetches the package and a Python for it. Without uv: `pip install model-terrarium` on
Python 3.11 or 3.12. To work on the code, clone the repository, run `uv sync`, and use `uv run` in place of `uvx`.

## On a real model

The first run downloads GPT-2 small and its sparse autoencoders (`gpt2-small-res-jb`), about 2 GB, from Hugging Face.

```bash
uvx model-terrarium trace "The Eiffel Tower is in the city of"               # what fired, layer by layer, and what pushed
uvx model-terrarium prove "The Eiffel Tower is in the city of" --top 5       # switch the top features off: does it drop?
uvx model-terrarium trace "The Eiffel Tower is in the city of" --otlp http://localhost:4318      # to Jaeger or Grafana
uvx model-terrarium links batch prompts.tsv --db runs.sqlite --means-from refs.txt      # many prompts, one store
uvx model-terrarium links view --db runs.sqlite --out viewer.html                       # browse it as one page
```

More: [running locally](docs/RUNNING.md), including Intel Macs, and [every command and option](docs/CLI.md).

[![The 3-minute explainer: the push toward London, per layer](docs/media/explainer.gif)](docs/media/README.md)

*From the 3-minute narrated explainer ([about the video](docs/media/README.md)).*

## What you get

**1. A trace.** For one answer, at every layer, which features fired and how hard each one pushed toward the answer.
Here GPT-2 small says " London" for the Eiffel Tower, narrowly over " Paris". The features doing the pushing are
generic "a city goes here" features, not Paris-specific ones.

![Per layer, how hard the features pushed toward " London"](docs/media/trace-eiffel.png)

**2. A proof.** Explanations are hypotheses until an intervention backs them. `prove` switches the top features off
for real, reruns the prompt, and does the same with random active features as a control. Above, switching off the
five marked features drops " London" from 0.081 to 0.007, and " Paris" becomes the top answer. Switching off random
features instead made " London" go up, not down.

**3. Head and neuron scores.** The same push, for the model's own parts: all 144 attention heads and every MLP
neuron. On 32 name-swap prompts, the heads that matter are the circuit a 2022 paper found by hand
([Wang et al.](https://arxiv.org/abs/2211.00593)).

![Which of GPT-2 small's 144 heads matter, mean-ablated](docs/media/ioi-heads.png)

**4. OpenTelemetry.** One trace per prompt: a root span for the forward pass and a span per layer, with each layer's
features as typed, searchable tags. Span lengths are estimates from a benchmark, or a flat 1 ms, and are tagged as
such. Pass a W3C `traceparent` to put the model's spans under your application's request span.

![The trace as OpenTelemetry spans, laid out like Jaeger](docs/media/otel-trace.png)

**5. A link store, with a viewer.** `model-terrarium links` records many prompts into one SQLite file as linked objects:
runs, heads, neurons and features, with the evidence for each link. Ask questions across prompts: which heads
decided the answer most often, or every run where head 9.9 mattered. `links view` writes the store as one static
HTML page.

![The link store viewer: heads ranked across 32 runs, and how often the switch-off proof held](docs/media/viewer.png)

![One run in the viewer: the prompt, what each head read, the top heads and neurons, and the answer](docs/media/viewer-run.png)

## How it works

![The prompt runs once; hooks read each layer; SAEs split it into features; one backward pass gives every part a push; four outputs](docs/media/architecture.svg)

**Where it sits.** Tools like [OpenLLMetry](https://github.com/traceloop/openllmetry) trace the calls around a
model: which prompt went to which provider, how long it took, how many tokens. model-terrarium traces inside one of those
calls, on a model whose weights you run yourself. Its root span can sit under such a call's span, and carries the same
GenAI attribute names.

New to interpretability? [docs/CONCEPTS.md](docs/CONCEPTS.md) explains features, sparse autoencoders, push, proof
and the rest for engineers who already read distributed traces.

## What it has found so far

- **GPT-2 small says London for the Eiffel Tower because a generic city prior wins.** Removing the "city goes here"
  features makes Paris the top answer ([results, 23 Dec](RESULTS.md#23-dec-2026-first-traces-on-gpt-2-small)).
- **The indirect-object circuit, recovered by patching,** matches the published one
  ([results](RESULTS.md#23-dec-2026-evening-the-indirect-object-circuit-by-patching)).
- **A surprise that turned out to be the method.** Zeroing made a layer-0 head look decisive; mean ablation showed
  it isn't, and brought back the paper's circuit. The link store now uses mean ablation and same-layer controls
  ([report](docs/reports/2026-12-28-ioi-head-0-9.md)).
- **Using traces to change the model.** Trace scores choose which heads and neurons GPT-2 small can lose far
  better than chance or weight size, though the savings are small. A traced steering direction fixed capital-city
  recall without training. Fine-tuning any two MLP layers fixed it too, so where the traces pointed didn't matter
  for that failure ([report](docs/reports/2026-12-28-trace-guided-edits.md)).
- **Mixture of experts: keep every weight, run only some.** A small MoE trained from scratch beat a dense model of
  the same compute, and Granite 1B-A400M runs 6 of its 8 experts per token with its tests unchanged. Split into
  experts after training, GPT-2 small loses a lot, though choosing per token still beats removing for good. In the
  link store, two Granite experts drive capital-city recall across countries
  ([report](docs/reports/2026-12-28-mixture-of-experts.md)).
- **Skipping layers per token.** A linear router fitted on GPT-2 small's own traces picks well which tokens skip a
  layer: at three quarters of the layer work, perplexity 96 against 106 for removing whole layers. Without training
  the savings are small, and the attribution trace didn't help choose ([report](docs/reports/2026-12-31-skip-layers.md)).
- **Four results on how models learn, reproduced on a laptop CPU:** superposition, induction heads forming in a
  phase change, grokking, and smaller circuits in weight-sparse models
  ([results, 27 Dec](RESULTS.md#27-dec-2026-reproductions-of-how-models-learn)).

Everything is dated in [RESULTS.md](RESULTS.md), including what didn't work. Longer write-ups are in
[docs/reports/](docs/reports/README.md).

## Docs

| | |
|---|---|
| [Concepts](docs/CONCEPTS.md) | what a trace shows: features, SAEs, push, proof, heads and neurons, the link store, OpenTelemetry |
| [Running locally](docs/RUNNING.md) | install, the tiny preset, real models, Intel Macs, experiments, tests |
| [CLI](docs/CLI.md) | every command and option |
| [Reports](docs/reports/README.md) | one question each, with method, numbers and limits |
| [Results](RESULTS.md) | the dated log of every run |
| [Roadmap](docs/ROADMAP.md) | what exists, what's next |
| [Video](docs/media/README.md) | a 3-minute narrated explainer, and how the pictures are made |
| [Website](https://ingaleniranjan365.github.io/model-terrarium/) | the project page, and [how it's built](site/README.md) |
| [How it works, step by step](https://niranjan-ingale.web.app/writing/model-terrarium/) | a long, illustrated post with audio: features, attribution, proofs, the name-swap circuit, and a mistake the tool made |
| [How GPT-2 works](https://niranjan-ingale.web.app/writing/gpt2-forward-pass/) | the posts before it: how GPT-2 picks the next word, [how it learns](https://niranjan-ingale.web.app/writing/gpt2-training/), and [what turned it into ChatGPT](https://niranjan-ingale.web.app/writing/gpt2-to-chatgpt/) |
| [Explore GPT-2](https://niranjan-ingale.web.app/explore/gpt2-forward-pass/) | two interactive pages: one forward pass through every layer and head, and [one backward pass](https://niranjan-ingale.web.app/explore/gpt2-backward-pass/) |

## Principles

These carry over from [prodproxy](https://github.com/ingaleniranjan365/prodproxy) and
[otel-attach](https://github.com/ingaleniranjan365/otel-attach):

- **Read-only by default.** Hooks only read. Switching parts off happens only in `prove` and the link store's
  proofs, and the result says so.
- **Prove, don't assert.** An explanation counts when an intervention backs it, compared with a random control.
- **Honest labels.** Feature names are hypotheses, and every trace reports how much of each layer the SAE fails to
  explain (`unexplained_variance`).
- **Runs on a laptop.** Small open models, CPU only.

## Where it's going

1. **Traces and proof** for small open models (this).
2. **Software as a model.** Train a tiny model to imitate a piece of software whose code we have, such as an LSM-tree
   key lookup, and use traces to see whether it learned the real rule or a shortcut. The code is the judge.
3. **Physics.** Models trained on simulated systems, such as orbits, predict well without learning the law. Can
   traces show when the true law is in there?

Built on [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens),
[SAELens](https://github.com/jbloomAus/SAELens) and [Neuronpedia](https://www.neuronpedia.org).
Made by [Niranjan Ingale](https://niranjan-ingale.web.app/).

## License

Apache 2.0. See [LICENSE](LICENSE).

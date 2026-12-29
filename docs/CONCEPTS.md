# What a model-terrarium trace shows, for engineers new to interpretability

If you read distributed traces at work, you already have most of the intuition. This page maps it across, one term
at a time. Each term is defined before it's used.

![How model-terrarium works](media/architecture.svg)

## A forward pass is a request

A language model turns a prompt into a prediction for the next token in one **forward pass**. That pass goes through
the model's layers in order, like a request going through services.

- **Token:** a piece of text the model reads as one unit, often a word or part of one. " Paris" is one token in
  GPT-2.
- **The residual stream** is the request's state as it moves through the layers: a vector per token, 768 numbers in
  GPT-2 small. Each layer reads it and adds its own contribution back.
- **A layer** is an attention block, which moves information between tokens, then an MLP block, which transforms it.
  GPT-2 small has 12. model-terrarium makes one span per layer.
- **Logit:** the model's raw score for each possible next token. The softmax turns scores into probabilities.

## Why raw numbers aren't enough: superposition

You might expect each of the 768 numbers, or each neuron, to mean one thing. Usually it doesn't. Models pack far more
concepts than they have dimensions into overlapping directions; the term is **superposition**
([Elhage et al., 2022](https://transformer-circuits.pub/2022/toy_model/index.html)). So "neuron 412 fired" rarely
tells you anything.

## Features: sparse autoencoders

A **sparse autoencoder (SAE)** is a separate small network, trained on one layer's residual-stream vectors, that
rewrites each vector as a sum of a few directions out of many thousands
([Bricken et al., 2023](https://transformer-circuits.pub/2023/monosemantic-features/index.html)).

- **Encoder:** 768 numbers in, 24,576 numbers out, with most set to zero. **Decoder:** each of those 24,576 has a
  direction of 768 numbers; adding up active ones times their sizes rebuilds the vector.
- **Feature:** one of those directions. Many are readable: one fires on French place names, another on the end of a
  list.
- **Activation:** how strongly a feature is present at this token. A trace lists the strongest. "Active" counts how
  many are above zero, usually a few dozen.
- **Unexplained variance:** the share of the vector the SAE's rebuild misses. If it's high, the features tell only
  part of the story. Every trace reports it per layer.
- **Labels:** descriptions of what a feature fires on. model-terrarium takes them from
  [Neuronpedia](https://www.neuronpedia.org), where they are generated automatically from examples. **They are
  hypotheses.**

The GPT-2 small preset uses Joseph Bloom's open SAEs (`gpt2-small-res-jb`, one per layer, at the input of each
layer). The Gemma preset uses Google DeepMind's [Gemma Scope](https://arxiv.org/abs/2408.05147).

## Which features mattered: push

A feature can fire strongly and still not matter for the answer. **Push** (attribution, in the code) estimates how
much each feature moved the answer's logit:

> push = activation × (the feature's direction · the slope of the answer's logit with respect to the residual stream)

The **slope** (gradient) comes from one backward pass from the answer's logit, the same machinery training uses, but
nothing is updated. One backward pass gives a slope for every feature at every layer at once. Positive push means
toward the answer, negative means away.

Push is a first-order estimate: quick, and exact only if the model were straight lines near this input. That's why
there's a proof step. On name-swap prompts, the estimates correlated with real switch-offs at r = 0.91 (zeroing) and
0.96 (mean ablation) ([report](reports/2026-12-28-ioi-head-0-9.md)).

## Proof: switch it off and see

`prove` removes the chosen features from the residual stream where they fired, reruns the prompt, and measures how
much the answer's probability drops. As a control, it does the same with random active features at the same layers.

- If removing the chosen features hurts much more than removing random ones, the verdict is **causal**.
- If not, the verdict is **not shown**.

This is the model version of replaying an incident before and after a fix. Researchers call related techniques
**ablation** and **activation patching** ([Heimersheim and Nanda, 2024](https://arxiv.org/abs/2404.15255)).

### Zeroing versus mean ablation

How you switch a part off matters.

- **Zero ablation** sets the part's output to 0. Some parts write nearly the same vector on every input, and later
  layers were trained to expect it. Zeroing them breaks everything downstream, so they look decisive without doing
  anything specific to this prompt.
- **Mean ablation** replaces the part's output with its average over reference prompts. It keeps the model on its
  usual inputs and removes only what's specific to this prompt. The paper that mapped the name-swap circuit used it.

model-terrarium learned this the hard way: zeroing made head 0.9 look like the most important head on name-swap prompts;
mean-ablated, it barely matters ([report](reports/2026-12-28-ioi-head-0-9.md)). The link store's proofs use mean
ablation when given reference prompts (`--means-from`) and always compare with random parts from the same layer.

## Heads and neurons

The residual stream is a sum of what every part wrote into it, so each part's share can be separated.

- **Attention head:** one of the 12 parallel attention units in each layer, 144 in GPT-2 small. Named `layer.head`,
  counting from 0: head 9.9 is layer 9, head 9 in TransformerLens numbering.
- **MLP neuron:** one of the 3,072 units in each layer's MLP.
- **Reads:** where a head attends from the predicting token. It says where the head reads, not what it copies.

model-terrarium gives every head and neuron a push toward the answer, measured on the **logit difference** (right answer
minus a wrong one) when you give a wrong token, so parts that boost every name equally don't score.

**Direct and total effect.** A part's **direct effect** is what it writes straight to the answer. Its **total
effect** includes what later parts do because of it. They can differ a lot: name mover 9.9 has the biggest direct
push toward the right name, but mean-ablating it costs little, because other heads make up for it. Papers call this
self-repair ([McGrath et al., 2023](https://arxiv.org/abs/2307.15771)).

## The link store

One trace answers "what drove this answer". The **link store** answers questions across many: which heads decided
the answer most often, every run where head 9.9 mattered, did it always read the right name.

It saves runs as **objects** and **links** in one SQLite file:

- **objects:** runs (prompt, answer, probability), and components (heads, neurons, SAE features);
- **links:** `pushes_toward` (a component's push in a run), `reads` (what a head attended to), `confirmed_by` (a
  switch-off proof against controls, with the method named).

`model-terrarium links top`, `component` and `run` query it; `links view` writes it as one static HTML page with the data
embedded and nothing fetched.

## OpenTelemetry and Jaeger

`trace --otlp` sends one OpenTelemetry trace per prompt to any OTLP endpoint, such as Jaeger, Grafana Tempo or an
OpenTelemetry Collector.

- **Spans:** a root span `forward` and one child span per layer.
- **Tags on each layer span:** `model_terrarium.layer`, `.active_features`, `.unexplained_variance`, `.attribution_sum`,
  `model_terrarium.top_feature.id`, `.attribution`, and per feature `model_terrarium.feature.<rank>.id`, `.activation`,
  `.attribution`, `.label`, ranked by push. Each feature is also an event on the span.
- **Tags on the root:** the prompt, the target, the top predictions.
- **Timing:** per-layer time isn't measured for the request. With a timings file from
  [experiments/time_layers.py](../experiments/time_layers.py), each layer span lasts that layer's benchmark mean,
  tagged `model_terrarium.timing = "estimated"` with `model_terrarium.timing_source`. Without one, every layer gets 1 ms,
  tagged `"synthetic"`: the order is real, the lengths are not.
- **Parent:** pass a W3C `traceparent` to put the model's spans under an application's request span, so a request
  and the model's internals are one trace.

Why a trace backend helps: you search and filter on the tags across many requests, like "layer spans where
`unexplained_variance` > 0.1" or "requests whose top feature at layer 11 is X", with tools you already run.

![The Eiffel trace as spans](media/otel-trace.png)

## What a trace can't tell you

- **Explanations are partial.** SAEs miss part of each activation, and a feature's meaning can be broader or narrower
  than its label.
- **A causal effect on one prompt is not a general rule.** Test many prompts before saying a feature "does"
  something. That's what the link store is for.
- **One part at a time misses teamwork.** Single ablations miss parts that only matter together and backups that take
  over. Path patching separates direct and indirect paths; it's on the [roadmap](ROADMAP.md).
- **Small models are not frontier models.** GPT-2 small is a good place to learn and test methods; findings don't
  automatically transfer.

## Further reading

- [ARENA](https://github.com/callummcdougall/ARENA_3.0), chapter 1: a free, hands-on curriculum for
  transformer interpretability.
- Anthropic: [Toy Models of Superposition](https://transformer-circuits.pub/2022/toy_model/index.html) (2022),
  [Towards Monosemanticity](https://transformer-circuits.pub/2023/monosemantic-features/index.html) (2023),
  [On the Biology of a Large Language Model](https://transformer-circuits.pub/2025/attribution-graphs/biology.html)
  (2025), and the open-source [circuit-tracing tools](https://www.anthropic.com/research/open-source-circuit-tracing), with
  attribution graphs on Neuronpedia.
- Wang et al., [Interpretability in the Wild](https://arxiv.org/abs/2211.00593) (2022): the name-swap circuit in
  GPT-2 small.
- Google DeepMind: [Gemma Scope](https://arxiv.org/abs/2408.05147) (2024), open SAEs for every layer of Gemma 2.
- Heimersheim and Nanda, [How to use and interpret activation patching](https://arxiv.org/abs/2404.15255) (2024).
- Zhang and Nanda, [Towards Best Practices of Activation Patching](https://arxiv.org/abs/2309.16042) (2023).

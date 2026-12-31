# Roadmap

model-terrarium started on 23 Dec 2026. This page says what it's for, what exists, and what's next. Results, including
negative ones, will go in `RESULTS.md` with dates.

## Goal

Make what happens inside a language model as easy to inspect as a request in a distributed system:
- a trace per prompt;
- in the tools engineers already use (OpenTelemetry, Jaeger, Grafana);
- with causal proof of what mattered;
- on a laptop.

## Now

- `trace`: SAE features per layer, ranked by activation and by attribution, with Neuronpedia labels as hypotheses.
- A `tiny` preset (28 Dec 2026): a random model with random SAEs, so every command and test runs with no download.
- `prove`: switch features off and compare with random controls.
- OpenTelemetry export (one span per layer) and JSON.
- Presets: GPT-2 small (`gpt2-small-res-jb` SAEs) and Gemma 2 2B (Gemma Scope).
- `links` (28 Dec 2026): a SQLite store of runs, components (heads, neurons, features) and links (pushes toward,
  reads, confirmed by), with queries across prompts. First version; see below for what it lacks.
- Experts as link-store components (28 Dec 2026), and `model_terrarium.moe`: split a GPT-2 style model's MLPs into
  experts with a learned router and run only the chosen ones.
- `links view` (28 Dec 2026): the link store as one self-contained HTML page: components ranked across runs, every
  run where one mattered, and one run's linked objects as a diagram, with the evidence numbers shown.
- Mean ablation and same-layer controls in the link store (28 Dec 2026), after zero ablation made a layer-0 head look
  decisive on IOI ([report](reports/2026-12-28-ioi-head-0-9.md)); `links batch --means-from` on the command line.

## Next

1. **Path patching** to separate a component's direct and indirect effects, and links between components (head A's
   output read by head B) in the link store. Single-component ablation misses backups that take over: name mover 9.9
   has the biggest direct push on name-swap prompts, yet mean-ablating it costs little.
2. **Compare across versions:** the same component across model checkpoints or fine-tunes, in the link store and as
   OpenTelemetry metrics, with a Grafana dashboard.
3. **Follow-ups to the trace-guided edits** ([report](reports/2026-12-28-trace-guided-edits.md)):
   - a failure that needs one specific fact changed, where the location of the fix should matter (ROME-style
     single-layer edits), to test whether traces pick the right layer when it counts;
   - gated steering: switch a steering direction on only when a trace or a small classifier says the question is the
     kind it was made for, and measure the side effects at several scales;
   - full fine-tuning at a lower learning rate, as a fairer baseline;
   - weight-level pruning scored with traces, against SparseGPT and Wanda.
4. **Follow-ups to the mixture-of-experts report** ([report](reports/2026-12-28-mixture-of-experts.md)):
   - OLMoE-1B-7B (64 experts, open data) on a spot VM: the same fewer-experts sweep and expert link store;
   - grouped matrix-multiply kernels for experts, so the speed results measure the idea and not a Python loop;
   - always-on experts kept as shared experts, the rest routed, in the GPT-2 split;
   - a ReLU version of GPT-2 small (fine-tuned) before splitting, to test whether sparse activations are what made
     MoEfication work in the papers.
5. **Follow-ups to the layer-skipping report** ([report](reports/2026-12-31-skip-layers.md)):
   - a short fine-tune with skipping on, to see how much of the lost quality comes back;
   - a router trained on the measured cost of skipping, in place of the size or the push;
   - skipping while generating text, with a key-value cache.
6. **OpenTelemetry conventions for model internals:** a written proposal for attribute names, like the GenAI
   conventions for model calls.
7. **Release 0.1 on PyPI.**

Done from the earlier list: first results on known cases (factual recall, the name-swap circuit, checked against
the literature), patching across prompts (clean vs corrupted, and attribution patching for every head in one
backward pass), and the link store's viewer, and using traces to change a model against blind baselines (pruning, fine-tuning and
steering on GPT-2 small, [report](reports/2026-12-28-trace-guided-edits.md)), and mixture of experts (GPT-2 split into
experts, a tiny MoE trained from scratch, and Granite 1B-A400M's experts in the link store,
[report](reports/2026-12-28-mixture-of-experts.md)), and skipping layers per token on GPT-2 small
([report](reports/2026-12-31-skip-layers.md)).

## Then: two research directions

- **Software as a model.** Train small models to imitate pieces of real software, such as a key-value store's lookup
  or a pipeline transform, with the code as the judge. Use traces to check whether the model learned the rule or a
  shortcut. Precedent: learned index structures (Kraska et al., 2018) and Bourbon, a learned index for LSM trees
  (OSDI 2020).
- **Physics.** Models trained on simulated systems, such as orbits, can predict well without learning the law (Vafa et
  al., 2025), and the right inductive biases help (Liu et al., 2026). The aim: reproduce that at laptop scale and use
  traces and interventions to test whether a law is present.

## Reproducing frontier-lab results (started 27 Dec 2026)

How models learn, checked at laptop scale with model-terrarium's habits (an intervention and a control for every claim).
Each is an experiment in `experiments/`, run on the Mac's queue; results go in `RESULTS.md`.

| Experiment | Paper | What it checks |
|---|---|---|
| `superposition.py` | Toy Models of Superposition (Elhage et al., Anthropic, 2022) | More features than dimensions once features are sparse; the pentagon geometry |
| `induction_heads.py` | In-context Learning and Induction Heads (Olsson et al., Anthropic, 2022) | Induction heads and a previous-token head form together in a sudden phase change; ablation shows which heads carry it |
| `grokking.py` | Grokking (Power et al., OpenAI, 2022); Progress Measures for Grokking (Nanda et al., 2023) | Memorise first, generalise much later; Fourier key frequencies; restricted and excluded loss as progress measures |
| `weight_sparse.py` | Weight-sparse transformers have interpretable circuits (Gao et al., OpenAI, 2025) | Sparse-weight models need smaller circuits for the same task: 6.6–7.3× here, about 16× in the paper |

Next candidate: the induction-head formation watched through model-terrarium's OpenTelemetry export, one trace per
checkpoint.

## Principles

- Observe first.
- Read-only by default.
- Prove with an intervention and a control.
- Label hypotheses as hypotheses.
- Same pinned versions everywhere.
- No paid compute.
- Report what didn't work.

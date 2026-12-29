# Can traces make GPT-2 small cheaper, or more accurate?

*28 Dec 2026. GPT-2 small on an Intel Mac CPU (torch 2.2.2). Layers and heads count from 0, as in TransformerLens:
head 9.9 is layer 9, head 9. Runs r26, r27 and r28 in the experiment queue.*

## In short

- **Cheaper: traces pick what to remove far better than chance or weight size, but the savings are small.**
  - Ranked by trace scores, 30% of the attention heads can go with indirect object identification (IOI) still at
    100% and capital-city recall at 33% (38% before).
  - Removing 30% at random leaves IOI at 77% and capitals at 23%. Removing the 30% with the smallest weights leaves
    30% and 0%.
  - 25% of the MLP neurons can also go with both tests unchanged.
  - But the model only gets 5–9% smaller and at most 1.14× faster on a CPU, and its perplexity on ordinary text still
    rises by 30% or more. That's a model trimmed for two tests, not a free saving.
- **More accurate: GPT-2 small knew the capitals all along, and a small fix brought them out.**
  - The failure here was wording. GPT-2 got 0% of "The capital of Kenya is" prompts while getting 57–66% of "Kenya
    has its capital in".
  - Fine-tuning just 2 of the 12 MLP layers for 150 steps on 28 countries took the 19 held-out countries from 0% to
    98–100%, with perplexity going from 76 to about 81.
  - The layers the traces picked did no better than random ones, or than the least involved.
  - Fine-tuning the whole model at the same learning rate fixed the capitals too, but wrecked everything else
    (perplexity above 100,000).
  - Steering with a direction read off the traces, with no training at all, took held-out countries from 0% to 93%.
    It hurts other tasks if it's always on, though, so it has to be switched on only for the questions it is for.
- **The trace scores themselves are sound.** The scores used here estimate mean ablation in one backward pass. Over
  all 144 heads, they ranked the heads almost exactly as real mean ablation did (Spearman 0.98 on both tasks). The
  biggest miss was head 0.9 on capitals, the same early head as in the
  [head 0.9 report](2026-12-28-ioi-head-0-9.md).

## The question

model-terrarium measures which parts of a model pushed an answer, and by how much. The question here is whether that
information is useful for changing the model:

1. Can it pick parts to remove, so the model is cheaper and faster, without losing what you need?
2. Can it pick where to fix a mistake, so the model is more accurate, without breaking other things?

Each answer is compared with blind baselines: random choices, and choices by weight size.

## What we ran

**Test suites.** Each suite has a train split, used to choose what to change, and held-out splits, used only to
measure the result.

| Suite | Train | Held out | Measure |
|---|---|---|---|
| IOI ([Wang et al. 2022](https://arxiv.org/abs/2211.00593)) | 200 prompts from 4 templates | 200 prompts from 4 other templates | accuracy: logit(right name) > logit(wrong name) |
| Capital cities | 28 countries × 3 wordings (84 prompts) | the same countries in 2 new wordings; 19 new countries in the train wordings; and new countries in new wordings (151 prompts) | the capital is the top next token |
| Ordinary text | 32 × 128 tokens of wikitext-2 | another 32 × 128 tokens | perplexity, to show damage nothing else measures |

Only capitals whose name is one GPT-2 token were used (47 of 106 in the list). Countries were split 60/40 at random,
with a fixed seed.

**Trace scores** (`model_terrarium.edit.scores`). For every head, MLP neuron and layer, on every prompt, the score is
(activation − its average) · gradient of the metric, summed over positions. This is the push `model-terrarium links`
records, measured against the part's average rather than against zero. It estimates what replacing the part with its
average would do, so it is a first-order estimate of mean ablation (attribution patching, [Nanda
2023](https://www.neelnanda.io/mechanistic-interpretability/attribution-patching); [Syed et al.
2023](https://arxiv.org/abs/2310.10348)). The metrics are:

- IOI: the logit difference between the right and wrong name;
- capitals: the log-probability of the capital;
- ordinary text: the mean log-probability of each next token.

A part's importance is its mean absolute score. "Task" scores use the IOI and capitals train prompts, and "general"
scores use the train text.

**Removing parts for real** (`model_terrarium.edit.Pruned`). This is a plain PyTorch forward pass built from the model's
weights, which leaves the removed parts out of the matrices. A removed head's or neuron's average output is folded
into a bias, and so is a skipped layer's. That makes the result identical to mean ablation; a test checks this against
TransformerLens hooks. Because the matrices really shrink, weight counts and CPU time can be measured.

The comparisons were written into the script's docstring before it ran, and all of them are reported here.

- `experiments/trace_guided_edit.py`: run r26, 67 minutes.
- `experiments/trace_guided_steer.py`: run r27, 3 minutes. It uses the same splits and confirms the same baseline
  numbers.
- `experiments/trace_guided_latency.py`: run r28, 9 minutes. It rebuilds the same variants and re-measures accuracy,
  which matches r26 exactly.

Raw outputs are in [results/2026-12-28-trace-guided-edits/](../../results/2026-12-28-trace-guided-edits/),
[…-steer/](../../results/2026-12-28-trace-guided-steer/) and
[…-latency/](../../results/2026-12-28-trace-guided-latency/). Charts come from
`experiments/plot_trace_guided_edit.py`.

**The full model.**

- IOI: 100% on held-out templates (mean logit difference 4.0).
- Capitals: 37.8% held out, by wording:
  - train wordings, train countries: 0%;
  - train wordings, new countries: 0%;
  - new wordings, train countries: 57.1%;
  - new wordings, new countries: 65.8%.
- Perplexity: 76.4.
- Weights: 163.0M. That counts the input and output embedding matrices separately; GPT-2 ties them, giving 124M
  unique weights.

## Check first: do the trace scores match real mean ablation?

Before using the scores, every one of the 144 heads was mean-ablated for real, one at a time, on the train prompts.

![Each head's estimated effect against its real mean-ablation effect](2026-12-28-trace-guided-edits/score-check.png)

| Task | Spearman, importance (mean absolute effect) | Pearson, signed mean effect | Top 10 shared |
|---|---|---|---|
| IOI | 0.983 | 0.939 | 7 of 10 |
| Capitals | 0.985 | 0.936 | 7 of 10 |

On IOI, the heads with the largest real effect are Wang et al.'s circuit:

- 10.7 (−1.52) and 11.10 (−0.88), the negative name movers;
- 8.6 (+1.22) and 8.10 (+1.02), S-inhibition;
- 5.5 (+0.83) and 5.9 (+0.78), induction.

The one large miss is on capitals: head 0.9 is estimated at −0.22 and really measures −1.09. A first-order estimate
underrates heads whose removal changes everything downstream, which is the same lesson as the
[head 0.9 report](2026-12-28-ioi-head-0-9.md).

## Cheaper: removing heads, neurons and layers

Parts were removed least important first, at several fractions. There are four ways of choosing what goes:

- task trace scores;
- general trace scores;
- weight magnitude (‖W_V·W_O‖ for a head, ‖w_in‖·‖w_out‖ for a neuron, the total weight norm for a layer);
- random, with 3 seeds.

### Heads

![Removing heads: IOI, capitals and perplexity against the share removed](2026-12-28-trace-guided-edits/prune-head.png)

| Removed | Chosen by | IOI | Capitals | Perplexity |
|---|---|---|---|---|
| none | — | 100% | 38% | 76 |
| 30% (43 heads) | task trace | **100%** | **33%** | 99 |
| 30% | general trace | 76% | 4% | 101 |
| 30% | weight size | 30% | 0% | 735 |
| 30% | random (mean of 3) | 77% | 23% | 132 (median) |
| 50% (72 heads) | task trace | **98%** | **30%** | 186 |
| 50% | random | 45% | 8% | 187 |

Task scores keep the tests: IOI stays at 98–100% up to half the heads removed. General scores keep perplexity lowest
at 10–20%, but the tests fall faster. That trade-off is the main finding. Removing parts by what one set of tests
needs keeps those tests and costs everything else. This matches [Michel et al. 2019](https://arxiv.org/abs/1905.10650)
and [Voita et al. 2019](https://arxiv.org/abs/1905.09418): many heads can go, and the few specialised ones do the
heavy lifting. Weight size is a poor guide for heads; it is worse than random here.

### MLP neurons

![Removing MLP neurons](2026-12-28-trace-guided-edits/prune-neuron.png)

| Removed | Chosen by | IOI | Capitals | Perplexity |
|---|---|---|---|---|
| 25% (9,216 neurons) | general trace | **100%** | **38%** | **102** |
| 25% | task trace | 100% | 38% | 142 |
| 25% | weight size | 83% | 16% | 310 |
| 25% | random | 30% | 0% | 1,069 (median) |
| 50% | general trace | 95% | 32% | 252 |

For neurons, the general scores are best on everything at 10–50%. Random removal is far worse here than for heads: a
quarter of the neurons chosen at random takes the model apart. At 10% removed by general scores, capitals rose to 44%.
That's 10 more prompts out of 151, which may be noise.

### Whole layers

![Removing whole layers](2026-12-28-trace-guided-edits/prune-layer.png)

- **Task scores** removed layer 3, then layer 10:
  - IOI 96%, capitals 30%, perplexity 109 with two layers gone;
  - IOI 84%, capitals 11% at three.
- **General scores** removed layer 9 first: IOI 100%, capitals 36%, perplexity 90.
- **Random and weight-size choices** hit early layers that the model can't do without:
  - one random seed removed layer 0 first, and perplexity went to 88,451;
  - another seed, and weight size, removed layer 1 first, and perplexity went to 1,979.

[Gromov et al. 2024](https://arxiv.org/abs/2403.17887) found that large models can lose many of their deeper layers
with little damage. GPT-2 small, with only 12 layers, has much less to spare.

### Early exit

The model was stopped after k layers and the answer read with the last layer's readout (the logit lens,
[nostalgebraist 2020](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens)). On the train
prompts, 10 layers was the fewest within 1 point of the full model.

On held-out prompts, 10 layers kept IOI at 100% and capitals at 37%, but perplexity went to 1,730. The logit lens reads
GPT-2's middle layers poorly for ordinary text. Methods that exit early in practice, like CALM
([Schuster et al. 2022](https://arxiv.org/abs/2207.07061)), train the model or its exits for it and decide per token.

### What it saves on a CPU

![Speed-up and what each variant keeps](2026-12-28-trace-guided-edits/cost.png)

r26 timed each variant once, while the machine was busy: the full model measured 75 ms in one place and 99 ms in
another. So r28 rebuilt the variants and timed them in 15 interleaved rounds:

- **Neurons −25%** (either score): 1.12–1.14× faster on 8 × 128 tokens, 8.7% fewer weights, both tests unchanged.
- **Heads −30%:** 1.01× faster on 8 × 128 tokens. Heads are a small share of the compute.
- **Early exit after 10 layers:** 1.14× faster.

The biggest single cost doesn't shrink at all. Turning the final vector into 50,257 next-token scores takes about a
fifth of the time in the earlier per-layer benchmark (14.5 of 77 ms).

## More accurate: fixing the capitals

### Fine-tuning a few layers

The traces said which MLP layers matter most for recalling capitals on the train prompts: layers 2 and 1 (least: 11
and 9). Four arms were trained on the same 84 train prompts, with the same 150 steps, batch of 16 and learning rate
(AdamW, 1e-4), over 3 seeds:

- the 2 most involved MLP layers;
- the 2 least involved;
- 2 random MLP layers;
- the whole model.

![Fine-tuning arms: accuracy by cell, and perplexity after](2026-12-28-trace-guided-edits/finetune.png)

| Arm | Weights trained | New countries | New wording | Both new | IOI | Perplexity |
|---|---|---|---|---|---|---|
| before | — | 0% | 57% | 66% | 100% | 76 |
| most involved (2, 1) | 9.4M | 98% | 100% | 97% | 99% | 81 |
| least involved (11, 9) | 9.4M | 100% | 98% | 93% | 99% | 79 |
| random 2 layers | 9.4M | 99% | 100% | 97% | 99% | 82 |
| whole model | 163M | 94% | 100% | 89% | 39% | 248,641 |

Means over 3 seeds; every arm reached 100% on train.

Every 2-layer arm fixed the capitals, including countries it never saw, with a small rise in perplexity. GPT-2 small
already knew these capitals (it named most of them in other wordings), so the fix only had to change how the question
was answered, and any two MLP layers could learn that. The trace's choice of layers didn't help this time. A failure
that needs a specific fact changed, like [ROME](https://arxiv.org/abs/2202.05262)'s single-layer edits, is the case
where location should matter. That wasn't tested here.

Full fine-tuning at this learning rate overfit badly: train loss went to 0.0, IOI fell to 39% and perplexity rose
above 100,000. A lower rate would likely help. The point stands that changing everything risks everything, while
changing 6% of the weights didn't.

### Steering

Every train prompt was answered wrongly, so r26's planned steering vector (the average of correct prompts minus the
average of wrong ones) had nothing to use. r27 took the direction from the traces instead.

- **Trace direction:** the average gradient of log p(capital) with respect to the residual stream before a layer. That
  is the direction that most raises the right answer.
- **Answer-token direction:** the average output embedding of the capitals, minus the average over the vocabulary. It
  is built from the answers alone, with no trace.
- **Random:** three random directions.

Each was added at the last position. The layer and scale were chosen on train prompts only, and the scale is a
multiple of the residual stream's average size there.

![Steering: accuracy by cell, and IOI accuracy if always on](2026-12-28-trace-guided-edits/steering.png)

| Direction | Layer, scale | Train | New countries | New wording | Both new | IOI, if always on | Perplexity, added at every position |
|---|---|---|---|---|---|---|---|
| none | — | 0% | 0% | 57% | 66% | 100% | 76 |
| trace | 2, 2.0 | 88% | **93%** | 84% | 92% | 62% | 2,462 |
| answer token | 6, 1.0 | 76% | 88% | 82% | 82% | 86% | 16,156 |
| random (3) | — | 0–21% | 0–39% | 52–55% | 58–74% | 82–100% | 85–1,383 |

The trace direction fixed most of the capitals with no training, and did better than the answer-token direction. But
added to every prompt, it drops IOI to 62%. A steering vector is only safe when applied to the questions it was made
for: a trace or a classifier would have to decide when to switch it on. The chosen scale was the largest tried, and
smaller ones also worked on train prompts (74–85%), but their side effects weren't measured. This is activation
addition ([Turner et al. 2023](https://arxiv.org/abs/2308.10248)), with the direction taken from a gradient rather
than from a pair of prompts.

## What this means

- **For cost:** trace scores are a much better guide to what a model can lose than chance or weight size, and they
  are cheap (one backward pass per batch). They agree with real mean ablation at a Spearman correlation of 0.98. Large
  structured savings on a small model are limited by what doesn't shrink (the embeddings and the final readout) and by
  how much else breaks. The fair claim: they let you specialise a model to a job and know what you gave up. Unstructured
  pruning at scale ([SparseGPT](https://arxiv.org/abs/2301.00774), [Wanda](https://arxiv.org/abs/2306.11695)) uses
  related ideas, weights times activations, and recovers far more.
- **For accuracy:** the traces were most useful as a diagnosis, not as a location. They showed the knowledge was
  there and the failure was in the wording, so a small fix would do, and it did. Choosing which layers to fine-tune
  from the traces wasn't better than chance for this kind of failure. Steering along a traced direction worked without
  training, but needs gating.

## Limits

- One small model (GPT-2 small), two narrow tests, and 4,064 tokens of ordinary text. The held-out capitals are only
  151 prompts (19 new countries), so differences of a few points are noise.
- Mean ablation uses one average per part, not per position.
- Fine-tuning used one learning rate for every arm. Full fine-tuning would very likely do better at a lower one.
- Speed is CPU only, with a plain PyTorch forward pass. On a GPU, removing heads or neurons changes speed differently.
- Steering side effects were measured only at the chosen scale.

## References

- Wang et al. 2022, Interpretability in the Wild: a circuit for indirect object identification in GPT-2 small.
  https://arxiv.org/abs/2211.00593
- Michel, Levy and Neubig 2019, Are Sixteen Heads Really Better than One? https://arxiv.org/abs/1905.10650
- Voita et al. 2019, Analyzing Multi-Head Self-Attention: Specialized Heads Do the Heavy Lifting, the Rest Can Be
  Pruned. https://arxiv.org/abs/1905.09418
- Frantar and Alistarh 2023, SparseGPT. https://arxiv.org/abs/2301.00774
- Sun et al. 2023, A Simple and Effective Pruning Approach for Large Language Models (Wanda).
  https://arxiv.org/abs/2306.11695
- Gromov et al. 2024, The Unreasonable Ineffectiveness of the Deeper Layers. https://arxiv.org/abs/2403.17887
- Schuster et al. 2022, Confident Adaptive Language Modeling (CALM). https://arxiv.org/abs/2207.07061
- nostalgebraist 2020, interpreting GPT: the logit lens.
  https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens
- Meng et al. 2022, Locating and Editing Factual Associations in GPT (ROME). https://arxiv.org/abs/2202.05262
- Turner et al. 2023, Activation Addition: Steering Language Models Without Optimization.
  https://arxiv.org/abs/2308.10248
- Nanda 2023, Attribution Patching: Activation Patching At Industrial Scale.
  https://www.neelnanda.io/mechanistic-interpretability/attribution-patching
- Syed, Rager and Conmy 2023, Attribution Patching Outperforms Automated Circuit Discovery.
  https://arxiv.org/abs/2310.10348
- Merity et al. 2016, Pointer Sentinel Mixture Models (wikitext-2). https://arxiv.org/abs/1609.07843

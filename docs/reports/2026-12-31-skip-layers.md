# Can each token skip the layers it doesn't need?

*31 Dec 2026. GPT-2 small, frozen, on an Intel Mac CPU (torch 2.2.2, 6 threads). Run r39 in the experiment queue,
43 minutes. Script: [experiments/skip_layers.py](../../experiments/skip_layers.py); code:
[model_terrarium.skip](../../src/model_terrarium/skip.py). Run outputs:
[results/2026-12-31-skip-layers/](../../results/2026-12-31-skip-layers/).*

## In short

- **Choosing per token beats removing whole layers, but only when the choice is good.** At three quarters of the
  layer work, held-out perplexity is 96 with a small linear router picking the tokens, against 106 for removing three
  whole layers and 104 for random tokens. At equal compute, the router's lead over whole layers is 5 to 7 points
  between 83% and 67% of the layer work, and none at 92% or 58%.
- **The router is cheap and predicts well.** One linear map per layer, fitted in closed form on the frozen model's
  traces, predicts how much a layer will change a token with a rank correlation of 0.69 to 0.99. A decider that knew
  the true sizes did no better.
- **The attribution trace didn't help here.** Predicting a layer's push on the next-token prediction before the layer
  runs works poorly (rank correlation 0.15 to 0.34), and a router built on it was never better than the size router.
- **Skipped tokens should stay visible, and get the layer's average output.** Hiding them from the other tokens
  raised perplexity from 96 to 108. Adding nothing in place of the average raised it from 109 to 169.
- **The savings are small.** Three quarters of the layer work is 14% fewer multiply-adds per token, because the
  50,257-word readout doesn't shrink and skipped tokens still compute their keys and values. On a CPU the router saved
  7% of the time on a batch of 8 texts, and was 9% slower than the full model on one short text.
- **Quality drops fast without training.** Perplexity goes from 69.5 to 96 at 75% of the layer work, and to 137 at
  67%. Mixture-of-Depths trains its router together with the model; here GPT-2 stayed frozen, as with the experts in
  the [mixture-of-experts report](2026-12-28-mixture-of-experts.md).
- **Function words and punctuation skip the most, and pieces inside words the least,** the opposite of the guess
  for word pieces.

## The question

GPT-2 small runs every token through all 12 layers. Some tokens may need less, such as a comma or the second half of
a word. If each token decides, right before each layer, whether to run it: how much compute does that save, and at
what cost in quality? Does deciding per token beat removing the same share of layers for every token, as in the
[trace-guided edits report](2026-12-28-trace-guided-edits.md)? And can model-terrarium's traces make the decision?

## What we ran

- **Skipping for real.** `Skipper` runs the queries, attention, output projection and MLP only for the tokens that
  run a layer. A token that skips adds the layer's average output instead (mean fill) and still provides its key and
  value, so the tokens that run can read it (visible). In the invisible variant, as in Mixture-of-Depths, they can't.
  The first position always runs. With every layer run, `Skipper` matches the model to within 4 × 10⁻⁵ (checked in
  this run), and the tests compare it with TransformerLens hooks.
- **Deciders.** Each sees only the token's residual stream before the layer, so each would also work while
  generating text.
  - Size router: one linear map per layer that predicts log ‖what the layer adds to this token, minus its average‖²,
    fitted by ridge regression on 20,320 training tokens.
  - Push router: the same, predicting the log of the squared push toward the next token (the layer's change times
    the gradient, with the next token sampled from the model). This is model-terrarium's attribution trace.
  - Random tokens: a fixed random choice at the same share per layer.
  - Ceiling, not a real decider: the true size, which needs the layer to be run first.
  - Whole layers: the same layers removed for every token.
- **Budgets.** A greedy search on 16 training chunks. Start with every token running every layer, then repeatedly
  cut one layer's share of tokens by a quarter (whole layers: remove one layer), taking the cut that raises the
  training loss least, down to half of the layer work. Each decider gets its own budget; in S2 the others use the size
  router's.
- **Data.** wikitext-2 (raw); held-out perplexity on 64 test chunks of 128 tokens. The name-swap and capital-city
  prompts are those of the trace-guided edits report.
- **Pre-registered** in the script before the run: five comparisons, S1 to S5, with what we expected for each. All
  are reported below, whatever the outcome.

## Per token or whole layers (S1)

Held-out perplexity; the full model is at 69.46.

| Layer work | Whole layers | Size router (its share) | Random tokens |
|---|---|---|---|
| 91.7% | 72.26 | 71.69 (92.9%) | 72.26 |
| 83.3% | 84.21 | 77.27 (84.7%) | 83.57 |
| 75.0% | 106.05 | 95.95 (76.2%) | 104.24 |
| 66.7% | 146.75 | 136.69 (67.2%) | 150.13 |
| 58.3% | 221.22 | 210.78 (59.5%) | 232.85 |
| 50.0% | 375.86 | 322.31 (51.0%) | 364.64 |
| *Whole layers at the router's share* | *71.8, 82.2, 103.0, 144.1, 210.4, 357.3* | | |

![Held-out perplexity against the share of the layer work, for each decider](../../results/2026-12-31-skip-layers/skip.png)

- Random tokens with their own budget do about as well as whole layers: within 2 points down to 75%, 3 points at 67%,
  and about 11 points either way below that. Skipping per token gains nothing by itself; the gain comes from choosing the tokens.
- The routers' thresholds are set on training text, and on held-out text the size router did 0.5 to 1.4 points more of
  the layer work than its target. The last row interpolates the whole-layer curve to the router's share. The lead
  that remains is 0.2, 5.0, 7.0, 7.4, −0.4 and 35 points. At 50% every variant is broken, with perplexity above 300.
- Expected: per token at least as good as whole layers. It was, in the middle of the range.

## Does choosing the tokens matter? (S2)

All with the size router's budget per layer:

| Layer work | Size router | Push router | Random tokens | Ceiling (true size) |
|---|---|---|---|---|
| 91.7% | 71.69 | 73.41 | 75.50 | 72.90 |
| 83.3% | 77.27 | 79.85 | 83.97 | 78.13 |
| 75.0% | 95.95 | 95.60 | 108.94 | 95.39 |
| 66.7% | 136.69 | 136.68 | 152.85 | 140.72 |
| 58.3% | 210.78 | 225.88 | 258.14 | 218.22 |
| 50.0% | 322.31 | 376.53 | 434.06 | 361.81 |

- Choosing the tokens with the size router beats a random choice at the same rates per layer by 4 to 112 points: at
  75%, 96 against 109. That is far more than the router's slightly larger share of the work explains.
- The ceiling isn't a ceiling. Knowing the true size did no better than predicting it: the router was ahead at five
  of six levels, and about even once its extra share is counted. How much a layer changes a token is only a rough
  guide to what skipping it costs.
- The push router tied the size router at 75% and 67% and was worse elsewhere. Its predictions were weak (rank
  correlation 0.15 to 0.34 per layer, against 0.69 to 0.99 for the size router), and the true push and the true size
  barely agree (−0.04 to 0.28).
- Expected: the size router better than random (it was), the ceiling better than the size router (it wasn't), and
  the push router no better than the size router (it wasn't).

## Visible or invisible, average or nothing (S3)

At 75% of the layer work:

| Variant | Perplexity |
|---|---|
| Size router, skipped tokens visible | 95.95 |
| Size router, skipped tokens invisible, as in Mixture-of-Depths | 107.64 |
| Random tokens, the layer's average added | 108.94 |
| The same random tokens, nothing added | 169.13 |

Expected: visible better than invisible, and the average better than nothing. Both held.

## Name swaps and capitals (S4)

Name swaps: the share of prompts where the right name scores above the wrong one. Capitals: the share where the top
token is the right capital.

| Model | Name swaps | Capitals |
|---|---|---|
| Full model | 100% | 24.3% |
| 83% of the layer work, whole layers | 98.5% | 18.3% |
| 83%, size router | 98.0% | 23.0% |
| 83%, random tokens | 94.0% | 18.7% |
| 67%, whole layers | 54.5% | 13.2% |
| 67%, size router | 65.0% | 15.7% |
| 67%, random tokens | 39.5% | 8.9% |

At 83%, the router keeps capital-city recall almost whole (23.0% against 24.3%), where removing whole layers loses a
quarter of it. At 67% everything breaks, the router least.

## What it saves (S5)

| Variant | Multiply-adds per token | 8 texts × 128 tokens | 1 text × 64 tokens |
|---|---|---|---|
| Full model | 124.7 M | 1,429 ms | 91 ms |
| Whole layers, 75% | 103.2 M (−17%) | 1,258 ms (−12%) | 83 ms (−9%) |
| Size router, 75% | 106.7 M (−14%) | 1,325 ms (−7%) | 100 ms (+9%) |
| Whole layers, 50% | 81.7 M (−35%) | 1,038 ms (−27%) | 78 ms (−15%) |
| Size router, 50% | 88.7 M (−29%) | 1,143 ms (−20%) | 86 ms (−5%) |

- The readout, 768 × 50,257 = 38.6 M multiply-adds per token, doesn't shrink; the 12 layers are 86.1 M. Skipped tokens
  that stay visible still compute their key and value. The router costs 9,216 per token.
- Times are medians of five interleaved rounds.
- The run's own cost table counted keys and values for removed whole layers too (106.7 M and 88.7 M). The figures here
  are corrected, and the script is fixed.
- Expected: a real speed-up smaller than the compute saved. True for the router, which loses time gathering tokens.
  On a batch, removing whole layers comes close (12% against 17%).

## Which tokens skip

With the size router at 75%, the average number of layers each kind of token ran: punctuation 8.9 (1,370 tokens),
word starts 9.1 (5,825), numbers 9.5 (175), pieces inside a word 9.9 (758). Fewest: " The" 7.95, " are" 8.0, then
" his", " ;", " been" and " the". Most: "oul" (in "Boulter") and " role" 11.0, rare and broken byte tokens about 10.8,
" starring" and " Bai" 10.5.

![One held-out passage, each token shaded by the number of layers it ran](../../results/2026-12-31-skip-layers/passage.png)

## What this means

- Skipping per token can be added to a frozen GPT-2, and a closed-form linear router picks the tokens well. But
  where quality is still usable, above about 90% of the layer work, it saves almost nothing over removing one layer.
  Below that, the model is too damaged to use without training.
- For model-terrarium, the useful signal was the simplest trace: how much each layer changes each token. The
  attribution trace answers a different question, what moved this prediction, and it can't be predicted well
  before the layer runs. Here, traces were better at explaining a computation than at deciding in advance which
  parts to skip.
- As with the experts in the mixture-of-experts report: compute chosen per token works when the model learns with
  it, and costs a lot when added afterwards.

## Limits

- One model, one dataset, 8,192 held-out tokens, and one run without seeds. Differences of a point or two are within
  noise.
- GPT-2 stayed frozen. A short fine-tune with skipping on would show how much quality comes back; it took the
  experts from 403 to 106 in the mixture-of-experts report.
- The greedy search moves in quarter steps, and the routers' held-out shares ran slightly above target. The
  equal-compute comparison interpolates linearly between measured points.
- Times are from an Intel Mac CPU with PyTorch indexing, not a GPU kernel.
- The push router used one sampled next token per position; a better estimate of the push might predict better.

## References

- Raposo et al., *Mixture-of-Depths: Dynamically allocating compute in transformer-based language models*, 2024,
  arXiv:2404.02258.

# Keep every weight, run only some: mixture of experts on a laptop

*28 Dec 2026. Scripts: `experiments/moe_gpt2.py`, `moe_gpt2_finetune.py`, `moe_tiny.py`, `moe_granite.py`; module
`src/model_terrarium/moe.py`; charts from `experiments/plot_moe.py`. All runs on the Intel Mac's CPU (6 threads, torch
2.2.2), from the research queue. Run outputs: `results/2026-12-28-moe-*/`.*

## The question

Can a language model keep all of its weights but use only part of them for each token, and does that make it
faster, more accurate, or both? A **mixture of experts (MoE)** does exactly this: each MLP is split into several
smaller MLPs (experts), and a small **router** picks a few of them for each token. Only the picked experts run.

Three experiments:

- **A. Turn GPT-2 small into a MoE without training it** (MoEfication, [Zhang et al. 2022](https://arxiv.org/abs/2110.01786)):
  split each MLP's 3,072 neurons into 32 experts, learn a router, run 3 to 16 experts per token. Then a short
  fine-tune.
- **B. Train a small MoE from scratch** and compare it with dense models of the same compute and of the same size.
- **C. Look inside a real MoE**, IBM's Granite 3.0 1B-A400M (32 experts per layer, 8 used per token), run fewer
  experts at inference, and put its experts in model-terrarium's link store.

## In short

- **Yes, it's possible, and it's how many large models already work, but it has to be trained in.**
  - A small MoE trained from scratch (8 experts, 2 used per token) learned better than a dense model with the same
    work per token, in all 3 seeds (held-out loss 3.00 against 3.08), though not as well as a dense model with all
    its weights in use (2.94).
  - A real MoE, Granite 1B-A400M, can run 6 of its 8 chosen experts per token with no retraining: capitals and name
    swaps unchanged, perplexity up 10%, 1.18× faster on the Mac. Below 6 it breaks.
- **Bolting it onto a model that wasn't built for it costs a lot.** GPT-2 small, split into 32 experts per layer
  with a learned router, doubles its perplexity even when half of each MLP runs, and even a perfect router does
  little better. Its MLP activations are spread too widely for this to work without training. A short fine-tune
  (200 steps) at 8 of 32 experts per token brings perplexity from 403 to 106, but the full model fine-tuned the same
  way reaches 48.6.
- **Choosing per input beats removing for good.** At the same share of the MLP, GPT-2 run as experts reached
  perplexity 139 where removing the same neurons for every token reached 358 (at 50%), and 287 against 937 (at 31%).
- **Faster only if the code is.** On this CPU, the expert version of GPT-2 was slower than the full model from a
  third of the MLP up. Granite's speed-ups did follow its arithmetic.
- **model-terrarium can see inside an MoE.** With experts as components in the link store, two late-layer experts in
  Granite (20.28 and 22.19) turned out to drive capital-city recall across many countries, and switching them off
  confirmed it every time they were tested (29 of 29).
- **No cloud was needed or used:** everything ran on the Mac, $0 spent. A plan for the next model (OLMoE-1B-7B) on a
  spot VM, under $2, is at the end.

## A. Experts made from GPT-2 small's own MLPs

![GPT-2 small with its MLPs run as 32 experts](2026-12-28-mixture-of-experts/gpt2-experts.png)

**How it was built.** For each of the 12 layers:

1. **Group** the 3,072 MLP neurons into 32 experts of 96, three ways:
   - **co-activation:** neurons whose activations rise and fall together over 4,096 wikitext-2 train tokens
     (balanced k-means, as in MoEfication);
   - **trace scores:** the same clustering on each neuron's per-token trace score, (activation − its mean) × the
     gradient of the next token's log-probability, so neurons that matter for the same tokens go together;
   - **random:** the blind baseline.
2. **Route.** A linear router (768 × 32 weights) is trained on 16,384 train tokens, with the model frozen. For each
   token it predicts how far each expert's output is from that expert's average output. The k experts with the
   biggest predicted distance run; every other expert adds its average output (**mean fill**, model-terrarium's
   mean-ablation idea applied per expert).
3. **Run for real.** Only the chosen experts' weight slices are multiplied (`model_terrarium.moe.Moefied`), so the
   timings are real, not simulated. With all 32 experts on, the output equals the original model's (tested).

Two reference points: an **oracle** that picks the true top k experts for each token (it needs the full MLP, so it
shows the best any router could do), and **static removal**: keep the same share of neurons for every token, chosen
by trace importance, the rest at their mean (`model_terrarium.edit.Pruned`, as in the
[trace-guided edits report](2026-12-28-trace-guided-edits.md)).

**Results** on held-out data (wikitext-2 test, 8,192 tokens; 200 name-swap prompts; 235 capital-city prompts). The
full model: perplexity 69.5, name swaps 100%, capitals 24.3%.

| MLP run per token | co-activation experts | trace-score experts | random experts | oracle routing | drop instead of mean | static removal |
|---|---|---|---|---|---|---|
| 9% (3 of 32) | 1,247 | 1,414 | 1,777 | 1,127 | 1,923 | 1,586 |
| 19% (6) | 596 | 842 | 1,178 | 460 | 1,405 | 1,364 |
| 31% (10) | 287 | 405 | 582 | 213 | 990 | 937 |
| 50% (16) | **139** | 164 | 215 | 115 | 462 | 358 |

*Perplexity, lower is better. At 50%: name swaps 77% (co-activation), 92.5% (oracle), 46.5% (static); capitals
15.7%, 12.3% and 5.5%.*

What this shows:

- **Without training, GPT-2 small can't run a small part of its MLPs per token.** Even half of each MLP doubles the
  perplexity (139 vs 69.5), and below a third the name-swap circuit breaks (about 30%, worse than guessing, because
  the model falls back to repeating the most recent name).
- **The limit is GPT-2's MLPs, not the router.** The oracle, which knows the right experts, is only a little better
  (115 at 50%). On held-out tokens the true top 10 of 32 co-activation experts carry only 49% of the total error of
  skipping experts, and the top 3 carry 22%: GPT-2's GELU MLP activations are spread across most neurons. Methods
  like this work best where activations are sparse: Deja Vu ([Liu et al. 2023](https://arxiv.org/abs/2310.17157))
  used OPT models, whose MLPs use ReLU, and *ReLU Strikes Back* ([Mirzadeh et al. 2023](https://arxiv.org/abs/2310.04564))
  argues for switching models to ReLU to get that sparsity.
- **Choosing per token beats removing for good, by a lot.** At the same share, per-token experts reach perplexity
  139 against 358 for static removal (50%), and 287 against 937 (31%). This is the main point for the original
  question: if part of the model is to be skipped, deciding per token keeps far more than deciding once.
- **Co-activation grouping beats trace-score grouping, which beats random**, at every share. Grouping by trace
  scores was a reasonable idea and it lost; the report keeps it.
- **Mean fill matters:** adding skipped experts' average output instead of nothing cuts perplexity from 462 to 139
  at 50%.
- **A few experts are always on.** On capital-city prompts, in most layers one expert was chosen for every token
  even at k = 3. These carry something every token needs, so a real design would keep them always on.

![Real CPU time](2026-12-28-mixture-of-experts/gpt2-speed.png)

**Speed.** On this CPU the expert version is only faster at the smallest share: 1.30× at 9% of the MLP (8 × 128
tokens), and slower than the full model from 31% up (0.79× at 50%). Gathering each expert's tokens and running 32
small multiplications per layer costs more than the arithmetic it saves. Static removal, which keeps one smaller
dense multiplication, is faster (1.38× to 1.76×). Even in theory the MLPs are under half of GPT-2 small's work per
token (0.113 of 0.249 GFLOPs at 128 tokens; the 50,257-word unembedding alone is 0.077), so halving the MLP can save
at most about 23%.

**Does a short fine-tune fix it?** `experiments/moe_gpt2_finetune.py` (run r32) fine-tunes three versions of GPT-2
small on the same wikitext-2 train text (200 steps of 1,024 tokens, learning rate 5 × 10⁻⁵): the full model, static
removal to 25% of each MLP, and 8 of 32 experts per token (25%), with the routers frozen. During training, neurons
that are not run are replaced by their mean with a hook, which gives the same output as the sparse forward pass (checked
before training); afterwards each is measured with the real sparse forward pass.

| Version (share of each MLP run) | Perplexity before → after | Name swaps before → after | Capitals before → after |
|---|---|---|---|
| full model (100%) | 69.5 → 48.6 | 100% → 100% | 24.3% → 4.3% |
| static removal (25%) | 1,204 → 175 | 39.5% → 42.0% | 0% → 0% |
| 8 of 32 experts per token (25%) | 403 → 106 | 27.5% → 54.5% | 0% → 3.8% |

Read it with care: the perplexity text is wikitext-2, the same kind of text the fine-tune trained on, so the full
model also improves (69.5 → 48.6) just by adapting to it. Measured against that, the fine-tune closes much of the gap
for the expert version (from 5.8× the full model's perplexity to 2.2×) and more than for static removal (17× to
3.6×), and it brings name swaps back to 54.5%. It does not get the expert version near the full model in 200 steps,
and it costs capital-city recall for every version, the full model included (24.3% → 4.3%): training on wikitext
pushes out the "The capital of X is" phrasing. A longer fine-tune on broader text is the open next step. Outputs:
`results/2026-12-28-moe-gpt2-finetune/`.

## B. A mixture of experts trained from scratch

![Training curves and final held-out loss](2026-12-28-mixture-of-experts/tiny-training.png)

**Setup.** Three small language models, the same in everything but the MLP: 4 layers, 128-number vectors, 4 heads,
a 128-token context, and a vocabulary of the 8,191 most frequent GPT-2 tokens in the text (0.14% of tokens fall
outside it). Each is trained for 1,500 steps of 2,048 tokens (3.1 million tokens of TinyStories,
[Eldan and Li 2023](https://arxiv.org/abs/2305.07759)), with 3 seeds:

| model | MLP per layer | weights | used per token | held-out loss (3 seeds) | ms per step |
|---|---|---|---|---|---|
| dense, same compute | 512 neurons | 1.86 M | 1.86 M | 3.079 ± 0.045 | 274 |
| **MoE** | 8 experts of 256, top-2 | 3.44 M | 1.86 M | **3.002 ± 0.021** | 336 |
| dense, same weights | 2,048 neurons | 3.44 M | 3.44 M | 2.941 ± 0.084 | 425 |

The MoE routes each token to 2 of its 8 experts (softmax over the two chosen router scores, as in Mixtral,
[Jiang et al. 2024](https://arxiv.org/abs/2401.04088)), with the Switch Transformer's load-balancing loss
([Fedus et al. 2021](https://arxiv.org/abs/2101.03961); the idea goes back to [Shazeer et al. 2017](https://arxiv.org/abs/1701.06538)).

- **Same compute, lower loss:** the MoE beat the dense model with the same work per token in all 3 seeds (by
  0.137, 0.087 and 0.007). This is what MoEs are for: more weights to learn with, at the same cost per token.
- **Not as good as a dense model with all those weights in use**, which was better in 2 of 3 seeds (the seed spread
  is wide at this short a run: 0.084).
- **Not free on this CPU:** the MoE's steps took 23% longer than the same-compute dense model's, because of the
  routing and the loop over experts.
- **Keep the weights, run fewer:** using 1 expert instead of 2 at inference, with no retraining, raised seed 0's
  held-out loss from 2.979 to 3.054: still a little better than the same-compute dense models' average (3.079),
  with half the expert work. Granite (section C) did not take this well; a model trained with top-2 has much less
  to lose.

**Inside it** (seed 0, 8,192 held-out tokens):

![Share of routing slots per expert, per layer](2026-12-28-mixture-of-experts/tiny-load.png)

- **The router is decisive**: its average entropy is 0.82 to 1.01 nats per layer, out of 2.08 for an even split.
  Expert loads range from 3.9% to 20.4% of routing slots (even would be 12.5%).
- **Experts specialise by kind of token.** The tokens most often sent to each expert, compared with how often they
  occur, include: in layer 3, expert 1 takes sentence ends (`?"`, `!"`, `."`, `.`) and expert 3 takes pronouns
  (`who`, `I`, `they`, `she`); in layer 0, expert 6 takes joining words and quotes (`because`, `as`, `when`, `?"`)
  and expert 1 takes verbs (`ate`, `give`, `eat`, `took`, `get`). Many tokens go to the same expert every time they
  appear, so in early layers routing is largely by which token it is.
- **First-order pushes don't predict switching off a whole expert.** Each expert's push on the next-token
  log-probability (gate × output · gradient) against the measured loss increase when it is switched off: Pearson
  −0.17 over the 32 experts. Switching off a single expert costs 0.01 to 0.17 nats per token (layer-0 experts the
  most), far beyond the range where a straight-line estimate holds. The switch-off measurement is the one to trust here.

## C. Inside a real mixture of experts: Granite 3.0 1B-A400M

[Granite 3.0 1B-A400M](https://huggingface.co/ibm-granite/granite-3.0-1b-a400m-base) (IBM, Apache 2.0) has 24
layers, each with 32 experts, and its router picks 8 per token: 1.33 billion weights, about 400 million used per
token. It ran on the Mac in float32 (the Mac has 17 GB of memory). Its MoE layer was replaced by an equivalent
forward pass that can run fewer experts, switch experts off and record what each one added; before any measurement,
its output was checked against the original (largest difference 2.9 × 10⁻⁵).

![Granite: fewer experts at inference](2026-12-28-mixture-of-experts/granite-fewer-experts.png)

| experts per token | perplexity | capitals | name swaps | expert GFLOPs per token | speed-up (8 × 128 tokens) |
|---|---|---|---|---|---|
| 8 (as trained) | 14.4 | 94.9% | 100% | 0.604 | 1.00× |
| 6 | 15.9 | 94.9% | 100% | 0.453 | 1.18× |
| 4 | 29.1 | 38.3% | 97.5% | 0.302 | 1.33× |
| 3 | 140 | 4.5% | 69.2% | 0.227 | 1.55× |
| 2 | 4,480 | 0.2% | 46.7% | 0.151 | 1.68× |
| 1 | 104,987 | 0.4% | 34.2% | 0.076 | 2.04× |
| adaptive, p = 0.5 (6.4 on average) | 20.3 | 57.7% | 100% | 0.481 | 1.22× |
| adaptive, p = 0.7 (7.8) | 14.7 | 95.1% | 100% | 0.588 | 1.05× |

*Wikitext-2 test perplexity on 4,096 tokens; 530 capital-city prompts (first token of the capital); 120 name-swap
prompts. Attention, routers and the unembedding add 0.253 GFLOPs per token whatever the routing.*

- **Two of the eight experts can go for free on these tests:** 6 experts per token kept capitals at 94.9% and name
  swaps at 100%, with perplexity up 10% (14.4 to 15.9), and ran 1.18× faster. That is a real "keep the weights, run
  less" result on a production model, with no training.
- **Below 6 it falls apart:** at 4 experts perplexity doubles and capitals drop to 38%; at 3 or fewer the model is
  broken.
- **Adaptive routing, added after training, didn't help.** Running the fewest experts whose router probability adds
  up to p ([Huang et al. 2024](https://arxiv.org/abs/2403.07652) train with this) needed 6.4 experts on average even
  at p = 0.5, because Granite's router spreads its probability widely (entropy 2.6 to 3.1 nats per layer, out of 3.47
  for an even split), and it did worse than a plain top-6 (perplexity 20.3, capitals 58%).
- **On this CPU, time follows the arithmetic** for 6 or more experts (1.18× measured, 1.21× from FLOPs), and falls
  behind it below that (2.04× measured against 2.6× at 1 expert).

![Granite: share of routing slots per expert](2026-12-28-mixture-of-experts/granite-load.png)

**Routing.** Most experts take 1 to 6% of the routing slots (even would be 3.1%), but a few take 12.5%, meaning
every token picks them: in layers 1, 2, 8 and 13 among others. That is the same pattern as the "always on" experts
in GPT-2 (section A). DeepSeekMoE builds it in on purpose, as **shared experts** that every token uses
([Dai et al. 2024](https://arxiv.org/abs/2401.06066)). The tokens most over-represented per expert in this sample
mostly reflect the few wikitext articles in 4,096 tokens, so they aren't enough to say what each expert is for, and
this report doesn't try.

**Experts in the link store.** On 24 prompts of the form "The capital of France is", each expert's push on log
p(capital) was recorded, and the top 3 per prompt were switched off for real, against switching off up to 5 other
experts of the same layer that were active in the same prompt. Granite put the right first token on top in 23 of 24
(it said Zurich for Switzerland).

![The link store viewer with experts as components](2026-12-28-mixture-of-experts/granite-viewer.png)

- **Two experts recur across countries:** expert 20.28 (layer 20, expert 28) was among the top 5 pushes in 17 of 24
  prompts, and switching it off lowered log p(capital) more than every control all 17 times, by 0.93 on average.
  Expert 22.19: 14 prompts, 12 of 12 confirmed, by 1.38. Other experts of the same layers, switched off, changed it
  by 0.004 on average.
- **The pushes picked the right experts:** 68 of the 72 experts tested were confirmed. So in this model, recalling a
  capital city leans on a few experts in layers 20 to 22, the same few for many countries.

The viewer page is in `results/2026-12-28-moe-granite/viewer.html`.

## Other ways to keep the weights and run only some

Mixture of experts is one of several ways to use only part of a model per input:

- **Early exit** (stop after fewer layers when the answer is already settled). In the
  [trace-guided edits report](2026-12-28-trace-guided-edits.md), GPT-2 small stopped after 10 of its 12 layers kept
  name swaps and capitals but sent perplexity to 1,730: without training for it, it fails like the GPT-2 MoE here.
  CALM ([Schuster et al. 2022](https://arxiv.org/abs/2207.07061)) trains a confidence check and reports speed-ups of
  up to 3×; LayerSkip ([Elhoushi et al. 2024](https://arxiv.org/abs/2404.16710)) trains with layer dropout and an
  early-exit loss, then lets the later layers check the early ones' guesses.
- **Mixture-of-depths** ([Raposo et al. 2024](https://arxiv.org/abs/2404.02258)): a router decides, per token,
  whether a whole block runs at all. Trained in from the start.
- **Contextual sparsity** (Deja Vu, [Liu et al. 2023](https://arxiv.org/abs/2310.17157)): predict, per input, which
  heads and MLP neurons matter, and skip the rest. Section A is this idea with neurons grouped into experts; it
  relies on sparse (ReLU) activations, which GPT-2 doesn't have.
- **Gated steering**, from our own trace-guided run: a steering direction found with traces fixed capital-city
  recall (0% to 93%) but hurt name swaps when always on (100% to 62%), so it should be switched on only for the
  inputs it is for. The same "only for some inputs" idea, applied to a fix instead of to compute.

The pattern across all of them, and across this report: **when the model is trained with the sparsity in place, it
works** (the tiny MoE, Granite down to 6 experts, CALM, LayerSkip); **bolted on afterwards, it costs quality**
(GPT-2 run as experts, Granite with adaptive routing or fewer than 6 experts, GPT-2's early exit).

## Did this need Google Cloud?

No. Nothing was created on Google Cloud and nothing was spent. `gcloud` isn't signed in from the cloud workspace
these experiments were built in, its network blocks the Google Cloud API hosts, and the Mac's shell has no `gcloud`.
Everything fit on the Mac anyway: Granite 1B-A400M needs about 5.3 GB in float32.

The natural next model is OLMoE-1B-7B ([Muennighoff et al. 2024](https://arxiv.org/abs/2409.02060)): 6.9 billion
weights, 1.3 billion used per token, 64 experts per layer with 8 per token, and fully open training data. It needs
about 28 GB in float32 (14 GB in bfloat16), more than the Mac has free. A plan within the $50 limit:

- **Machine:** an n2-highmem-8 spot VM (8 vCPUs, 64 GB). At Google's listed spot rates for N2 ($0.00988 per
  vCPU-hour and $0.001321 per GiB-hour; they vary by region), that is about $0.16 an hour.
- **Run:** `moe_granite.py` pointed at OLMoE, about 3 to 4 hours (an estimate), plus a 100 GB disk for a day: under
  $2 in total.
- **Safety:** spot only, `--max-run-duration` with `--instance-termination-action=DELETE`, a shutdown timer inside
  the VM, results copied back, then every VM, disk and bucket deleted and checked with `gcloud ... list`.

It needs `gcloud` signed in to a project with billing on, which only you can do.

## Limits

- **One model of each kind, one CPU.** GPT-2 small was never built to be sparse; Granite is one small MoE; the
  tiny MoE saw only 3.1 million tokens, and its gap to the dense model with all its weights in use is within the seed
  spread.
- **Speed depends on the code.** Experts here run in a Python loop with plain matrix multiplications. Grouped
  matrix-multiply kernels (as in MegaBlocks or vLLM) would change the speed results, mostly in the experts' favour.
- **Small test sets:** 200 or 120 name-swap prompts, 235 or 530 capital prompts, 4,096 to 8,192 tokens of
  perplexity text. Differences of a few points are noise.
- **The GPT-2 load numbers** (always-on experts) come from 64 capital-city prompts, not general text.
- **Granite's adaptive routing** uses the router's softmax over all 32 experts; the model was trained with a softmax
  over the 8 chosen ones, so a variant trained with adaptive routing could do better.
- **Expert pushes are first-order**; in Granite they picked experts that the switch-off tests confirmed, but in the
  tiny MoE they didn't predict the size of a whole expert's removal.

## References

- Zhang et al. 2022, *MoEfication: Transformer Feed-forward Layers are Mixtures of Experts*. [arXiv:2110.01786](https://arxiv.org/abs/2110.01786)
- Liu et al. 2023, *Deja Vu: Contextual Sparsity for Efficient LLMs at Inference Time*. [arXiv:2310.17157](https://arxiv.org/abs/2310.17157)
- Mirzadeh et al. 2023, *ReLU Strikes Back: Exploiting Activation Sparsity in Large Language Models*. [arXiv:2310.04564](https://arxiv.org/abs/2310.04564)
- Shazeer et al. 2017, *Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer*. [arXiv:1701.06538](https://arxiv.org/abs/1701.06538)
- Fedus, Zoph and Shazeer 2021, *Switch Transformers*. [arXiv:2101.03961](https://arxiv.org/abs/2101.03961)
- Jiang et al. 2024, *Mixtral of Experts*. [arXiv:2401.04088](https://arxiv.org/abs/2401.04088)
- Dai et al. 2024, *DeepSeekMoE*. [arXiv:2401.06066](https://arxiv.org/abs/2401.06066)
- Muennighoff et al. 2024, *OLMoE: Open Mixture-of-Experts Language Models*. [arXiv:2409.02060](https://arxiv.org/abs/2409.02060)
- Huang et al. 2024, *Harder Tasks Need More Experts: Dynamic Routing in MoE Models*. [arXiv:2403.07652](https://arxiv.org/abs/2403.07652)
- Eldan and Li 2023, *TinyStories*. [arXiv:2305.07759](https://arxiv.org/abs/2305.07759)
- IBM, [Granite 3.0 1B-A400M base model card](https://huggingface.co/ibm-granite/granite-3.0-1b-a400m-base)
- Schuster et al. 2022, *Confident Adaptive Language Modeling* (CALM). [arXiv:2207.07061](https://arxiv.org/abs/2207.07061)
- Elhoushi et al. 2024, *LayerSkip: Enabling Early Exit Inference and Self-Speculative Decoding*. [arXiv:2404.16710](https://arxiv.org/abs/2404.16710)
- Raposo et al. 2024, *Mixture-of-Depths*. [arXiv:2404.02258](https://arxiv.org/abs/2404.02258)

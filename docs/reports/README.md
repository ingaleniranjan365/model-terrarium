# Reports

One question each, written up in full: what was asked, what ran, the numbers, what it means, and its limits.
Shorter results live in the dated log, [RESULTS.md](../../RESULTS.md).

| Date | Report | In one line |
|---|---|---|
| 28 Dec 2026 | [Was head 0.9 really deciding the answer?](2026-12-28-ioi-head-0-9.md) | No. Zeroing made a near-constant layer-0 head look decisive; mean ablation and same-layer controls bring back the published name-swap circuit, and the link store now uses them. |
| 28 Dec 2026 | [Keep every weight, run only some: mixture of experts on a laptop](2026-12-28-mixture-of-experts.md) | Trained in, it works: a tiny MoE beat a same-compute dense model, and Granite 1B-A400M runs 6 of its 8 experts with tests unchanged. Bolted onto GPT-2 small, it doubles perplexity even at half the MLP, though choosing per token still beats removing for good. |
| 28 Dec 2026 | [Can traces make GPT-2 small cheaper, or more accurate?](2026-12-28-trace-guided-edits.md) | Cheaper: traces choose what to remove far better than chance, but the savings are small. More accurate: a 2-layer fine-tune or a traced steering direction fixed capital-city recall; which layers to tune didn't matter. |

Each report names the experiment script that produced it (in [experiments/](../../experiments/)), the machine and
versions it ran on, and the run outputs it draws from (in [results/](../../results/)).

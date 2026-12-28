# Cross-checking head 0.9 on IOI: gpt2-small

32 prompts (the link store's), mean logit difference 3.18, right name ahead in 31 of 32. Means for mean ablation over 40 ABC prompts per template. 255 s on x86_64.

## Rank of each head of interest among all 144 (1 = biggest drop or push toward the right name)

| Head | Role (Wang et al.) | grad_zero | grad_mean | dla | zero | mean | Plain-text damage rank (zero / mean) |
|---|---|---|---|---|---|---|---|
| 0.9 | — | 1 | 27 | 64 | 1 | 30 | 3 / 96 |
| 0.1 | duplicate token | 141 | 138 | 119 | 143 | 138 | 4 / 1 |
| 0.10 | duplicate token | 74 | 11 | 51 | 131 | 8 | 1 / 50 |
| 5.9 | induction | 2 | 6 | 23 | 2 | 4 | 22 / 18 |
| 9.9 | name mover | 9 | 3 | 1 | 108 | 19 | 98 / 68 |
| 9.6 | name mover | 136 | 142 | 2 | 140 | 142 | 103 / 111 |
| 10.0 | name mover | 16 | 8 | 4 | 17 | 9 | 113 / 132 |

## Top 10 heads by zero ablation

| Head | Role | Drop or push | Plain-text loss rise (zero / mean) |
|---|---|---|---|
| 0.9 | — | +3.020 | +0.194 / -0.003 |
| 5.9 | induction | +1.302 | +0.020 / +0.011 |
| 1.3 | — | +1.045 | +0.015 / +0.005 |
| 8.3 | — | +0.890 | -0.001 / -0.007 |
| 8.6 | S-inhibition | +0.692 | +0.011 / -0.005 |
| 4.11 | previous token | +0.688 | +0.008 / +0.007 |
| 8.10 | S-inhibition | +0.656 | +0.013 / +0.046 |
| 1.8 | — | +0.646 | -0.004 / -0.002 |
| 11.0 | — | +0.525 | +0.117 / +0.015 |
| 1.1 | — | +0.496 | -0.002 / -0.006 |

## Top 10 heads by mean ablation (the paper's method)

| Head | Role | Drop or push | Plain-text loss rise (zero / mean) |
|---|---|---|---|
| 8.10 | S-inhibition | +0.892 | +0.013 / +0.046 |
| 5.5 | induction | +0.712 | +0.015 / -0.004 |
| 3.0 | duplicate token | +0.539 | +0.027 / -0.004 |
| 5.9 | induction | +0.521 | +0.020 / +0.011 |
| 8.6 | S-inhibition | +0.483 | +0.011 / -0.005 |
| 7.9 | S-inhibition | +0.472 | +0.009 / +0.003 |
| 7.3 | S-inhibition | +0.406 | -0.018 / -0.006 |
| 0.10 | duplicate token | +0.397 | +0.670 / +0.003 |
| 10.0 | name mover | +0.328 | -0.001 / -0.016 |
| 8.3 | — | +0.239 | -0.001 / -0.007 |

## Top 10 heads by direct logit attribution

| Head | Role | Drop or push | Plain-text loss rise (zero / mean) |
|---|---|---|---|
| 9.9 | name mover | +2.944 | +0.001 / +0.001 |
| 9.6 | name mover | +1.210 | +0.001 / -0.006 |
| 10.10 | backup name mover | +0.586 | +0.001 / +0.000 |
| 10.0 | name mover | +0.563 | -0.001 / -0.016 |
| 8.10 | S-inhibition | +0.434 | +0.013 / +0.046 |
| 10.6 | backup name mover | +0.403 | -0.023 / -0.016 |
| 11.1 | — | +0.223 | +0.004 / -0.002 |
| 10.1 | backup name mover | +0.180 | +0.001 / -0.004 |
| 7.9 | S-inhibition | +0.146 | +0.009 / +0.003 |
| 7.3 | S-inhibition | +0.129 | -0.018 / -0.006 |

## Head 0.9 up close

Attention, averaged over every query position: {'self': 0.0712, 'previous': 0.1327, 'BOS': 0.456, 'earlier copy of the same token': 0.0049}

Attention at the repeated name (S2) and the last token (END): {'from S2 to BOS': 0.396, 'from S2 to IO': 0.0736, 'from S2 to S1': 0.0158, 'from S2 to S2': 0.0152, 'from END to BOS': 0.212, 'from END to IO': 0.0377, 'from END to S1': 0.0344, 'from END to S2': 0.0367, 'from END to END': 0.0865}

- zero ablation: right name's logit falls +4.34, wrong name's falls +1.32; name movers' attention from END (to IO / to S): 9.9 0.23/0.23, 9.6 0.22/0.28, 10.0 0.22/0.23
- mean ablation: right name's logit falls +0.01, wrong name's falls -0.03; name movers' attention from END (to IO / to S): 9.9 0.70/0.10, 9.6 0.60/0.17, 10.0 0.32/0.19
- clean run, name movers' attention from END (to IO / to S): 9.9 0.71/0.10, 9.6 0.60/0.17, 10.0 0.32/0.19

## The other layer-0 heads (same-layer controls)

| Head | zero | mean | Plain-text rise (zero / mean) |
|---|---|---|---|
| 0.0 | +0.058 | -0.015 | -0.002 / -0.001 |
| 0.1 | -1.477 | -0.127 | +0.155 / +0.242 |
| 0.2 | +0.066 | -0.002 | -0.001 / -0.015 |
| 0.3 | -0.334 | -0.096 | -0.012 / +0.077 |
| 0.4 | -0.095 | -0.025 | +0.012 / -0.013 |
| 0.5 | -0.158 | -0.048 | +0.035 / +0.011 |
| 0.6 | +0.014 | -0.057 | +0.125 / +0.007 |
| 0.7 | -0.468 | -0.001 | +0.033 / +0.002 |
| 0.8 | -0.502 | -0.001 | +0.440 / +0.021 |
| 0.9 | +3.020 | +0.041 | +0.194 / -0.003 |
| 0.10 | -0.276 | +0.397 | +0.670 / +0.003 |
| 0.11 | -0.980 | +0.003 | -0.008 / -0.003 |

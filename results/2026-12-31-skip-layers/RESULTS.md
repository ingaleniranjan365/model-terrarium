# Skipping layers per token: gpt2-small, 2026-12-31

wikitext-2-raw-v1 (Hugging Face); 20320 train tokens for averages and routers, 16 train chunks for the budget search, 64 held-out test chunks of 128 tokens. x86_64, torch 2.2.2, 6 threads, 2577.7 s. Pictures: skip.png, passage.png.

Full model, held out: perplexity 69.46.

## Perplexity at each share of the layer work (held out)

| Layer work (target) | Whole layers for every token | Size router | Random tokens | Push router, same budget | Random, same budget | Ceiling, same budget |
|---|---|---|---|---|---|---|
| 91.7% | 72.26 | 71.69 (92.9%) | 72.26 | 73.41 (92.2%) | 75.5 | 72.9 |
| 83.3% | 84.21 | 77.27 (84.7%) | 83.57 | 79.85 (84.0%) | 83.97 | 78.13 |
| 75.0% | 106.05 | 95.95 (76.2%) | 104.24 | 95.6 (75.9%) | 108.94 | 95.39 |
| 66.7% | 146.75 | 136.69 (67.2%) | 150.13 | 136.68 (67.4%) | 152.85 | 140.72 |
| 58.3% | 221.22 | 210.78 (59.5%) | 232.85 | 225.88 (59.6%) | 258.14 | 218.22 |
| 50.0% | 375.86 | 322.31 (51.0%) | 364.64 | 376.53 (50.7%) | 434.06 | 361.81 |

Routers' thresholds are set on train text, so their share on held-out text can differ a little: it is shown in brackets.

## Budgets found on train text

- Whole layers, in the order removed: [1, 9, 6, 3, 10, 5]
- 91.7%: size router [1.0, 0.75, 1.0, 0.75, 1.0, 1.0, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0]; random [1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
- 83.3%: size router [1.0, 0.0, 1.0, 0.75, 1.0, 1.0, 0.5, 1.0, 0.75, 1.0, 1.0, 1.0]; random [1.0, 0.0, 1.0, 1.0, 1.0, 0.75, 1.0, 1.0, 1.0, 0.25, 1.0, 1.0]
- 75.0%: size router [1.0, 0.0, 1.0, 0.5, 1.0, 1.0, 0.25, 1.0, 0.75, 1.0, 1.0, 0.5]; random [1.0, 0.0, 1.0, 1.0, 0.75, 0.25, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0]
- 66.7%: size router [1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.75, 1.0, 1.0, 0.25]; random [1.0, 0.0, 1.0, 0.75, 0.75, 0.25, 1.0, 1.0, 0.25, 0.0, 1.0, 1.0]
- 58.3%: size router [1.0, 0.0, 1.0, 0.0, 1.0, 0.25, 0.0, 1.0, 0.75, 1.0, 0.75, 0.25]; random [1.0, 0.0, 1.0, 0.25, 0.75, 0.25, 0.75, 1.0, 0.0, 0.0, 1.0, 1.0]
- 50.0%: size router [1.0, 0.0, 1.0, 0.0, 1.0, 0.25, 0.0, 1.0, 0.75, 0.75, 0.0, 0.25]; random [1.0, 0.0, 1.0, 0.25, 0.5, 0.25, 0.25, 0.75, 0.0, 0.0, 1.0, 1.0]

## At 75.0%: visible or invisible, mean fill or nothing

- Size router, skipped tokens visible: 95.95; invisible: 107.64 (share 76.0%)
- Random tokens, mean fill: 108.94; nothing added: 169.13

## Name swaps and capitals (accuracy)

- Full model: {'ioi': 1.0, 'capitals': 0.2426}
- 83.3%: {'static': {'ioi': 0.985, 'capitals': 0.183}, 'size': {'ioi': 0.98, 'capitals': 0.2298}, 'random': {'ioi': 0.94, 'capitals': 0.1872}}
- 66.7%: {'static': {'ioi': 0.545, 'capitals': 0.1319}, 'size': {'ioi': 0.65, 'capitals': 0.1574}, 'random': {'ioi': 0.395, 'capitals': 0.0894}}

## Cost

| Variant | Multiply-adds per token | ms, 8x128 | ms, 1x64 |
|---|---|---|---|
| full | 124.7 M | 1428.9 | 91.4 |
| static 0.750 | 106.7 M | 1257.5 | 83.3 |
| size 0.750 | 106.7 M | 1324.6 | 99.7 |
| static 0.500 | 88.7 M | 1037.9 | 78.0 |
| size 0.500 | 88.7 M | 1143.0 | 86.4 |

## Tokens (size router at 75.0%)

- Fewest layers: ' The' 7.95, ' are' 8.0, ' his' 8.04, ' ;' 8.06, ' been' 8.06, ' the' 8.09, ' this' 8.11, ' poetry' 8.11, ' had' 8.14, ' a' 8.14, ' He' 8.16, ' In' 8.17
- Most layers: 'oul' 11.0, ' role' 11.0, ' ' 10.87, ' �' 10.82, '@' 10.76, ' You' 10.69, ' starred' 10.5, ' Bai' 10.5, ' Fu' 10.49, '�' 10.48, ' series' 10.31, 's' 10.29
- By kind (average layers, tokens): punctuation 8.91 (1370), word start 9.09 (5825), word piece 9.89 (758), number 9.49 (175)

## Router quality (rank correlation with the true value, per layer, on the budget-search text)

- size: [0.985, 0.93, 0.903, 0.843, 0.815, 0.801, 0.794, 0.788, 0.831, 0.83, 0.785, 0.689]
- push: [0.254, 0.336, 0.342, 0.291, 0.263, 0.235, 0.24, 0.163, 0.153, 0.209, 0.219, 0.309]
- true size vs true push: [0.171, 0.277, 0.22, 0.182, 0.103, 0.117, 0.064, -0.018, 0.041, 0.01, 0.036, -0.042]

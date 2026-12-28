# Mixture of experts from GPT-2 small's own MLPs: gpt2-small

32 experts of 96 neurons per layer; a linear router per layer; held-out wikitext-2 perplexity (64 x 128 tokens), IOI (200 held-out prompts) and capitals (235 prompts). x86_64, torch 2.2.2, 6 threads, 1120 s.

Dense: perplexity 69.457, IOI 100.0%, capitals 24.3%.

| k (share of MLP) | variant | perplexity | IOI | capitals |
|---|---|---|---|---|
| 3 (9%) | experts: coactivation, router, mean | 1247.219 | 30.5% | 0.0% |
| 3 (9%) | experts: trace, router, mean | 1413.753 | 25.5% | 0.0% |
| 3 (9%) | experts: random, router, mean | 1777.426 | 34.0% | 0.0% |
| 3 (9%) | experts: coactivation, router, drop | 1922.785 | 37.0% | 0.0% |
| 3 (9%) | experts: coactivation, oracle, mean | 1126.671 | 34.0% | 0.0% |
| 3 (9%) | static: remove the same share by trace importance | 1585.725 | 36.5% | 0.0% |
| 6 (19%) | experts: coactivation, router, mean | 596.018 | 25.0% | 0.0% |
| 6 (19%) | experts: trace, router, mean | 841.628 | 22.5% | 0.0% |
| 6 (19%) | experts: random, router, mean | 1177.675 | 34.5% | 0.0% |
| 6 (19%) | experts: coactivation, router, drop | 1405.261 | 38.0% | 0.0% |
| 6 (19%) | experts: coactivation, oracle, mean | 459.908 | 29.5% | 0.0% |
| 6 (19%) | static: remove the same share by trace importance | 1363.9 | 41.5% | 0.0% |
| 10 (31%) | experts: coactivation, router, mean | 287.12 | 29.5% | 3.0% |
| 10 (31%) | experts: trace, router, mean | 404.597 | 27.0% | 0.0% |
| 10 (31%) | experts: random, router, mean | 582.136 | 39.0% | 0.0% |
| 10 (31%) | experts: coactivation, router, drop | 989.879 | 37.0% | 0.4% |
| 10 (31%) | experts: coactivation, oracle, mean | 212.635 | 43.0% | 7.7% |
| 10 (31%) | static: remove the same share by trace importance | 936.769 | 38.0% | 0.0% |
| 16 (50%) | experts: coactivation, router, mean | 139.252 | 77.0% | 15.7% |
| 16 (50%) | experts: trace, router, mean | 163.974 | 51.5% | 5.1% |
| 16 (50%) | experts: random, router, mean | 214.709 | 63.0% | 3.4% |
| 16 (50%) | experts: coactivation, router, drop | 462.289 | 44.5% | 11.9% |
| 16 (50%) | experts: coactivation, oracle, mean | 115.342 | 92.5% | 12.3% |
| 16 (50%) | static: remove the same share by trace importance | 357.644 | 46.5% | 5.5% |

Router recall (share of the true top-k experts found), held-out tokens:

```
{
 "coactivation": {
  "3": 0.6861,
  "6": 0.704,
  "10": 0.7344,
  "16": 0.792
 },
 "coactivation_true_topk_error_share": {
  "3": 0.2181,
  "6": 0.3491,
  "10": 0.4913,
  "16": 0.6684
 },
 "trace": {
  "3": 0.5649,
  "6": 0.5976,
  "10": 0.6497,
  "16": 0.733
 },
 "trace_true_topk_error_share": {
  "3": 0.1883,
  "6": 0.3135,
  "10": 0.4542,
  "16": 0.6356
 },
 "random": {
  "3": 0.5076,
  "6": 0.5411,
  "10": 0.5973,
  "16": 0.6916
 },
 "random_true_topk_error_share": {
  "3": 0.1709,
  "6": 0.2933,
  "10": 0.4336,
  "16": 0.6172
 }
}
```

| model | MLP share | weights | GFLOPs/token | 1x64 ms | speed-up | 8x128 ms | speed-up |
|---|---|---|---|---|---|---|---|
| dense | 100% | 163,049,041 | 0.2494 | 117.44 | 1.0x | 1433.37 | 1.0x |
| experts k=3 | 9% | 163,344,337 | 0.1474 | 131.8 | 0.891x | 1104.98 | 1.297x |
| static 9% | 9% | 111,700,945 | 0.1464 | 72.24 | 1.626x | 816.72 | 1.755x |
| experts k=6 | 19% | 163,344,337 | 0.158 | 144.34 | 0.814x | 1322.97 | 1.083x |
| static 19% | 19% | 117,012,817 | 0.1577 | 85.8 | 1.369x | 846.1 | 1.694x |
| experts k=10 | 31% | 163,344,337 | 0.1722 | 152.64 | 0.769x | 1559.23 | 0.919x |
| static 31% | 31% | 124,095,313 | 0.1713 | 86.32 | 1.361x | 933.87 | 1.535x |
| experts k=16 | 50% | 163,344,337 | 0.1934 | 166.28 | 0.706x | 1806.27 | 0.794x |
| static 50% | 50% | 134,719,057 | 0.1928 | 94.47 | 1.243x | 1036.8 | 1.382x |

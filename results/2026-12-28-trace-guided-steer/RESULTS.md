# Steering toward capitals: gpt2-small

Rows: {'train': 84, 'held_templates': 56, 'held_countries': 57, 'held_both': 38}. Ran in 189 s.

| Direction | Layer | Scale | Train | Held-out countries | Held-out wording | Both | IOI | Perplexity (every position) |
|---|---|---|---|---|---|---|---|---|
| none | — | — | 0.0% | 0.0% | 57.1% | 65.8% | 100.0% | 76.416 |
| trace | 2 | 2.0 | 88.1% | 93.0% | 83.9% | 92.1% | 62.5% | 2462.38 |
| unembed | 6 | 1.0 | 76.2% | 87.7% | 82.1% | 81.6% | 86.5% | 16155.8 |
| random0 | 2 | 0.25 | 0.0% | 0.0% | 55.4% | 57.9% | 100.0% | 85.98 |
| random1 | 2 | 0.25 | 0.0% | 0.0% | 51.8% | 63.2% | 100.0% | 85.121 |
| random2 | 6 | 1.0 | 21.4% | 38.6% | 53.6% | 73.7% | 82.5% | 1383.177 |

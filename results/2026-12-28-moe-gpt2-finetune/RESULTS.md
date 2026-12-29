# Fine-tuning GPT-2 small to run 25% of its MLP per token (gpt2-small)

200 steps x 1024 tokens of wikitext-2 train, lr 5e-05, AdamW; x86_64, torch 2.2.2, 4064 s.

| model | perplexity before | after | IOI before | after | capitals before | after |
|---|---|---|---|---|---|---|
| dense | 69.457 | 48.606 | 100.0% | 100.0% | 24.3% | 4.3% |
| static | 1203.873 | 175.333 | 39.5% | 42.0% | 0.0% | 0.0% |
| experts | 402.955 | 106.09 | 27.5% | 54.5% | 0.0% | 3.8% |

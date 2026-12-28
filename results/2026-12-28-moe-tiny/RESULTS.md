# A mixture-of-experts model trained from scratch, against dense models (TinyStories)

1500 steps x 2048 tokens per run, 3 seeds; x86_64, torch 2.2.2, 6 threads, 4699 s.

| model | weights | active per token | held-out loss (mean ± sd) | ms per step |
|---|---|---|---|---|
| dense-512 | 1,858,304 | 1,858,304 | 3.0786 ± 0.0453 | 273.7 |
| moe-8x256 | 3,441,408 | 1,862,400 | 3.0016 ± 0.0212 | 336.5 |
| dense-2048 | 3,437,312 | 3,437,312 | 2.9412 ± 0.0838 | 425.0 |

Top-1 instead of top-2 at inference (seed 0): held-out loss 2.9793 -> 3.0542 (dense-512: 3.0786).

Expert push vs measured loss increase when switched off: Pearson -0.1679.

| layer | router entropy (max) | biggest load | smallest load |
|---|---|---|---|
| 0 | 0.8163 (2.0794) | 19.7% | 3.9% |
| 1 | 0.9022 (2.0794) | 20.4% | 8.7% |
| 2 | 0.9026 (2.0794) | 14.7% | 8.4% |
| 3 | 1.0077 (2.0794) | 18.6% | 7.6% |

Most over-represented tokens per expert, layer 1:

- expert 0 (8.7% of slots): ' R' 100%, ' T' 100%, ' icy' 100%, ' treasure' 100%, ' candy' 100%, ' Fl' 100%
- expert 1 (10.2% of slots): 'uffy' 100%, ' Sue' 100%, ' Lucy' 100%, ' every' 100%, ' let' 100%, 'Tim' 100%
- expert 2 (9.8% of slots): ' Fl' 100%, ' best' 100%, ' an' 100%, ' new' 100%, 'I' 100%, ' their' 100%
- expert 3 (9.1% of slots): ' because' 100%, '?"' 100%, '!"' 100%, '."' 100%, ' time' 100%, '!' 100%
- expert 4 (20.4% of slots): 'oot' 100%, ' nail' 100%, 'igator' 100%, ' Buzz' 100%, ' T' 100%, ' icy' 100%
- expert 5 (15.0% of slots): ' because' 100%, ' about' 100%, ' as' 100%, ' when' 100%, ' from' 100%, 'One' 100%
- expert 6 (13.4% of slots): ' couldn' 100%, ' more' 100%, ' took' 100%, ' get' 100%, ' got' 100%, ' something' 100%
- expert 7 (13.3% of slots): ' nail' 100%, 'igator' 100%, ' Buzz' 100%, ' climb' 100%, ' hill' 100%, ' rock' 100%

# Switchboard: what GPT-2 small says with its strongest features switched off

29 December 2026, on a laptop CPU (Python 3.11.11, torch 2.2.2). Made with `experiments/switchboard.py`, output in
[results/2026-12-29-switchboard/](../../results/2026-12-29-switchboard/); the demo page in `space/` shows 11 of these.

**Question.** For one sentence, model-terrarium lists the features that pushed the answer hardest. Is that list right? Switch
those features off and the answer should fall. Switch off as many random features at the same layers, and it should not.

**Method.** For each sentence: the 6 features with the biggest push, switched off in all 64 combinations. Next to each
combination, the average of 5 random draws of other active features at the same layers.

**Result.** With all 6 off, the answer fell in all 14 sentences. The random features never took off more than a tenth of it:
their biggest drop was " sky", from 4.0% to 3.7%.

| Prompt | Answer | Before | All switched off | Random instead | Top answer then |
|---|---|---|---|---|---|
| The Eiffel Tower is in the city of | ' London' | 0.0805 | 0.0062 | 0.1735 | ' Paris' (0.0271) |
| When Mary and John went to the store, John gave a drink to | ' Mary' | 0.677 | 0.0017 | 0.6842 | ',' (0.2544) |
| The capital of Japan is | ' home' | 0.082 | 0.0042 | 0.0872 | ' now' (0.054) |
| The capital of France is | ' now' | 0.0475 | 0.0181 | 0.0512 | ' the' (0.0611) |
| 1, 2, 3, 4, | ' 5' | 0.9527 | 0.0368 | 0.9561 | ' 1' (0.1191) |
| Monday, Tuesday, Wednesday, | ' Thursday' | 0.8218 | 0.0488 | 0.8192 | ' and' (0.5113) |
| The opposite of hot is | ' cold' | 0.0996 | 0.004 | 0.1265 | ' the' (0.0935) |
| The quick brown fox jumps over the lazy | ',' | 0.0422 | 0.0236 | 0.0522 | ' and' (0.0345) |
| The sun rises in the | ' sky' | 0.0395 | 0.0017 | 0.0366 | ' city' (0.0178) |
| I went to the bank to deposit some | ' money' | 0.4224 | 0.1319 | 0.4102 | ' money' (0.1319) |
| To be or not to be, that is the | ' question' | 0.332 | 0.0618 | 0.3364 | ' question' (0.0618) |
| She put the key in the lock and opened the | ' door' | 0.6095 | 0.0546 | 0.6201 | ' lock' (0.147) |
| def add(a, b): return a + | ' b' | 0.9521 | 0.1592 | 0.9481 | ' b' (0.1592) |
| Once upon a | ' time' | 0.992 | 0.0009 | 0.9917 | ' of' (0.1646) |

**What to read into it.**
- The clear cases are the ones where GPT-2 small was sure: " time" goes from 99% to under 0.1%, " Mary" from 68% to 0.2%,
  " 5" from 95% to 3.7%.
- Where it wasn't sure (top word under 10%), small shifts look big. For the Eiffel Tower the random features *raised*
  " London" from 8% to 17%, so treat those rows as weak evidence.
- Three answers kept first place with all 6 off (" money", " question", " b"). More than 6 features were
  probably pushing them; this run doesn't test that.
- One model, one set of autoencoders, 14 hand-picked sentences.

# The link store on IOI: gpt2-small

32 prompts from 4 templates, recorded in 227 s on x86_64 (7.1 s per prompt, including 10 control ablations for each of the top 5 heads and neurons). The model's top token is the right name in 30 of 32. Layers and heads count from 0, as in TransformerLens.

## Heads that decided the answer most often

Counted when a head was among the 5 biggest estimated effects of mean-ablating it on logit(right) - logit(wrong), of either sign: a negative push works against the right name. Confirmed = ablating it dropped the logit difference more than every random control from the same layer and by more than 3x their mean, so only heads that help can be confirmed.

| Head | Runs in the top 5 | Mean push | Tested | Confirmed | Mean drop when ablated | Published role |
|---|---|---|---|---|---|---|
| head 10.7 | 26 of 32 | -1.078 | 26 | 0 | -1.61 | negative name mover |
| head 8.10 | 24 of 32 | +0.940 | 24 | 24 | 1.06 | S-inhibition |
| head 11.10 | 22 of 32 | -0.846 | 22 | 0 | -1.10 | negative name mover |
| head 10.0 | 16 of 32 | +0.353 | 16 | 15 | 0.73 | name mover |
| head 9.9 | 14 of 32 | +0.541 | 14 | 13 | 0.49 | name mover |
| head 5.5 | 8 of 32 | +0.543 | 8 | 8 | 0.86 | induction |
| head 8.6 | 6 of 32 | +0.485 | 6 | 6 | 0.69 | S-inhibition |
| head 9.7 | 6 of 32 | +0.213 | 6 | 6 | 0.59 | backup name mover |
| head 10.6 | 6 of 32 | +0.223 | 6 | 5 | 0.69 | backup name mover |
| head 7.9 | 5 of 32 | +0.461 | 5 | 5 | 0.73 | S-inhibition |
| head 5.9 | 5 of 32 | +0.421 | 5 | 5 | 0.80 | induction |
| head 9.6 | 5 of 32 | -0.274 | 5 | 0 | -0.65 | name mover |
| head 7.3 | 4 of 32 | +0.373 | 4 | 4 | 0.85 | S-inhibition |
| head 11.2 | 3 of 32 | -0.239 | 3 | 0 | -0.49 | backup name mover |
| head 11.1 | 2 of 32 | +0.167 | 2 | 2 | 1.06 | — |

## Neurons that pushed most often

| Neuron | Runs in the top 5 | Mean push | Tested | Confirmed |
|---|---|---|---|---|
| neuron 3.1718 | 29 | +0.334 | 29 | 29 |
| neuron 6.330 | 27 | +0.287 | 27 | 27 |
| neuron 3.176 | 21 | -0.258 | 21 | 0 |
| neuron 6.1636 | 12 | +0.225 | 12 | 12 |
| neuron 0.1457 | 11 | +0.114 | 11 | 10 |
| neuron 5.1319 | 11 | +0.101 | 11 | 9 |
| neuron 11.2926 | 10 | +0.052 | 10 | 7 |
| neuron 6.503 | 10 | -0.198 | 10 | 0 |

## Every run where head 10.7 was in the top 5 or tested

| Run | Prompt | Push rank | Drop when ablated | Verdict |
|---|---|---|---|---|
| 4 | When Alice and Paul went to the store, Paul gave a drink to | 1 | -2.39 | not shown |
| 6 | When David and Anna went to the store, Anna gave a drink to | 1 | -2.24 | not shown |
| 10 | When James and Anna went to the park, Anna gave a ball to | 1 | -1.63 | not shown |
| 13 | When James and David went to the park, David gave a ball to | 1 | -1.00 | not shown |
| 15 | When Lisa and Kate went to the park, Kate gave a ball to | 1 | -2.82 | not shown |
| 21 | After Mary and John went to the office, John gave a book to | 1 | -1.23 | not shown |
| 24 | After Alice and Peter went to the office, Peter gave a book to | 1 | -2.35 | not shown |
| 25 | While Lisa and James were working at the house, James gave a key to | 1 | -1.56 | not shown |
| 26 | While Lisa and David were working at the house, David gave a key to | 1 | -0.98 | not shown |
| 27 | While Tom and James were working at the house, James gave a key to | 1 | -1.19 | not shown |
| 28 | While Kate and James were working at the house, James gave a key to | 1 | -1.07 | not shown |
| 32 | While Alice and John were working at the house, John gave a key to | 1 | -1.52 | not shown |
| 5 | When Anna and Kate went to the store, Kate gave a drink to | 2 | -1.24 | not shown |
| 14 | When Tom and Jack went to the park, Jack gave a ball to | 2 | -1.99 | not shown |
| 16 | When James and Sarah went to the park, Sarah gave a ball to | 2 | -1.64 | not shown |
| 19 | After Alice and Kate went to the office, Kate gave a book to | 2 | -2.33 | not shown |
| 30 | While Jack and John were working at the house, John gave a key to | 2 | -0.60 | not shown |
| 31 | While Tom and Sarah were working at the house, Sarah gave a key to | 2 | -0.60 | not shown |
| 9 | When Dan and Emma went to the park, Emma gave a ball to | 3 | -2.05 | not shown |
| 11 | When Mark and Jack went to the park, Jack gave a ball to | 3 | -1.57 | not shown |
| 8 | When Dan and Alice went to the store, Alice gave a drink to | 4 | -1.83 | not shown |
| 12 | When Dan and Alice went to the park, Alice gave a ball to | 4 | -2.34 | not shown |
| 17 | After Peter and Sarah went to the office, Sarah gave a book to | 4 | -2.46 | not shown |
| 20 | After Mark and Mary went to the office, Mary gave a book to | 4 | -2.25 | not shown |
| 29 | While Dan and Emma were working at the house, Emma gave a key to | 4 | -0.42 | not shown |
| 23 | After Mary and Anna went to the office, Anna gave a book to | 5 | -0.68 | not shown |

## One run as linked objects

Prompt: `When Emma and Alice went to the store, Alice gave a drink to`, answer ' Emma' (35.6%), logit difference 2.40.

| Head | Push | Reads (share) | Drop when ablated | Controls (mean) | Verdict |
|---|---|---|---|---|---|
| head 8.10 | +0.714 | Alice 44%, <|endoftext|> 21%, Alice 10% | 0.75 | 0.03 | causal |
| head 5.5 | +0.699 | <|endoftext|> 90%, drink 2%, to 2% | 0.80 | 0.05 | causal |
| head 0.10 | +0.699 | <|endoftext|> 15%, to 11%, to 10% | 1.37 | -0.06 | causal |
| head 11.2 | -0.696 | <|endoftext|> 62%, Alice 14%, Alice 5% | -0.70 | 0.03 | not shown |
| head 11.10 | -0.689 | Emma 56%, Alice 18%, Alice 9% | -0.68 | 0.03 | not shown |

## Caveats

- Push is a first-order estimate of mean-ablating a component. Heads that only matter together, or that backup heads replace, are missed one at a time; path patching would separate direct from indirect effects.
- A head's attention share says where it reads from, not what it copies.
- 32 prompts; the published work used hundreds.

Query the file yourself: `modeltrace links top --db links.sqlite`, `modeltrace links component "head 9.9" --db links.sqlite`, `modeltrace links run 1 --db links.sqlite`.

# The link store on IOI: gpt2-small

32 prompts from 4 templates, recorded in 237 s on x86_64 (7.4 s per prompt, including 10 control ablations for each of the top 5 heads and neurons). The model's top token is the right name in 30 of 32. Layers and heads count from 0, as in TransformerLens.

## Heads that decided the answer most often

Counted when a head was among the 5 biggest estimated effects on logit(right) - logit(wrong), of either sign: a negative push works against the right name. Confirmed = zeroing it dropped the logit difference more than every random control and by more than 3x their mean, so only heads that help can be confirmed.

| Head | Runs in the top 5 | Mean push | Tested | Confirmed | Mean drop when zeroed | Published role |
|---|---|---|---|---|---|---|
| head 0.9 | 31 of 32 | +1.730 | 31 | 30 | 3.04 | — |
| head 5.9 | 25 of 32 | +1.376 | 25 | 24 | 1.38 | induction |
| head 10.7 | 16 of 32 | -1.142 | 16 | 0 | -1.80 | negative name mover |
| head 8.10 | 12 of 32 | +0.849 | 12 | 11 | 1.08 | S-inhibition |
| head 0.8 | 11 of 32 | -0.257 | 11 | 2 | -1.32 | — |
| head 8.3 | 10 of 32 | +0.857 | 10 | 10 | 1.28 | — |
| head 11.10 | 9 of 32 | -0.815 | 9 | 0 | -1.44 | negative name mover |
| head 10.0 | 8 of 32 | +0.350 | 8 | 7 | 0.75 | name mover |
| head 0.1 | 5 of 32 | -0.723 | 5 | 0 | -2.17 | duplicate token |
| head 10.6 | 4 of 32 | +0.284 | 4 | 4 | 1.08 | backup name mover |
| head 9.9 | 4 of 32 | +0.438 | 4 | 3 | 0.81 | name mover |
| head 1.10 | 4 of 32 | -0.747 | 4 | 0 | -0.59 | — |
| head 1.3 | 3 of 32 | +0.688 | 3 | 3 | 1.46 | — |
| head 8.6 | 2 of 32 | +0.676 | 2 | 2 | 0.99 | S-inhibition |
| head 11.1 | 2 of 32 | +0.201 | 2 | 2 | 1.11 | — |

## Neurons that pushed most often

| Neuron | Runs in the top 5 | Mean push | Tested | Confirmed |
|---|---|---|---|---|
| neuron 7.2367 | 32 | -0.756 | 32 | 0 |
| neuron 8.1253 | 26 | -0.695 | 26 | 0 |
| neuron 5.1888 | 14 | -0.422 | 14 | 0 |
| neuron 10.379 | 9 | +0.433 | 9 | 9 |
| neuron 9.840 | 8 | +0.182 | 8 | 6 |
| neuron 10.1793 | 7 | +0.390 | 7 | 7 |
| neuron 11.2926 | 5 | +0.305 | 5 | 5 |
| neuron 0.2845 | 5 | -0.401 | 5 | 0 |

## Every run where head 0.9 was in the top 5 or tested

| Run | Prompt | Push rank | Drop when zeroed | Verdict |
|---|---|---|---|---|
| 1 | When Emma and Alice went to the store, Alice gave a drink to | 1 | 3.06 | causal |
| 2 | When Peter and Mary went to the store, Mary gave a drink to | 1 | 3.44 | causal |
| 4 | When Alice and Paul went to the store, Paul gave a drink to | 1 | 3.34 | causal |
| 5 | When Anna and Kate went to the store, Kate gave a drink to | 1 | 3.91 | causal |
| 8 | When Dan and Alice went to the store, Alice gave a drink to | 1 | 2.05 | causal |
| 11 | When Mark and Jack went to the park, Jack gave a ball to | 1 | 1.90 | causal |
| 12 | When Dan and Alice went to the park, Alice gave a ball to | 1 | 1.46 | causal |
| 19 | After Alice and Kate went to the office, Kate gave a book to | 1 | 2.47 | causal |
| 20 | After Mark and Mary went to the office, Mary gave a book to | 1 | 0.73 | causal |
| 23 | After Mary and Anna went to the office, Anna gave a book to | 1 | 1.48 | causal |
| 24 | After Alice and Peter went to the office, Peter gave a book to | 1 | 2.41 | causal |
| 25 | While Lisa and James were working at the house, James gave a key to | 1 | 2.28 | causal |
| 26 | While Lisa and David were working at the house, David gave a key to | 1 | 5.14 | causal |
| 27 | While Tom and James were working at the house, James gave a key to | 1 | 1.64 | causal |
| 28 | While Kate and James were working at the house, James gave a key to | 1 | 2.12 | causal |
| 29 | While Dan and Emma were working at the house, Emma gave a key to | 1 | 1.09 | causal |
| 30 | While Jack and John were working at the house, John gave a key to | 1 | 2.45 | causal |
| 32 | While Alice and John were working at the house, John gave a key to | 1 | 3.92 | causal |
| 3 | When Mark and Alice went to the store, Alice gave a drink to | 2 | 0.52 | not shown |
| 6 | When David and Anna went to the store, Anna gave a drink to | 2 | 4.02 | causal |
| 7 | When Paul and Mark went to the store, Mark gave a drink to | 2 | 3.37 | causal |
| 13 | When James and David went to the park, David gave a ball to | 2 | 3.86 | causal |
| 15 | When Lisa and Kate went to the park, Kate gave a ball to | 2 | 7.16 | causal |
| 18 | After Paul and Mark went to the office, Mark gave a book to | 2 | 5.14 | causal |
| 21 | After Mary and John went to the office, John gave a book to | 2 | 3.59 | causal |
| 22 | After Emma and David went to the office, David gave a book to | 2 | 7.35 | causal |
| 14 | When Tom and Jack went to the park, Jack gave a ball to | 3 | 4.36 | causal |
| 10 | When James and Anna went to the park, Anna gave a ball to | 4 | 1.85 | causal |
| 31 | While Tom and Sarah were working at the house, Sarah gave a key to | 4 | 3.30 | causal |
| 9 | When Dan and Emma went to the park, Emma gave a ball to | 5 | 2.27 | causal |
| 17 | After Peter and Sarah went to the office, Sarah gave a book to | 5 | 2.62 | causal |

## One run as linked objects

Prompt: `When Emma and Alice went to the store, Alice gave a drink to`, answer ' Emma' (35.6%), logit difference 2.40.

| Head | Push | Reads (share) | Drop when zeroed | Controls (mean) | Verdict |
|---|---|---|---|---|---|
| head 0.9 | +2.532 | <|endoftext|> 22%, to 9%, to 7% | 3.06 | -0.01 | causal |
| head 5.9 | +1.539 | <|endoftext|> 84%, store 2%, the 2% | 1.07 | 0.07 | causal |
| head 0.1 | -1.359 | to 52%, to 45%, and 2% | -1.83 | 0.01 | not shown |
| head 11.10 | -1.113 | Emma 56%, Alice 18%, Alice 9% | -1.10 | 0.16 | not shown |
| head 1.10 | -1.055 | drink 14%, to 11%, gave 10% | -0.65 | 0.13 | not shown |

## Caveats

- Push is a first-order estimate of zeroing a component; zero ablation is cruder than mean ablation, and heads that only matter together, or that backup heads replace, are missed one at a time.
- A head's attention share says where it reads from, not what it copies.
- 32 prompts; the published work used hundreds.

Query the file yourself: `modeltrace links top --db links.sqlite`, `modeltrace links component "head 9.9" --db links.sqlite`, `modeltrace links run 1 --db links.sqlite`.

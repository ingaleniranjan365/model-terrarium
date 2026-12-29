---
title: model-terrarium
emoji: 🌱
colorFrom: gray
colorTo: green
sdk: static
app_file: index.html
pinned: true
license: apache-2.0
short_description: What made GPT-2 say that? Switch it off and see.
models:
  - openai-community/gpt2
tags:
  - interpretability
  - mechanistic-interpretability
  - sparse-autoencoders
  - gpt2
---

# What made GPT-2 say that?

Pick a sentence, see the six features that pushed GPT-2 small's next word hardest, and switch them off. Every
combination was run on the real model, so each answer on the page is a measurement.

- Made with [model-terrarium](https://github.com/ingaleniranjan365/model-terrarium), observability for what happens inside
  a language model. [Website](https://ingaleniranjan365.github.io/model-terrarium/), and `uvx model-terrarium` from [PyPI](https://pypi.org/project/model-terrarium/).
- [How it works, step by step](https://niranjan-ingale.web.app/writing/model-terrarium/): the post behind it, by
  [Niranjan Ingale](https://niranjan-ingale.web.app/).
- The numbers in `data.json` come from
  [experiments/switchboard.py](https://github.com/ingaleniranjan365/model-terrarium/blob/main/experiments/switchboard.py).
- 11 of the 14 sentences measured are shown: the ones where GPT-2 small's top word gets at least 5%. The table for
  [all 14](https://github.com/ingaleniranjan365/model-terrarium/blob/main/docs/reports/2026-12-29-switchboard.md) is in
  the repo.
- Feature descriptions are [Neuronpedia](https://www.neuronpedia.org)'s generated explanations: guesses, until switching
  a feature off backs them.

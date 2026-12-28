# Pictures and video

| File | What | Made by |
|---|---|---|
| `architecture.svg` | how modeltrace works, from prompt to its four outputs | drawn by hand |
| `trace-eiffel.png` | one trace: per layer, the push toward " London" for the Eiffel Tower prompt, and its proof | `make_figures.py` from `data/eiffel-trace.json` |
| `ioi-heads.png` | all 144 heads on 32 name-swap prompts, mean-ablated, with the published circuit outlined | `make_figures.py` from `results/2026-12-28/ioi_head_checks.json` |
| `otel-trace.png` | the Eiffel trace sent through the real OpenTelemetry exporter, laid out like Jaeger | `make_figures.py`, with `data/layer_timings_gpt2-small_intel-mac.json` |
| `viewer.png`, `viewer-run.png` | the link store viewer on the 32-prompt mean-ablation run | screenshots of `modeltrace links view` |

Redraw the charts with `uv run python docs/media/make_figures.py`.

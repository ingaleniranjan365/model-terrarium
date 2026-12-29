# Pictures and video

| File | What | Made by |
|---|---|---|
| `architecture.svg`, `architecture-phone.svg` | how model-terrarium works, from prompt to its four outputs, wide and in one column | drawn by hand |
| `trace-eiffel.png` | one trace: per layer, the push toward " London" for the Eiffel Tower prompt, and its proof | `make_figures.py` from `data/eiffel-trace.json` |
| `ioi-heads.png` | all 144 heads on 32 name-swap prompts, mean-ablated, with the published circuit outlined | `make_figures.py` from `results/2026-12-28/ioi_head_checks.json` |
| `otel-trace.png` | the Eiffel trace sent through the real OpenTelemetry exporter, laid out like Jaeger | `make_figures.py`, with `data/layer_timings_gpt2-small_intel-mac.json` |
| `viewer.png`, `viewer-run.png` | the link store viewer on the 32-prompt mean-ablation run | screenshots of `model-terrarium links view` |

Redraw the charts with `uv run python docs/media/make_figures.py`.

## The explainer video

A narrated 3-minute explainer: the Eiffel trace and its proof, the name-swap heads, the head 0.9 lesson, and where
results go (OpenTelemetry, the link store). Every number in it comes from the runs above.

- `explainer.gif`, `explainer-poster.jpg`: a 9-second loop and a still from it.
- The full video (1080p, 6.8 MB) isn't kept in git; a 720p copy is on the website (`site/public/media/explainer.mp4`).
- `video/model_terrarium_video.py` draws it frame by frame with cairo and narrates it with
  [Kokoro](https://github.com/thewh1teagle/kokoro-onnx) (voice `af_heart`); `video/engine.py` is the small animation
  engine, adapted from prodproxy's. Each scene's length comes from its narration, and captions are burnt in.

```bash
pip install cairocffi numpy kokoro-onnx            # and ffmpeg; Kokoro's model and voices in $KOKORO_DIR
python3 docs/media/video/model_terrarium_video.py                   # renders to $VIDEO_OUT
python3 docs/media/video/model_terrarium_video.py proof             # one scene again, then reassemble
python3 docs/media/video/model_terrarium_video.py stills proof@6    # a still, to check a frame
```

"""Feature labels from Neuronpedia, and a trace as OpenTelemetry spans or JSON.

Labels are Neuronpedia's automatically generated explanations of what a feature fires on. They're hypotheses: a trace
says so, and `prove` is what tests one.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from .core import PRESETS, Trace

CACHE = Path(os.environ.get("MODELTRACE_CACHE") or Path.home() / ".cache" / "modeltrace")


def label(preset: str, layer: int, index: int, offline: bool = False) -> str | None:
    """Neuronpedia's top explanation for a feature, cached on disk. None if there is none or it can't be reached."""
    if preset not in PRESETS:
        return None
    model_id, sae_set = PRESETS[preset]["neuronpedia"]
    key = f"{model_id}/{sae_set.format(layer=layer)}/{index}"
    path = CACHE / "labels.json"
    cache = json.loads(path.read_text()) if path.exists() else {}
    if key in cache:
        return cache[key]
    if offline:
        return None
    import httpx
    try:
        r = httpx.get(f"https://www.neuronpedia.org/api/feature/{key}", timeout=20)
        exps = r.json().get("explanations") or [] if r.status_code == 200 else []
        text = (exps[0].get("description") or "").strip() if exps else None
    except (httpx.HTTPError, ValueError):
        return None
    cache[key] = text
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cache, indent=0))
    return text


def add_labels(t: Trace, preset: str, offline: bool = False) -> Trace:
    for L in t.layers:
        for f in L["features"]:
            f.label = label(preset, f.layer, f.id, offline)
    return t


def to_dict(t: Trace) -> dict:
    return {
        "prompt": t.prompt, "tokens": t.tokens, "prediction": t.prediction, "target": t.target,
        "note": "feature labels are Neuronpedia's generated explanations: hypotheses until `prove` tests them",
        "layers": [{**{k: v for k, v in L.items() if k != "features"},
                    "features": [vars(f) for f in L["features"]]} for L in t.layers],
    }


SPAN_NS = 1_000_000  # synthetic duration of one layer span: 1 ms
DEFAULT_TIMINGS = Path.home() / ".modeltrace" / "layer_timings.json"


def load_timings(timings) -> dict | None:
    """Benchmark layer timings, as written by experiments/time_layers.py: a dict, a path to its JSON, "auto" (the file
    named by $MODELTRACE_TIMINGS, else ~/.modeltrace/layer_timings.json, if either exists), or None (no timings).
    The numbers are averages over a benchmark run, not this request's measured time."""
    if timings is None or isinstance(timings, dict):
        return timings
    if timings == "auto":
        env = os.environ.get("MODELTRACE_TIMINGS")
        path = Path(env) if env else DEFAULT_TIMINGS
        return json.loads(path.read_text()) if path.is_file() else None
    return json.loads(Path(timings).read_text())


def _durations(t: Trace, timings: dict | None) -> tuple[list[int], str, str | None]:
    """Nanoseconds per layer span, the timing kind, and where the numbers came from."""
    if not timings:
        return [SPAN_NS] * len(t.layers), "synthetic", None
    means = {int(L["layer"]): float(L["mean_ms"]) for L in timings["layers"]}
    durs = [max(1, int(means.get(int(L["layer"]), 1.0) * 1e6)) for L in t.layers]
    src = timings.get("source") or (f"benchmark mean over {timings.get('n_prompts', '?')} prompts, "
                                    f"{timings.get('model', '?')}, {timings.get('machine', '?')} CPU")
    return durs, "estimated", src


def parent_context(parent):
    """An OpenTelemetry context to put the model's spans under: None, a Context, or a W3C traceparent string such as
    "00-<trace id>-<span id>-01" (what an application's request span would pass along)."""
    if parent is None or not isinstance(parent, str):
        return parent
    from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator
    return TraceContextTextMapPropagator().extract({"traceparent": parent})


def _provider(service: str, model: str, endpoint: str | None, exporter):
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    if exporter is None:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        exporter = OTLPSpanExporter(endpoint=f"{endpoint.rstrip('/')}/v1/traces")
    provider = TracerProvider(resource=Resource.create({"service.name": service, "modeltrace.model": model}))
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider


def to_otel(t: Trace, endpoint: str | None = "http://localhost:4318", service: str = "modeltrace", model: str = "",
            exporter=None, parent=None, top: int | None = None, timings=None) -> str:
    """One trace per prompt: a root span for the forward pass and a child span per layer. Returns the trace id (hex),
    to find it in Jaeger or Grafana.

    Each layer span carries its features twice: as typed, searchable attributes (`modeltrace.feature.<rank>.id`,
    `.activation`, `.attribution`, `.label`, ranked by |attribution|, plus `modeltrace.top_feature.*` and
    `modeltrace.attribution_sum`) and as one event per feature. The older `modeltrace.features` string list is kept.

    Timing: per-layer compute time isn't measured for the request. With `timings` (a dict, a JSON path or "auto"; see
    `load_timings`), each layer span lasts that layer's mean time from a benchmark run (`modeltrace.timing =
    "estimated"`, `modeltrace.timing_source` says which benchmark). Without it, every layer span lasts 1 ms
    (`modeltrace.timing = "synthetic"`): span lengths mean nothing, only their order does. Spans run back to back in
    layer order and the root covers them.

    `parent` (an OpenTelemetry Context or a W3C traceparent string) puts the root span under an application's span,
    so a request trace and the model's internals show up as one trace. The root span also carries OpenTelemetry's
    GenAI attributes (`gen_ai.operation.name`, `gen_ai.request.model`, `gen_ai.usage.input_tokens`), so tools that
    read LLM-call traces recognise it. `exporter` replaces OTLP (e.g. in tests)."""
    provider = _provider(service, model, endpoint, exporter)
    tracer = provider.get_tracer("modeltrace")
    start = time.time_ns()
    durs, kind, source = _durations(t, load_timings(timings))
    starts = [start + sum(durs[:i]) for i in range(len(durs))]
    root = tracer.start_span("forward", context=parent_context(parent), start_time=start)
    root.set_attribute("gen_ai.operation.name", "text_completion")
    if model:
        root.set_attribute("gen_ai.request.model", model)
    root.set_attribute("gen_ai.usage.input_tokens", len(t.tokens))
    root.set_attribute("modeltrace.prompt", t.prompt)
    root.set_attribute("modeltrace.target", t.target)
    root.set_attribute("modeltrace.prediction", [f"{tok!r} {p}" for tok, p in t.prediction])
    root.set_attribute("modeltrace.timing", kind)
    if source:
        root.set_attribute("modeltrace.timing_source", source)
    if t.prediction:
        root.set_attribute("modeltrace.top_prediction", t.prediction[0][0])
        root.set_attribute("modeltrace.top_prediction_prob", float(t.prediction[0][1]))
    from opentelemetry import trace as ot
    ctx = ot.set_span_in_context(root)
    for i, L in enumerate(t.layers):
        s = tracer.start_span(f"layer {L['layer']}", context=ctx, start_time=starts[i])
        s.set_attribute("modeltrace.layer", L["layer"])
        s.set_attribute("modeltrace.hook", L["hook"])
        s.set_attribute("modeltrace.active_features", L["active"])
        s.set_attribute("modeltrace.unexplained_variance", L["unexplained_variance"])
        s.set_attribute("modeltrace.timing", kind)
        if source:
            s.set_attribute("modeltrace.timing_source", source)
        feats = sorted(L["features"], key=lambda f: -abs(f.attribution))[:top]
        s.set_attribute("modeltrace.features", [
            f"{f.key()} act={f.activation} attr={f.attribution}" + (f" | {f.label}" if f.label else "") for f in feats])
        s.set_attribute("modeltrace.attribution_sum", float(sum(f.attribution for f in L["features"])))
        if feats:
            s.set_attribute("modeltrace.top_feature.id", int(feats[0].id))
            s.set_attribute("modeltrace.top_feature.key", feats[0].key())
            s.set_attribute("modeltrace.top_feature.attribution", float(feats[0].attribution))
        for r, f in enumerate(feats):
            s.set_attribute(f"modeltrace.feature.{r}.id", int(f.id))
            s.set_attribute(f"modeltrace.feature.{r}.activation", float(f.activation))
            s.set_attribute(f"modeltrace.feature.{r}.attribution", float(f.attribution))
            if f.label:
                s.set_attribute(f"modeltrace.feature.{r}.label", f.label)
            s.add_event(f.key(), {"layer": int(f.layer), "id": int(f.id), "activation": float(f.activation),
                                  "attribution": float(f.attribution), "label": f.label or "", "label_is": "hypothesis"},
                        timestamp=starts[i])
        s.end(end_time=starts[i] + durs[i])
    tid = format(root.get_span_context().trace_id, "032x")
    root.end(end_time=start + (sum(durs) if durs else SPAN_NS))
    provider.shutdown()
    return tid

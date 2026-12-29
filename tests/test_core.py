"""The trace and the proof on a tiny random model and random SAEs: no downloads, so it runs anywhere."""
import json
import sys
from pathlib import Path

import torch
from sae_lens import SAE, SAEConfig
from transformer_lens import HookedTransformer, HookedTransformerConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from model_terrarium import core, export  # noqa: E402

torch.manual_seed(0)
cfg = HookedTransformerConfig(n_layers=3, d_model=32, d_head=8, n_heads=4, d_mlp=64, n_ctx=16, d_vocab=60,
                              act_fn="gelu", normalization_type="LN")
model = HookedTransformer(cfg)
saes = {}
for L in range(3):
    sae = SAE(SAEConfig(architecture="standard", d_in=32, d_sae=128, activation_fn_str="relu", apply_b_dec_to_input=True,
                        finetuning_scaling_factor=False, context_size=16, model_name="tiny", hook_name=f"blocks.{L}.hook_resid_pre",
                        hook_layer=L, hook_head_index=None, prepend_bos=False, dataset_path="", dataset_trust_remote_code=False,
                        normalize_activations="none", dtype="float32", device="cpu", sae_lens_training_version=None))
    with torch.no_grad():
        sae.W_enc.normal_(0, 0.3)
        sae.W_dec.copy_(sae.W_enc.T / sae.W_enc.T.norm(dim=1, keepdim=True))
        sae.b_enc.fill_(0.05)
    saes[L] = sae
lens = core.Lens(model, saes)
toks = torch.tensor([[1, 5, 9, 13, 2, 7]])

t = core.trace(lens, toks, top_k=4)
assert len(t.layers) == 3 and all(L["active"] > 0 for L in t.layers), t.layers
assert t.prediction and abs(sum(p for _, p in t.prediction)) <= 1.0
top = t.top(4)
assert top and all(f.activation > 0 for f in top)
# attribution is activation x (decoder direction . gradient): check one by hand
f = top[0]
kept = {}
def keep(x, hook):
    x.retain_grad(); kept["x"] = x; return x
with torch.enable_grad():
    logits = model.run_with_hooks(toks, fwd_hooks=[(f"blocks.{f.layer}.hook_resid_pre", keep)])
    logits[0, -1, int(logits[0, -1].argmax())].backward()
g = kept["x"].grad[0, -1]
acts = saes[f.layer].encode(kept["x"][0, -1].detach().unsqueeze(0))[0]
assert abs(float(acts[f.id] * (saes[f.layer].W_dec[f.id] @ g)) - f.attribution) < 1e-3

# proof: switching nothing off changes nothing; switching features off changes the probability
none = core.prove(lens, toks, [], controls=0)
assert none["probability_before"] == none["probability_after"], none
res = core.prove(lens, toks, top, controls=3)
assert res["probability_before"] != res["probability_after"] and res["controls"] == 3, res
assert res["verdict"].startswith(("causal", "not shown")), res

d = export.to_dict(t)
json.dumps(d, default=str)
assert d["note"].startswith("feature labels")

# OpenTelemetry: spans go to a local OTLP receiver
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
got = []
class H(BaseHTTPRequestHandler):
    def do_POST(self):
        got.append(self.rfile.read(int(self.headers["content-length"])))
        self.send_response(200); self.end_headers()
    def log_message(self, *a): pass
srv = HTTPServer(("127.0.0.1", 0), H)
threading.Thread(target=srv.serve_forever, daemon=True).start()
tid = export.to_otel(t, f"http://127.0.0.1:{srv.server_port}", model="tiny")
srv.shutdown()
assert len(tid) == 32 and len(got) == 4 and b"layer 1" in b"".join(got), (tid, len(got))

# the same export into memory: typed, searchable attributes, synthetic timing, and a parent span
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter  # noqa: E402
mem = InMemorySpanExporter()
tid2 = export.to_otel(t, exporter=mem, model="tiny", parent="00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01")
spans = {s.name: s for s in mem.get_finished_spans()}
root, layers = spans["forward"], [spans[f"layer {L['layer']}"] for L in t.layers]
assert tid2 == "0af7651916cd43dd8448eb211c80319c" and root.parent.span_id == 0xb7ad6b7169203331, (tid2, root.parent)
assert root.attributes["model_terrarium.timing"] == "synthetic"
assert root.attributes["gen_ai.operation.name"] == "text_completion" and root.attributes["gen_ai.request.model"] == "tiny"
assert root.attributes["gen_ai.usage.input_tokens"] == len(t.tokens)
for i, (s, L) in enumerate(zip(layers, t.layers)):
    assert s.parent.span_id == root.context.span_id
    assert s.end_time - s.start_time == export.SPAN_NS and s.start_time == root.start_time + i * export.SPAN_NS
    ranked = sorted(L["features"], key=lambda f: -abs(f.attribution))
    if ranked:
        a0 = s.attributes
        assert a0["model_terrarium.feature.0.id"] == ranked[0].id and isinstance(a0["model_terrarium.feature.0.id"], int)
        assert isinstance(a0["model_terrarium.feature.0.attribution"], float) and isinstance(a0["model_terrarium.feature.0.activation"], float)
        assert a0["model_terrarium.top_feature.attribution"] == ranked[0].attribution
        assert abs(a0["model_terrarium.attribution_sum"] - sum(f.attribution for f in L["features"])) < 1e-9
        assert len(s.events) == len(L["features"]) and isinstance(s.events[0].attributes["attribution"], float)
        assert len(a0["model_terrarium.features"]) == len(L["features"])
assert root.end_time == root.start_time + len(t.layers) * export.SPAN_NS

# estimated timing from a benchmark file: each layer span lasts that layer's mean, back to back, root covers them
import json as _json, os as _os, tempfile as _tf  # noqa: E401,E402
fake = {"model": "tiny", "machine": "x86_64", "n_prompts": 3,
        "layers": [{"layer": L["layer"], "mean_ms": 2.0 + i} for i, L in enumerate(t.layers)]}
mem2 = InMemorySpanExporter()
export.to_otel(t, exporter=mem2, model="tiny", timings=fake)
sp2 = {s.name: s for s in mem2.get_finished_spans()}
root2, lay2 = sp2["forward"], [sp2[f"layer {L['layer']}"] for L in t.layers]
assert root2.attributes["model_terrarium.timing"] == "estimated"
assert root2.attributes["model_terrarium.timing_source"] == "benchmark mean over 3 prompts, tiny, x86_64 CPU"
cursor = root2.start_time
for i, s in enumerate(lay2):
    assert s.attributes["model_terrarium.timing"] == "estimated"
    assert s.start_time == cursor and s.end_time - s.start_time == int((2.0 + i) * 1e6), (i, s.start_time, cursor)
    cursor = s.end_time
assert root2.end_time == cursor
# the same timings read from a path, and found through $MODEL_TERRARIUM_TIMINGS with "auto"
with _tf.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
    _json.dump(fake, fh)
assert export.load_timings(fh.name) == fake
_os.environ["MODEL_TERRARIUM_TIMINGS"] = fh.name
assert export.load_timings("auto") == fake
_os.environ["MODEL_TERRARIUM_TIMINGS"] = fh.name + ".missing"
assert export.load_timings("auto") is None and export.load_timings(None) is None
del _os.environ["MODEL_TERRARIUM_TIMINGS"]
# the CLI's tiny preset: the quickstart that needs no download
import contextlib as _cl
import io as _io

from model_terrarium import cli  # noqa: E402

for _cmd, _key in (("trace", "layers"), ("prove", "verdict")):
    _buf = _io.StringIO()
    with _cl.redirect_stdout(_buf):
        assert cli.main([_cmd, "The Eiffel Tower is in the city of", "--preset", "tiny", "--offline", "--top", "2"]) == 0
    assert _key in json.loads(_buf.getvalue())

print("ALL OK (model-terrarium core)")

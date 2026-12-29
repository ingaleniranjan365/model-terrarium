"""Benchmark how long each part of a forward pass takes, for estimated span lengths in model-terrarium's OpenTelemetry export.

Runs about 100 short, varied prompts through the model on the CPU (after a few warm-up runs) and times each block with
hooks: block L runs from its hook_resid_pre to block L+1's (the last block to ln_final), plus the embedding and the
unembedding (final LayerNorm and the vocabulary projection). Writes layer_timings.json and RESULTS.md to --out.

The numbers are averages for this machine and prompt length, not any one request's time. Copy layer_timings.json to
~/.model-terrarium/layer_timings.json (or point $MODEL_TERRARIUM_TIMINGS at it) and `model-terrarium trace --otlp` uses it.
"""
import argparse
import json
import platform
import statistics
import time
from pathlib import Path

import torch

SUBJECTS = ["The Eiffel Tower", "My grandmother", "The new database", "A small river", "The committee", "Our team",
            "The old castle", "This function", "The football match", "A quiet village"]
VERBS = ["is in the city of", "decided to", "was built because", "runs faster when", "gave a book to",
         "never forgets", "looks like", "will open on", "depends on the", "was found near"]


def prompts(n: int) -> list[str]:
    out = [f"{s} {v}" for s in SUBJECTS for v in VERBS]
    return out[:n]


def pct(xs: list[float], q: float) -> float:
    s = sorted(xs)
    return s[min(len(s) - 1, int(q * len(s)))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--tiny", action="store_true")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    torch.set_grad_enabled(False)
    if a.tiny:
        from model_terrarium.testing import tiny_lens
        lens = tiny_lens(); model, name = lens.model, "tiny (code check only)"
        to_tokens = lambda p: torch.tensor([[lens.model.tokenizer.id(w) for w in p.split()]])  # noqa: E731
    else:
        from transformer_lens import HookedTransformer
        model, name = HookedTransformer.from_pretrained("gpt2-small", device="cpu"), "gpt2-small"
        to_tokens = model.to_tokens
    model.eval()
    nl = model.cfg.n_layers
    names = [f"blocks.{L}.hook_resid_pre" for L in range(nl)] + ["ln_final.hook_scale"]
    stamp: dict[str, float] = {}

    def hook(x, hook):
        stamp[hook.name] = time.perf_counter()
    fwd = [(n, hook) for n in names]

    runs = {"embed": [], "unembed": [], **{L: [] for L in range(nl)}}
    ps = prompts(a.n)
    for p in ps[:5]:  # warm-up, not recorded
        model.run_with_hooks(to_tokens(p), fwd_hooks=fwd)
    for p in ps:
        toks = to_tokens(p)
        stamp.clear()
        t0 = time.perf_counter()
        model.run_with_hooks(toks, fwd_hooks=fwd)
        t1 = time.perf_counter()
        runs["embed"].append((stamp[names[0]] - t0) * 1e3)
        for L in range(nl):
            runs[L].append((stamp[names[L + 1]] - stamp[names[L]]) * 1e3)
        runs["unembed"].append((t1 - stamp[names[-1]]) * 1e3)

    def row(xs):
        return {"mean_ms": round(statistics.mean(xs), 4), "p50_ms": round(pct(xs, 0.5), 4), "p95_ms": round(pct(xs, 0.95), 4)}
    res = {"model": name, "machine": platform.machine(), "torch": torch.__version__, "device": "cpu",
           "n_prompts": len(ps), "tokens_per_prompt": round(statistics.mean(to_tokens(p).shape[1] for p in ps), 1),
           "layers": [{"layer": L, **row(runs[L])} for L in range(nl)],
           "embed": row(runs["embed"]), "unembed": row(runs["unembed"])}
    res["total_ms"] = round(sum(L["mean_ms"] for L in res["layers"]) + res["embed"]["mean_ms"] + res["unembed"]["mean_ms"], 4)
    res["source"] = f"benchmark mean over {len(ps)} prompts, {name}, {platform.machine()} CPU"
    (out / "layer_timings.json").write_text(json.dumps(res, indent=2))
    lines = [f"# Per-layer forward timings: {name}", "",
             f"{len(ps)} prompts of about {res['tokens_per_prompt']} tokens, CPU ({platform.machine()}, torch {torch.__version__}), "
             f"after 5 warm-up runs. Mean forward pass: {res['total_ms']} ms.", "",
             "| Part | Mean (ms) | p50 (ms) | p95 (ms) |", "|---|---|---|---|",
             f"| embedding | {res['embed']['mean_ms']} | {res['embed']['p50_ms']} | {res['embed']['p95_ms']} |"]
    lines += [f"| layer {L['layer']} | {L['mean_ms']} | {L['p50_ms']} | {L['p95_ms']} |" for L in res["layers"]]
    lines += [f"| unembedding | {res['unembed']['mean_ms']} | {res['unembed']['p50_ms']} | {res['unembed']['p95_ms']} |", "",
              "These are benchmark averages, used as estimated span lengths (`model_terrarium.timing = \"estimated\"`); "
              "they are not measured per request. To use them: copy layer_timings.json to ~/.model-terrarium/.", ""]
    (out / "RESULTS.md").write_text("\n".join(lines))
    print((out / "RESULTS.md").read_text())


if __name__ == "__main__":
    main()

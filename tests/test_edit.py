"""Scores against a mean and a forward pass with parts really removed, on a tiny random model: no downloads."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from model_terrarium import edit  # noqa: E402
from model_terrarium.testing import tiny_lens  # noqa: E402

torch.manual_seed(0)
m = tiny_lens(layers=3).model
cfg = m.cfg
seqs = [torch.randint(1, cfg.d_vocab, (n,)) for n in (7, 5, 9, 6)]
toks, last = edit.pad(seqs)
batches = [(toks, last)]

# the plain forward pass matches TransformerLens, and padding after the last real token changes nothing before it
with torch.no_grad():
    ref_logits = m(toks)
full = edit.Pruned(m)
assert torch.allclose(full(toks), ref_logits, atol=1e-4), (full(toks) - ref_logits).abs().max()
for i, s in enumerate(seqs):
    with torch.no_grad():
        alone = m(s[None])
    assert torch.allclose(alone[0, -1], ref_logits[i, last[i]], atol=1e-4)

mu = edit.means(m, batches)
assert mu.z.shape == (cfg.n_layers, cfg.n_heads, cfg.d_head) and mu.post.shape == (cfg.n_layers, cfg.d_mlp)


def mean_hooks(heads=(), neurons=(), skip=()):
    hooks = []
    for L, h in heads:
        def f(z, hook, h=h, L=L):
            z = z.clone(); z[:, :, h] = mu.z[L, h]; return z
        hooks.append((f"blocks.{L}.attn.hook_z", f))
    for L, n in neurons:
        def f(a, hook, n=n, L=L):
            a = a.clone(); a[:, :, n] = mu.post[L, n]; return a
        hooks.append((f"blocks.{L}.mlp.hook_post", f))
    for L in skip:
        store = {}

        def pre(x, hook):
            store["x"] = x
        def post(x, hook, L=L):
            return store["x"] + mu.block[L]
        hooks += [(f"blocks.{L}.hook_resid_pre", pre), (f"blocks.{L}.hook_resid_post", post)]
    return hooks


# removing heads, neurons and whole layers for real equals mean ablation with hooks
heads, neurons = [(0, 1), (1, 3), (2, 0)], [(0, 5), (2, 17), (2, 18)]
plan = edit.Plan(heads=edit.keep_plan(m, "head", heads).heads, neurons=edit.keep_plan(m, "neuron", neurons).neurons,
                 skip=[1])
pr = edit.Pruned(m, plan, mu)
with torch.no_grad():
    hooked = m.run_with_hooks(toks, fwd_hooks=mean_hooks(heads, neurons, [1]))
assert torch.allclose(pr(toks), hooked, atol=1e-4), (pr(toks) - hooked).abs().max()
assert pr.params() < full.params()
# a whole layer of heads removed still works
allgone = edit.Pruned(m, edit.keep_plan(m, "head", [(0, h) for h in range(cfg.n_heads)]), mu)
with torch.no_grad():
    hooked = m.run_with_hooks(toks, fwd_hooks=mean_hooks([(0, h) for h in range(cfg.n_heads)]))
assert torch.allclose(allgone(toks), hooked, atol=1e-4)

# early exit: the logit lens after layer 2
ex = edit.Pruned(m, edit.Plan(exit_layer=2))
with torch.no_grad():
    _, cache = m.run_with_cache(toks)
lens_logits = m.unembed(m.ln_final(cache["blocks.1.hook_resid_post"]))
assert torch.allclose(ex(toks), lens_logits, atol=1e-4)
assert len(ex.layers) == 2

# scores: signed first-order estimates, one per row; the estimate tracks the real change for a small edit
tgt = 3


def metric(logits, toks, last):
    return logits[torch.arange(len(last)), last, tgt]


s = edit.scores(m, batches, metric, mu)
assert s["head"].shape == (4, cfg.n_layers, cfg.n_heads)
assert s["neuron"].shape == (4, cfg.n_layers, cfg.d_mlp) and s["layer"].shape == (4, cfg.n_layers)
with torch.no_grad():
    base = metric(m(toks), toks, last)
est, real = [], []
for L in range(cfg.n_layers):
    for h in range(cfg.n_heads):
        with torch.no_grad():
            after = metric(m.run_with_hooks(toks, fwd_hooks=mean_hooks([(L, h)])), toks, last)
        est.append(s["head"][:, L, h]); real.append(base - after)
est, real = torch.cat(est), torch.cat(real)
corr = torch.corrcoef(torch.stack([est, real]))[0, 1]
assert corr > 0.8, corr
print("test_edit: ok", f"(head estimate vs real mean ablation r={float(corr):.3f})")

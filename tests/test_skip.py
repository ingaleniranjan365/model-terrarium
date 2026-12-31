"""Skipping layers per token, on a tiny random model: no downloads."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from model_terrarium import skip  # noqa: E402
from model_terrarium.testing import tiny_lens  # noqa: E402

torch.manual_seed(0)
m = tiny_lens(layers=3, d_model=64).model
cfg = m.cfg
nL = cfg.n_layers
toks = torch.randint(1, cfg.d_vocab, (3, 10))
mean = torch.randn(nL, cfg.d_model) * 0.1

with torch.no_grad():
    ref = m(toks)
    for visible in (True, False):
        out = skip.Skipper(m, mean, visible=visible)(toks)
        assert torch.allclose(out, ref, atol=1e-4), f"all layers run must equal the model (visible={visible})"

run = torch.rand(3, 10, nL) < 0.6
run[:, 0] = True


def reference(visible: bool):
    """The same skipping with TransformerLens hooks: skipped tokens get resid_pre + mean as the layer's output; when
    invisible, running tokens can't attend to them in that layer."""
    saved = {}
    hooks = []
    for L in range(nL):
        def keep(x, hook, L=L):
            saved[L] = x.clone()
            return x

        def replace(x, hook, L=L):
            x = x.clone()
            sk = ~run[:, :, L]
            x[sk] = saved[L][sk] + mean[L]
            return x

        def hide(scores, hook, L=L):
            return scores.masked_fill(~run[:, None, None, :, L], float("-inf"))

        hooks += [(f"blocks.{L}.hook_resid_pre", keep), (f"blocks.{L}.hook_resid_post", replace)]
        if not visible:
            hooks.append((f"blocks.{L}.attn.hook_attn_scores", hide))
    return m.run_with_hooks(toks, fwd_hooks=hooks)


with torch.no_grad():
    for visible in (True, False):
        got, ran = skip.Skipper(m, mean, visible=visible)(toks, run, return_run=True)
        assert torch.equal(ran, run)
        exp = reference(visible)
        assert torch.allclose(got, exp, atol=1e-4), (visible, float((got - exp).abs().max()))

    # a decision function sees the residual stream before each layer; the first position always runs
    seen = []

    def decide(L, x):
        seen.append(x.shape)
        return torch.zeros(x.shape[:2], dtype=torch.bool)

    got, ran = skip.Skipper(m, mean)(toks, decide, return_run=True)
    assert len(seen) == nL and ran[:, 0].all() and not ran[:, 1:].any()
    # skipping every layer at every later position = the embedding plus every layer's mean
    x = m.embed(toks) + m.pos_embed(toks)
    exp_last = x[:, 1:] + mean.sum(0)
    sk_ = skip.Skipper(m, mean)
    xs = sk_.embed(toks)
    for L in range(nL):
        xs = sk_.layer(L, xs, ran[..., L])
    assert torch.allclose(xs[:, 1:], exp_last, atol=1e-4)

    # nothing instead of the mean
    got0 = skip.Skipper(m, mean, fill="nothing")(toks, run)
    saved_mean = mean.clone()
    mean.zero_()
    exp0 = reference(True)
    mean.copy_(saved_mean)
    assert torch.allclose(got0, exp0, atol=1e-4)

# the router fit recovers a linear rule
X = torch.randn(500, 4)
w_true = torch.tensor([[1.0, -2.0, 0.5, 0.0], [0.0, 1.0, 1.0, -1.0]])
y = torch.stack([X @ w_true[i] + (i + 1.0) for i in range(2)], 1)          # [N, layers]
Xa = torch.cat([X, torch.ones(500, 1)], 1)
xtx = torch.einsum("na,nb->ab", Xa, Xa).expand(2, 5, 5).clone()
xty = torch.einsum("na,nl->la", Xa, y)
r = skip.fit_router(xtx, xty, 500, ridge=1e-6)
assert torch.allclose(r.weight, w_true, atol=1e-3) and torch.allclose(r.bias, torch.tensor([1.0, 2.0]), atol=1e-3)

c_full, c_half = skip.cost_per_token(cfg, 1.0), skip.cost_per_token(cfg, 0.5)
assert abs(c_full["layers"] - c_full["layers_full"]) < 1e-6 and c_half["layers"] < c_full["layers"]
assert skip.cost_per_token(cfg, 0.5, visible=False)["layers"] < c_half["layers"]
print("ok: skip")

"""Let each token decide, layer by layer, whether to run the next layer.

`Skipper` is a GPT-2 style model whose layers can be skipped per token. A token that skips a layer adds that layer's
average output instead (one vector, so it costs almost nothing) and goes on to the next one. Nothing else about the
model changes: with every layer run for every token, the output equals the original model's.

What a skipped token still does. With `visible=True` its key and value are computed, so that later tokens can read it
in that layer; it saves the query, the attention scores, the output projection and the whole MLP. With
`visible=False` it takes no part in the layer at all, as in Mixture-of-Depths (Raposo et al. 2024, arXiv:2404.02258),
which saves more and hides the token from the others. The first position always runs: GPT-2 uses it as a resting place
for attention.

Who decides. `run` is either a fixed answer, a bool tensor [batch, position, layer], or a function
`run(layer, x) -> bool [batch, position]` that sees each token's residual stream right before the layer. `Router`s make
such a function: one linear map per layer that predicts how much the layer will change this token's next-word
prediction, trained on traces (`trace_targets`) in closed form, with the model frozen.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import torch

from .edit import Pruned


@dataclass
class Router:
    """One linear map per layer from a token's (layer-normed) residual stream to the layer's predicted importance."""
    weight: torch.Tensor     # [n_layers, d_model]
    bias: torch.Tensor       # [n_layers]

    def score(self, layer: int, h: torch.Tensor) -> torch.Tensor:
        return h @ self.weight[layer] + self.bias[layer]


class Skipper(Pruned):
    """A GPT-2 style TransformerLens model that can skip layers per token, for real (skipped work is not done)."""

    def __init__(self, model, mean_block: torch.Tensor, visible: bool = True, fill: str = "mean"):
        super().__init__(model)
        self.mean_block = mean_block.detach().clone()
        self._set(visible, fill)
        H, dh, d = self.cfg.n_heads, self.cfg.d_head, self.cfg.d_model
        for ly in self.layers:                     # one matrix per projection instead of one per head: faster on a CPU
            for n in "QKV":
                ly[n] = ly.pop(f"W_{n}").permute(1, 0, 2).reshape(d, H * dh)
                ly["b" + n] = ly.pop(f"b_{n}").reshape(H * dh)
            ly["O"] = ly.pop("W_O").reshape(H * dh, d)

    def _set(self, visible: bool, fill: str) -> None:
        if fill not in ("mean", "nothing"):
            raise ValueError("fill is 'mean' or 'nothing'")
        self.visible = visible
        self.fill = self.mean_block if fill == "mean" else torch.zeros_like(self.mean_block)

    def variant(self, visible: bool = True, fill: str = "mean") -> "Skipper":
        """The same weights with other options, without copying the weights."""
        other = copy.copy(self)
        other._set(visible, fill)
        return other

    def embed(self, toks: torch.Tensor) -> torch.Tensor:
        return self.W_E[toks] + self.W_pos[: toks.shape[1]]

    def readout(self, x: torch.Tensor) -> torch.Tensor:
        return self._norm(x, self.ln_final) @ self.W_U + self.b_U

    def layer(self, L: int, x: torch.Tensor, run: torch.Tensor) -> torch.Tensor:
        """The residual stream after layer L, where only the tokens in `run` [B, T] run it."""
        ly, (B, T, d) = self.layers[L], x.shape
        H, dh = self.cfg.n_heads, self.cfg.d_head
        n_run = run.sum(1)
        Tq = int(n_run.max())
        out = x + self.fill[L]
        if Tq == 0:
            return out
        h = self._norm(x, ly["ln1"])
        k = (h @ ly["K"] + ly["bK"]).view(B, T, H, dh).permute(0, 2, 3, 1)           # [B, H, dh, T]
        v = (h @ ly["V"] + ly["bV"]).view(B, T, H, dh).transpose(1, 2)               # [B, H, T, dh]
        pos = torch.arange(T)
        if Tq == T and bool((n_run == T).all()):
            at, real, hq, xq = pos.expand(B, T), None, h, x
        else:                                       # positions of the running tokens, padded to the longest row
            at = torch.where(run, pos, T).sort(1).values[:, :Tq]
            real = at < T
            at = at.clamp_max(T - 1)
            hq, xq = h.gather(1, at[..., None].expand(-1, -1, d)), x.gather(1, at[..., None].expand(-1, -1, d))
        q = (hq @ ly["Q"] + ly["bQ"]).view(B, at.shape[1], H, dh).transpose(1, 2)    # [B, H, Tq, dh]
        hide = pos[None, None, None, :] > at[:, None, :, None]                       # no looking ahead
        if not self.visible:
            hide = hide | ~run[:, None, None, :]
        att = ((q @ k) / math.sqrt(dh)).masked_fill(hide, float("-inf")).softmax(-1)
        z = (att @ v).transpose(1, 2).reshape(B, at.shape[1], H * dh)
        xq = xq + z @ ly["O"] + ly["b_O"]
        if real is None:
            hm = self._norm(xq, ly["ln2"])
            return xq + self.act(hm @ ly["W_in"] + ly["b_in"]) @ ly["W_out"] + ly["b_out"]
        xr = xq[real]                               # [N, d]: the MLP only sees tokens that run
        hm = self._norm(xr, ly["ln2"])
        out[run] = xr + self.act(hm @ ly["W_in"] + ly["b_in"]) @ ly["W_out"] + ly["b_out"]
        return out

    @torch.no_grad()
    def __call__(self, toks: torch.Tensor, run=None, return_run: bool = False, readout: bool = True):
        """Logits [B, T, vocab] (with readout=False, the last residual stream instead); with return_run, also which
        layers each token ran [B, T, n_layers]."""
        x, done = self.embed(toks), []
        for L in range(len(self.layers)):
            if run is None:
                r = torch.ones(toks.shape, dtype=torch.bool)
            else:
                r = (run[..., L] if isinstance(run, torch.Tensor) else run(L, x)).clone()
                r[:, 0] = True
            done.append(r)
            x = self.layer(L, x, r)
        out = self.readout(x) if readout else x
        return (out, torch.stack(done, -1)) if return_run else out

    def routed(self, router: Router, tau: float):
        """A decision function: run layer L where the router's predicted importance is above tau."""
        return lambda L, x: router.score(L, self._norm(x, self.layers[L]["ln1"])) > tau


def fit_router(xtx: torch.Tensor, xty: torch.Tensor, n: float, ridge: float = 1e-2) -> Router:
    """Ridge regression per layer from running sums. xtx [nL, d+1, d+1], xty [nL, d+1]; the last input is a constant 1
    and is not penalised."""
    nL, D = xty.shape
    w = torch.empty(nL, D)
    for L in range(nL):
        A = (xtx[L] / n).double()
        lam = ridge * float(A.diagonal()[:-1].mean())
        A = A + torch.diag(torch.cat([torch.full((D - 1,), lam), torch.zeros(1)])).double()
        w[L] = torch.linalg.solve(A, (xty[L] / n).double()).float()
    return Router(w[:, :-1], w[:, -1])


def cost_per_token(cfg, share_run: float, ctx: int = 128, visible: bool = True) -> dict:
    """Multiply-adds per token inside the layers and in total, when a token runs `share_run` of the layers on average.
    Attention scores use the average context, ctx / 2."""
    d, dm, L, V = cfg.d_model, cfg.d_mlp, cfg.n_layers, cfg.d_vocab
    proj, scores, mlp = d * cfg.n_heads * cfg.d_head, 2 * d * ctx / 2, 2 * d * dm
    ran, skipped = 4 * proj + scores + mlp, (2 * proj if visible else 0)
    layers = L * (share_run * ran + (1 - share_run) * skipped)
    return {"layers": layers, "router": L * d, "readout": d * V, "total": layers + L * d + d * V,
            "layers_full": L * ran, "total_full": L * ran + d * V}

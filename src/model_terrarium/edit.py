"""Use what traces measure to change a model: score parts against a mean reference, then remove parts for real.

`means` records each head's, neuron's and layer's average output over reference text. `scores` measures, per prompt,
the first-order estimate of replacing a part with that average: (activation - mean) . gradient of a metric, summed
over positions. This is the same activation x gradient push that `model-terrarium links` records, with the mean as the
reference instead of zero, so it estimates mean ablation (attribution patching).

`Pruned` is a plain-torch forward pass for a TransformerLens GPT-2 style model that leaves parts out of the
computation instead of hooking them: a removed head's or neuron's average output, and a skipped layer's average
output, is folded into a bias, so the result equals mean ablation (with one mean per part, not per position) while
the matrices really shrink. `exit_layer` stops after that many layers and reads the answer as the last layer would
(the logit lens), so the layers after it are not run at all.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F


def pad(token_lists: list[torch.Tensor], pad_id: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-pad 1-D token tensors into [B, T]; returns the batch and each row's last real position. With causal
    attention, padding after the last real token cannot change anything at or before it."""
    T = max(len(t) for t in token_lists)
    out = torch.full((len(token_lists), T), pad_id, dtype=torch.long)
    for i, t in enumerate(token_lists):
        out[i, : len(t)] = t
    return out, torch.tensor([len(t) - 1 for t in token_lists])


def _real_mask(batch: torch.Tensor, last: torch.Tensor) -> torch.Tensor:
    return torch.arange(batch.shape[1])[None, :] <= last[:, None]  # [B, T]


@dataclass
class Means:
    z: torch.Tensor        # [n_layers, n_heads, d_head] mean head output before W_O
    post: torch.Tensor     # [n_layers, d_mlp] mean MLP neuron activation
    block: torch.Tensor    # [n_layers, d_model] mean of what each layer adds to the residual stream


def means(model, batches: list[tuple[torch.Tensor, torch.Tensor]]) -> Means:
    """Average outputs over the real (unpadded) positions of the given batches."""
    nL = model.cfg.n_layers
    sums: dict[str, torch.Tensor] = {}
    count = 0
    names = ([f"blocks.{L}.attn.hook_z" for L in range(nL)] + [f"blocks.{L}.mlp.hook_post" for L in range(nL)] +
             [f"blocks.{L}.hook_resid_pre" for L in range(nL)] + [f"blocks.{L}.hook_resid_post" for L in range(nL)])
    with torch.no_grad():
        for toks, last in batches:
            mask = _real_mask(toks, last)
            _, cache = model.run_with_cache(toks, names_filter=lambda n: n in names)
            for n in names:
                x = cache[n][mask]  # [N, ...]
                sums[n] = sums.get(n, 0) + x.sum(0)
            count += int(mask.sum())
    z = torch.stack([sums[f"blocks.{L}.attn.hook_z"] for L in range(nL)]) / count
    post = torch.stack([sums[f"blocks.{L}.mlp.hook_post"] for L in range(nL)]) / count
    block = torch.stack([sums[f"blocks.{L}.hook_resid_post"] - sums[f"blocks.{L}.hook_resid_pre"]
                         for L in range(nL)]) / count
    return Means(z, post, block)


def scores(model, batches: list[tuple[torch.Tensor, torch.Tensor]], metric, ref: Means) -> dict[str, torch.Tensor]:
    """Per-prompt estimated effect on `metric` of replacing each part with its mean.

    `metric(logits, toks, last)` must return one value per row of the batch (rows must not interact, which holds for
    separate sequences). Returns {"head": [P, nL, nH], "neuron": [P, nL, d_mlp], "layer": [P, nL]} where P is the total
    number of rows; values are signed: positive means the part, compared with its average, raised the metric."""
    nL = model.cfg.n_layers
    zn = [f"blocks.{L}.attn.hook_z" for L in range(nL)]
    pn = [f"blocks.{L}.mlp.hook_post" for L in range(nL)]
    rpre = [f"blocks.{L}.hook_resid_pre" for L in range(nL)]
    rpost = [f"blocks.{L}.hook_resid_post" for L in range(nL)]
    out = {"head": [], "neuron": [], "layer": []}
    for toks, last in batches:
        acts, grads = {}, {}

        def keep(x, hook):
            acts[hook.name] = x.detach()

        def keep_g(g, hook):
            grads[hook.name] = g.detach()

        model.reset_hooks()
        for n in zn + pn + rpre + rpost:
            model.add_hook(n, keep, dir="fwd")
        for n in zn + pn + rpost:
            model.add_hook(n, keep_g, dir="bwd")
        try:
            with torch.enable_grad():
                m = metric(model(toks), toks, last)
                model.zero_grad(set_to_none=True)
                m.sum().backward()
        finally:
            model.reset_hooks()
        mask = _real_mask(toks, last).float()
        head = torch.stack([((acts[zn[L]] - ref.z[L]) * grads[zn[L]]).sum(-1) for L in range(nL)], 1)  # [B,nL,T,nH]
        out["head"].append((head * mask[:, None, :, None]).sum(2))
        neur = torch.stack([(acts[pn[L]] - ref.post[L]) * grads[pn[L]] for L in range(nL)], 1)        # [B,nL,T,dm]
        out["neuron"].append((neur * mask[:, None, :, None]).sum(2))
        lay = torch.stack([((acts[rpost[L]] - acts[rpre[L]] - ref.block[L]) * grads[rpost[L]]).sum(-1)
                           for L in range(nL)], 1)                                                     # [B,nL,T]
        out["layer"].append((lay * mask[:, None, :]).sum(2))
    model.zero_grad(set_to_none=True)
    return {k: torch.cat(v) for k, v in out.items()}


@dataclass
class Plan:
    """What to keep. Missing entries keep everything."""
    heads: dict[int, list[int]] = field(default_factory=dict)     # layer -> kept head indices
    neurons: dict[int, list[int]] = field(default_factory=dict)   # layer -> kept neuron indices
    skip: list[int] = field(default_factory=list)                 # layers replaced by their mean output
    exit_layer: int | None = None                                 # run only this many layers, then read out


class Pruned:
    """A GPT-2 style TransformerLens model's weights, with parts removed for real."""

    def __init__(self, model, plan: Plan | None = None, ref: Means | None = None):
        cfg = model.cfg
        self.cfg, self.plan = cfg, plan or Plan()
        if (self.plan.heads or self.plan.neurons or self.plan.skip) and ref is None:
            raise ValueError("removing parts needs the reference means")
        if cfg.positional_embedding_type != "standard" or cfg.attn_only:
            raise ValueError("only standard GPT-2 style blocks are supported")
        g = lambda t: t.detach().clone()  # noqa: E731
        self.W_E, self.W_pos = g(model.W_E), g(model.W_pos)
        self.W_U, self.b_U = g(model.W_U), g(model.b_U)
        self.ln_final = self._ln(model.ln_final)
        n_run = cfg.n_layers if self.plan.exit_layer is None else self.plan.exit_layer
        self.layers = []
        for L in range(n_run):
            b = model.blocks[L]
            if L in self.plan.skip:
                self.layers.append({"skip": g(ref.block[L])})
                continue
            hk = self.plan.heads.get(L, list(range(cfg.n_heads)))
            hr = [h for h in range(cfg.n_heads) if h not in set(hk)]
            nk = self.plan.neurons.get(L, list(range(cfg.d_mlp)))
            nr = [n for n in range(cfg.d_mlp) if n not in set(nk)]
            a, m = b.attn, b.mlp
            b_O = g(a.b_O)
            if hr:
                b_O = b_O + torch.einsum("hd,hdm->m", ref.z[L, hr], a.W_O[hr].detach())
            b_out = g(m.b_out)
            if nr:
                b_out = b_out + ref.post[L, nr] @ m.W_out[nr].detach()
            hk_t, nk_t = torch.tensor(hk, dtype=torch.long), torch.tensor(nk, dtype=torch.long)
            self.layers.append({
                "ln1": self._ln(b.ln1), "ln2": self._ln(b.ln2),
                "W_Q": g(a.W_Q[hk_t]), "b_Q": g(a.b_Q[hk_t]), "W_K": g(a.W_K[hk_t]), "b_K": g(a.b_K[hk_t]),
                "W_V": g(a.W_V[hk_t]), "b_V": g(a.b_V[hk_t]), "W_O": g(a.W_O[hk_t]), "b_O": b_O,
                "W_in": g(m.W_in[:, nk_t]), "b_in": g(m.b_in[nk_t]), "W_out": g(m.W_out[nk_t]), "b_out": b_out,
            })
        act = cfg.act_fn
        if act == "gelu_new":
            self.act = lambda x: 0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x.pow(3))))
        elif act == "gelu":
            self.act = F.gelu
        elif act == "relu":
            self.act = F.relu
        else:
            raise ValueError(f"unsupported act_fn {act}")

    @staticmethod
    def _ln(mod):
        w = getattr(mod, "w", None)
        return (w.detach().clone() if w is not None else None,
                mod.b.detach().clone() if getattr(mod, "b", None) is not None else None, mod.eps)

    @staticmethod
    def _norm(x, ln):
        w, b, eps = ln
        x = x - x.mean(-1, keepdim=True)
        x = x / (x.pow(2).mean(-1, keepdim=True) + eps).sqrt()
        if w is not None:
            x = x * w + b
        return x

    def params(self) -> int:
        """Weights actually used in the forward pass (embeddings and unembedding included)."""
        n = self.W_E.numel() + self.W_pos.numel() + self.W_U.numel() + self.b_U.numel()
        for ly in self.layers:
            n += sum(v.numel() for k, v in ly.items() if isinstance(v, torch.Tensor))
            n += sum(t.numel() for k in ("ln1", "ln2") if k in ly for t in ly[k][:2] if t is not None)
        return n

    @torch.no_grad()
    def __call__(self, toks: torch.Tensor, steer=None) -> torch.Tensor:
        """Logits [B, T, vocab]. `steer(layer, resid)` may return a changed residual stream before each layer."""
        B, T = toks.shape
        x = self.W_E[toks] + self.W_pos[:T]
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)
        scale = math.sqrt(self.cfg.d_head)
        for L, ly in enumerate(self.layers):
            if steer is not None:
                x = steer(L, x)
            if "skip" in ly:
                x = x + ly["skip"]
                continue
            h = self._norm(x, ly["ln1"])
            if ly["W_Q"].shape[0]:
                q = torch.einsum("btm,hmd->bhtd", h, ly["W_Q"]) + ly["b_Q"][None, :, None]
                k = torch.einsum("btm,hmd->bhtd", h, ly["W_K"]) + ly["b_K"][None, :, None]
                v = torch.einsum("btm,hmd->bhtd", h, ly["W_V"]) + ly["b_V"][None, :, None]
                att = (q @ k.transpose(-1, -2)) / scale
                att = att.masked_fill(mask, float("-inf")).softmax(-1)
                z = att @ v                                              # [B, H, T, d_head]
                x = x + torch.einsum("bhtd,hdm->btm", z, ly["W_O"]) + ly["b_O"]
            else:
                x = x + ly["b_O"]
            h = self._norm(x, ly["ln2"])
            if ly["W_in"].shape[1]:
                x = x + self.act(h @ ly["W_in"] + ly["b_in"]) @ ly["W_out"] + ly["b_out"]
            else:
                x = x + ly["b_out"]
        return self._norm(x, self.ln_final) @ self.W_U + self.b_U

    def latency_ms(self, toks: torch.Tensor, reps: int = 10, warmup: int = 2) -> float:
        """Median wall-clock time of one forward pass, in milliseconds."""
        for _ in range(warmup):
            self(toks)
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            self(toks)
            ts.append((time.perf_counter() - t0) * 1000)
        return sorted(ts)[len(ts) // 2]


def keep_plan(model, kind: str, removed: list[tuple[int, int]] | list[int]) -> Plan:
    """A Plan that removes the given (layer, index) heads or neurons, or the given layers (kind "layer")."""
    cfg = model.cfg
    if kind == "layer":
        return Plan(skip=sorted(set(int(L) for L in removed)))
    n = cfg.n_heads if kind == "head" else cfg.d_mlp
    gone: dict[int, set[int]] = {}
    for L, i in removed:
        gone.setdefault(int(L), set()).add(int(i))
    keep = {L: [i for i in range(n) if i not in s] for L, s in gone.items()}
    return Plan(heads=keep) if kind == "head" else Plan(neurons=keep)

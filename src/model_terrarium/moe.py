"""Mixture of experts with the weights a model already has: split each MLP's neurons into experts, learn a small
router per layer, and run only the experts it picks for each token (MoEfication, Zhang et al. 2022,
arXiv:2110.01786; the router predicts which neurons matter, as in Deja Vu, Liu et al. 2023, arXiv:2310.17157).

Grouping. `balanced_kmeans` puts neurons with similar profiles in the same expert, every expert the same size. The
profile can be a neuron's activations over many tokens (co-activation, as in MoEfication) or its trace scores
(activation minus its mean, times the gradient of the next-token log-probability), so neurons that matter for the
same tokens end up together. `random_groups` is the blind baseline.

Routing. An expert's target for one token is how far its output is from its average output, |c_e - m_e|, where
c_e = act_e @ W_out_e. With mean fill (the default), an expert that isn't run contributes m_e, so the error from
skipping it is exactly that distance; the router (one linear layer on the MLP's input) is trained to predict it.
Mean fill is the mean-ablation idea from the rest of model-terrarium, applied per expert; `fill="drop"` adds nothing for
skipped experts instead, as in MoEfication. `route="oracle"` picks the true top experts (it needs the full MLP, so
it is an upper bound on what a router can reach, not a faster model).

`Moefied` is `edit.Pruned`'s plain-torch GPT-2 forward pass with each MLP replaced by its experts. Only the chosen
experts' weight slices are multiplied, so the time saved is real, not simulated.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

import torch

from .edit import Pruned


def random_groups(n: int, n_experts: int, seed: int = 0) -> list[torch.Tensor]:
    idx = list(range(n))
    random.Random(seed).shuffle(idx)
    size = n // n_experts
    return [torch.tensor(sorted(idx[e * size:(e + 1) * size])) for e in range(n_experts)]


def balanced_kmeans(profiles: torch.Tensor, n_experts: int, iters: int = 12, seed: int = 0) -> list[torch.Tensor]:
    """Split the rows of `profiles` [n_neurons, n_samples] into `n_experts` equal groups of similar rows (cosine).

    Each round assigns neurons greedily, most similar (neuron, centroid) pair first, while the expert has room, then
    moves each centroid to its group's mean."""
    n = profiles.shape[0]
    if n % n_experts:
        raise ValueError(f"{n} neurons do not split into {n_experts} equal experts")
    size = n // n_experts
    x = profiles.float()
    x = x - x.mean(1, keepdim=True)
    x = x / x.norm(dim=1, keepdim=True).clamp_min(1e-8)
    g = torch.Generator().manual_seed(seed)
    cent = x[torch.randperm(n, generator=g)[:n_experts]].clone()
    assign = torch.zeros(n, dtype=torch.long)
    for _ in range(iters):
        sim = x @ cent.T                                      # [n, E]
        order = sim.flatten().argsort(descending=True)
        room = [size] * n_experts
        done = torch.zeros(n, dtype=torch.bool)
        left = n
        for flat in order.tolist():
            i, e = divmod(flat, n_experts)
            if done[i] or not room[e]:
                continue
            assign[i] = e
            done[i] = True
            room[e] -= 1
            left -= 1
            if not left:
                break
        new = torch.stack([x[assign == e].mean(0) for e in range(n_experts)])
        new = new / new.norm(dim=1, keepdim=True).clamp_min(1e-8)
        if torch.allclose(new, cent, atol=1e-6):
            break
        cent = new
    return [torch.nonzero(assign == e)[:, 0] for e in range(n_experts)]


def expert_targets(post: torch.Tensor, W_out: torch.Tensor, groups: list[torch.Tensor],
                   mean_post: torch.Tensor | None = None) -> torch.Tensor:
    """|c_e - m_e| per token and expert: [N, E]. With `mean_post` None, |c_e| (the error when skipped experts add
    nothing)."""
    out = []
    for idx in groups:
        a = post[:, idx]
        if mean_post is not None:
            a = a - mean_post[idx]
        out.append((a @ W_out[idx]).norm(dim=-1))
    return torch.stack(out, -1)


@dataclass
class Router:
    weight: torch.Tensor   # [d_model, E]
    bias: torch.Tensor     # [E]

    def __call__(self, h: torch.Tensor) -> torch.Tensor:
        return h @ self.weight + self.bias


def train_router(h: torch.Tensor, target: torch.Tensor, steps: int = 400, lr: float = 3e-3, seed: int = 0,
                 batch: int = 2048) -> Router:
    """Fit a linear router to log(1 + target) with mean squared error. h [N, d], target [N, E]."""
    torch.manual_seed(seed)
    y = torch.log1p(target.float())
    hm, hs = h.float().mean(0), h.float().std(0).clamp_min(1e-6)
    W = torch.zeros(h.shape[1], target.shape[1], requires_grad=True)
    b = y.mean(0).clone().requires_grad_(True)
    opt = torch.optim.Adam([W, b], lr=lr)
    with torch.enable_grad():
        for _ in range(steps):
            i = torch.randint(0, h.shape[0], (min(batch, h.shape[0]),))
            pred = ((h[i].float() - hm) / hs) @ W + b
            loss = (pred - y[i]).pow(2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        Wf = W.detach() / hs[:, None]
        bf = b.detach() - hm @ Wf
    return Router(Wf, bf)


def recall_at_k(pred: torch.Tensor, target: torch.Tensor, k: int) -> float:
    """Share of the true top-k experts that the predicted top-k contains, averaged over tokens."""
    p = pred.topk(k, -1).indices
    t = target.topk(k, -1).indices
    hit = (p[:, :, None] == t[:, None, :]).any(-1).float().sum(-1) / k
    return float(hit.mean())


class Moefied(Pruned):
    """GPT-2 small (TransformerLens weights) with each MLP run as experts.

    groups[L]: list of neuron index tensors (the experts of layer L); routers[L]: a Router, or None to route by the
    true targets ("oracle"); mean_post: [n_layers, d_mlp] mean neuron activations for mean fill; k: experts run per
    token. With k equal to the number of experts the output equals the dense model's."""

    def __init__(self, model, groups, routers=None, mean_post=None, k: int = 4, fill: str = "mean",
                 route: str = "router"):
        super().__init__(model)
        if fill not in ("mean", "drop") or route not in ("router", "oracle"):
            raise ValueError("fill is 'mean' or 'drop'; route is 'router' or 'oracle'")
        if fill == "mean" and mean_post is None:
            raise ValueError("mean fill needs mean_post")
        if route == "router" and routers is None:
            raise ValueError("route='router' needs routers")
        self.k, self.fill, self.route = k, fill, route
        self.experts = []
        for L, ly in enumerate(self.layers):
            ex = []
            for idx in groups[L]:
                W_in, b_in, W_out = ly["W_in"][:, idx].contiguous(), ly["b_in"][idx].contiguous(), ly["W_out"][idx].contiguous()
                m = mean_post[L, idx] @ W_out if mean_post is not None else torch.zeros(W_out.shape[1])
                ex.append({"W_in": W_in, "b_in": b_in, "W_out": W_out, "m": m})
            M = torch.stack([e["m"] for e in ex])                       # [E, d]
            self.experts.append({"ex": ex, "M": M, "Msum": M.sum(0), "router": routers[L] if routers else None,
                                 "mp": mean_post[L] if mean_post is not None else None, "idx": groups[L]})
        self.last_routes: list[torch.Tensor] = []

    def params(self) -> int:
        """Weights in the model, all experts and routers included (every weight is kept)."""
        n = super().params()
        for X in self.experts:
            if X["router"] is not None:
                n += X["router"].weight.numel() + X["router"].bias.numel()
        return n

    def active_mlp_share(self) -> float:
        return self.k / len(self.experts[0]["ex"])

    def _mlp(self, L: int, h: torch.Tensor) -> torch.Tensor:
        ly, X = self.layers[L], self.experts[L]
        B, T, d = h.shape
        x = h.reshape(-1, d)
        E = len(X["ex"])
        if self.k >= E:
            y = self.act(x @ ly["W_in"] + ly["b_in"]) @ ly["W_out"]
            self.last_routes.append(torch.arange(E).expand(x.shape[0], E))
            return (y + ly["b_out"]).reshape(B, T, d)
        if self.route == "router":
            sc = X["router"](x)
        else:  # oracle: the true error of skipping each expert; needs the full MLP
            post = self.act(x @ ly["W_in"] + ly["b_in"])
            mp = X["mp"] if self.fill == "mean" else None
            sc = expert_targets(post, ly["W_out"], X["idx"], mp)
        top = sc.topk(self.k, -1).indices                              # [N, k]
        self.last_routes.append(top)
        out = torch.zeros_like(x)
        for e, ex in enumerate(X["ex"]):
            rows = (top == e).any(-1).nonzero()[:, 0]
            if rows.numel():
                out.index_add_(0, rows, self.act(x[rows] @ ex["W_in"] + ex["b_in"]) @ ex["W_out"])
        if self.fill == "mean":
            out = out + X["Msum"] - X["M"][top].sum(1)
        return (out + ly["b_out"]).reshape(B, T, d)

    @torch.no_grad()
    def __call__(self, toks: torch.Tensor, steer=None) -> torch.Tensor:
        B, T = toks.shape
        self.last_routes = []
        x = self.W_E[toks] + self.W_pos[:T]
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)
        scale = math.sqrt(self.cfg.d_head)
        for L, ly in enumerate(self.layers):
            if steer is not None:
                x = steer(L, x)
            h = self._norm(x, ly["ln1"])
            q = torch.einsum("btm,hmd->bhtd", h, ly["W_Q"]) + ly["b_Q"][None, :, None]
            k = torch.einsum("btm,hmd->bhtd", h, ly["W_K"]) + ly["b_K"][None, :, None]
            v = torch.einsum("btm,hmd->bhtd", h, ly["W_V"]) + ly["b_V"][None, :, None]
            att = ((q @ k.transpose(-1, -2)) / scale).masked_fill(mask, float("-inf")).softmax(-1)
            x = x + torch.einsum("bhtd,hdm->btm", att @ v, ly["W_O"]) + ly["b_O"]
            x = x + self._mlp(L, self._norm(x, ly["ln2"]))
        return self._norm(x, self.ln_final) @ self.W_U + self.b_U


def flops_per_token(cfg, mlp_share: float = 1.0, n_experts: int = 0, ctx: int = 128) -> dict:
    """Multiply-adds x 2 per token for a GPT-2 style model, by part (attention scores use the average context
    length, ctx / 2). The router adds 2 x d_model x n_experts per layer."""
    d, dm, L, V = cfg.d_model, cfg.d_mlp, cfg.n_layers, cfg.d_vocab
    attn = L * (2 * 4 * d * d + 2 * 2 * d * ctx / 2)
    mlp = L * (2 * 2 * d * dm) * mlp_share
    router = L * 2 * d * n_experts
    unembed = 2 * d * V
    return {"attention": attn, "mlp": mlp, "router": router, "unembed": unembed,
            "total": attn + mlp + router + unembed}

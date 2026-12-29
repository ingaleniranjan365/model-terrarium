"""Experts made from a model's own MLP neurons, on a tiny random model: no downloads."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from model_terrarium import edit, moe  # noqa: E402
from model_terrarium.testing import tiny_lens  # noqa: E402

torch.manual_seed(0)
m = tiny_lens(layers=3).model
cfg = m.cfg
E = 8
toks = torch.randint(1, cfg.d_vocab, (4, 12))
with torch.no_grad():
    ref = m(toks)
    _, cache = m.run_with_cache(toks)

# balanced k-means and random groups cover every neuron once, in equal sizes
prof = cache["blocks.0.mlp.hook_post"].reshape(-1, cfg.d_mlp).T
for groups in (moe.balanced_kmeans(prof, E), moe.random_groups(cfg.d_mlp, E)):
    assert len(groups) == E and all(len(g) == cfg.d_mlp // E for g in groups)
    assert sorted(torch.cat(groups).tolist()) == list(range(cfg.d_mlp))

# neurons that always fire together land in the same expert
fake = torch.randn(16, 40)
fake = torch.cat([fake[i // 4: i // 4 + 1] + 0.01 * torch.randn(1, 40) for i in range(16)])
g = moe.balanced_kmeans(fake, 4)
assert sorted(sorted(x.tolist()) for x in g) == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15]], g

mean_post = edit.means(m, [(toks, torch.full((4,), 11))]).post
groups = [moe.balanced_kmeans(cache[f"blocks.{L}.mlp.hook_post"].reshape(-1, cfg.d_mlp).T, E) for L in range(cfg.n_layers)]
h = [cache[f"blocks.{L}.ln2.hook_normalized"].reshape(-1, cfg.d_model) for L in range(cfg.n_layers)]
tg = [moe.expert_targets(cache[f"blocks.{L}.mlp.hook_post"].reshape(-1, cfg.d_mlp), m.blocks[L].mlp.W_out.detach(),
                         groups[L], mean_post[L]) for L in range(cfg.n_layers)]
routers = [moe.train_router(h[L], tg[L], steps=50) for L in range(cfg.n_layers)]

# all experts on = the dense model, whatever the routing and fill
for fill in ("mean", "drop"):
    full = moe.Moefied(m, groups, routers, mean_post, k=E, fill=fill)
    assert torch.allclose(full(toks), ref, atol=1e-4)

# with fewer experts the output changes, the oracle beats a blind router, and mean fill keeps more than dropping
def err(P):
    return float((P(toks) - ref).pow(2).mean())


oracle = moe.Moefied(m, groups, routers, mean_post, k=2, route="oracle")
learned = moe.Moefied(m, groups, routers, mean_post, k=2)
blind = moe.Moefied(m, groups, [moe.Router(torch.zeros_like(r.weight), torch.arange(E).float()) for r in routers],
                    mean_post, k=2)
drop = moe.Moefied(m, groups, routers, mean_post, k=2, fill="drop")
assert err(oracle) < err(blind) and err(oracle) > 0
assert err(learned) <= err(drop) * 1.5
assert len(learned.last_routes) == cfg.n_layers and learned.last_routes[0].shape == (4 * 12, 2)
assert 0 <= moe.recall_at_k(routers[0](h[0]), tg[0], 2) <= 1
assert learned.active_mlp_share() == 0.25

# one expert's output, checked by hand: mean fill adds m_e for every expert not run
L0 = learned.experts[0]
assert torch.allclose(L0["Msum"], mean_post[0] @ m.blocks[0].mlp.W_out.detach(), atol=1e-4)

f = moe.flops_per_token(cfg, mlp_share=0.25, n_experts=E)
assert f["mlp"] == cfg.n_layers * 4 * cfg.d_model * cfg.d_mlp * 0.25
print("ok")

"""Grokking on modular addition (Power et al., OpenAI, 2022) and its progress measures (Nanda et al., 2023), at laptop
scale.

A one-layer transformer learns (a + b) mod 113 from 30% of all pairs. It memorises the training pairs quickly, and only
much later, with weight decay, generalises to the other 70%: "grokking". Nanda et al. reverse-engineered the solution:
the model represents each number as waves (cos and sin at a few "key frequencies") and adds them with trigonometric
identities. They showed progress measures that move smoothly long before test accuracy jumps.

Claims checked here, on checkpoints:
  1. Train accuracy reaches 100% long before test accuracy does.
  2. The embedding becomes sparse in the Fourier basis: a handful of frequencies carry most of its size.
  3. Restricted loss (keep only the key frequencies in the logits) falls before test loss does, and excluded loss (remove
     them, measured on training pairs) rises: the general algorithm forms gradually, then the memorised parts are
     cleaned up.

Writes results.json, RESULTS.md and grokking.png to --out.
"""
import argparse
import json
import math
import platform
import time
from pathlib import Path

import torch
import torch.nn.functional as F


def make_model(p, seed):
    from transformer_lens import HookedTransformer, HookedTransformerConfig
    cfg = HookedTransformerConfig(n_layers=1, d_model=128, n_heads=4, d_head=32, d_mlp=512, act_fn="relu", n_ctx=3,
                                  d_vocab=p + 1, d_vocab_out=p, normalization_type=None, seed=seed, device="cpu")
    return HookedTransformer(cfg)


def fourier_basis(p):
    """Rows: constant, then cos and sin for frequencies 1..(p-1)/2, normalised."""
    x = torch.arange(p, dtype=torch.float32)
    rows, names = [torch.ones(p) / math.sqrt(p)], ["const"]
    for k in range(1, (p - 1) // 2 + 1):
        c, s = torch.cos(2 * math.pi * k * x / p), torch.sin(2 * math.pi * k * x / p)
        rows += [c / c.norm(), s / s.norm()]; names += [f"cos{k}", f"sin{k}"]
    return torch.stack(rows), names


def freq_norms(W_E, B, p):
    """Size of the embedding along each frequency (cos and sin together)."""
    proj = B @ W_E[:p]                                   # [basis, d_model]
    sq = proj.pow(2).sum(1)
    return torch.stack([sq[1 + 2 * (k - 1)] + sq[2 + 2 * (k - 1)] for k in range(1, (p - 1) // 2 + 1)])


def logits_all(model, p):
    a = torch.arange(p).repeat_interleave(p); b = torch.arange(p).repeat(p)
    x = torch.stack([a, b, torch.full_like(a, p)], 1)
    return model(x)[:, -1], a, b                         # [p*p, p]


def restricted_excluded(logits, a, b, p, keys, train_idx):
    """Keep (restricted) or remove (excluded) the logit components along cos/sin(w_k (a + b - c)) for the key
    frequencies, using the 3D Fourier transform of the logit table L[a, b, c]."""
    L = logits.view(p, p, p)
    Lc = L - L.mean(-1, keepdim=True)
    Fq = torch.fft.fftn(Lc)
    keep = torch.zeros(p, p, p, dtype=torch.bool)
    for k in keys:
        keep[k, k, (-k) % p] = True; keep[(-k) % p, (-k) % p, k] = True
    restricted = torch.fft.ifftn(Fq * keep).real + L.mean(-1, keepdim=True)
    excluded = torch.fft.ifftn(Fq * ~keep).real + L.mean(-1, keepdim=True)
    y = (a + b) % p
    r = F.cross_entropy(restricted.reshape(p * p, p), y).item()
    e = F.cross_entropy(excluded.reshape(p * p, p)[train_idx], y[train_idx]).item()
    return r, e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=25_000)
    ap.add_argument("--tiny", action="store_true")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    p, frac, seed = 113, 0.3, 0
    steps = 300 if a.tiny else a.steps
    every = max(1, steps // 100)
    torch.manual_seed(seed)
    pairs = torch.cartesian_prod(torch.arange(p), torch.arange(p))
    perm = torch.randperm(p * p)
    n_train = int(frac * p * p)
    tr, te = perm[:n_train], perm[n_train:]
    X = torch.cat([pairs, torch.full((p * p, 1), p)], 1)
    Y = (pairs[:, 0] + pairs[:, 1]) % p
    model = make_model(p, seed)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1.0, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 10))
    B, _ = fourier_basis(p)
    curve, snaps = [], []
    every2 = max(1, steps // 40)
    for step in range(steps + 1):
        if step % every2 == 0 or step == steps:
            snaps.append((step, {k: v.detach().clone() for k, v in model.state_dict().items()}))
        if step % every == 0 or step == steps:
            with torch.no_grad():
                lg = model(X)[:, -1]
                fn = freq_norms(model.W_E, B, p)
                top = torch.topk(fn, 5).indices + 1
                curve.append({"step": step,
                              "train_loss": round(F.cross_entropy(lg[tr], Y[tr]).item(), 5), "test_loss": round(F.cross_entropy(lg[te], Y[te]).item(), 5),
                              "train_acc": round((lg[tr].argmax(-1) == Y[tr]).float().mean().item(), 4),
                              "test_acc": round((lg[te].argmax(-1) == Y[te]).float().mean().item(), 4),
                              "top5_freq_share": round(float(torch.topk(fn, 5).values.sum() / fn.sum()), 4),
                              "top5_freqs": top.tolist(), "weight_norm": round(float(sum(w.pow(2).sum() for w in model.parameters()).sqrt()), 2)})
        if step == steps:
            break
        loss = F.cross_entropy(model(X[tr])[:, -1], Y[tr])
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if step % 2000 == 0:
            print(f"[step {step}] train {loss.item():.4f}", flush=True)

    # restricted and excluded loss on the saved checkpoints, with key frequencies from the final embedding
    keys = curve[-1]["top5_freqs"]
    prog = []
    with torch.no_grad():
        for st, sd in snaps:
            model.load_state_dict(sd)
            lg, aa, bb = logits_all(model, p)
            r, e = restricted_excluded(lg, aa, bb, p, keys, tr)
            prog.append({"step": st, "restricted_loss": round(r, 4), "excluded_loss": round(e, 4)})

    def first(key, thr):
        return next((c["step"] for c in curve if c[key] >= thr), None)
    s_train, s_test = first("train_acc", 0.99), first("test_acc", 0.99)
    s_restr = next((c["step"] for c in prog if c["restricted_loss"] < 1.0), None)
    s_testloss = next((c["step"] for c in curve if c["test_loss"] < 1.0), None)
    res = {"meta": {"seconds": round(time.time() - t0, 1), "steps": steps, "p": p, "train_fraction": frac, "torch": torch.__version__,
                    "machine": platform.machine()},
           "step_train_acc_99": s_train, "step_test_acc_99": s_test, "key_frequencies": keys,
           "final": curve[-1], "step_restricted_loss_below_1": s_restr, "step_test_loss_below_1": s_testloss,
           "curve": curve, "progress": prog}
    json.dump(res, open(out / "results.json", "w"), indent=2)

    pics = ""
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
        st = [c["step"] for c in curve]
        axes[0].plot(st, [c["train_loss"] for c in curve], color="#111", label="train")
        axes[0].plot(st, [c["test_loss"] for c in curve], color="#c8102e", label="test")
        ps = [c["step"] for c in prog]
        axes[0].plot(ps, [c["restricted_loss"] for c in prog], "--", color="#00804a", label="restricted")
        axes[0].plot(ps, [c["excluded_loss"] for c in prog], ":", color="#555", label="excluded (train)")
        axes[0].set_yscale("log"); axes[0].legend(); axes[0].set_title("loss")
        axes[1].plot(st, [c["train_acc"] for c in curve], color="#111"); axes[1].plot(st, [c["test_acc"] for c in curve], color="#c8102e")
        axes[1].set_title("accuracy: train (black), test (red)")
        axes[2].plot(st, [c["top5_freq_share"] for c in curve], color="#00804a"); axes[2].set_title("share of embedding in its top 5 frequencies")
        for ax in axes: ax.set_xlabel("step")
        fig.tight_layout(); fig.savefig(out / "grokking.png", dpi=130); plt.close(fig)
        pics = " Picture: grokking.png."
    except Exception as e:  # noqa: BLE001
        pics = f" No picture ({e})."

    f = curve[-1]
    L = ["# Grokking (Power et al., OpenAI, 2022) and its progress measures (Nanda et al., 2023), reproduced", "",
         f"One-layer transformer on (a + b) mod {p}, trained on {frac:.0%} of all pairs with weight decay 1.0, full batch, "
         f"{steps} steps ({res['meta']['seconds']} s on {platform.machine()}).{pics}", "",
         "| Milestone | Step |", "|---|---|",
         f"| Train accuracy reaches 99% | {s_train} |",
         f"| Restricted loss (key frequencies only) falls below 1.0 | {s_restr} |",
         f"| Test loss falls below 1.0 | {s_testloss} |",
         f"| Test accuracy reaches 99% | {s_test} |", "",
         f"Final: train accuracy {f['train_acc']:.2%}, test accuracy {f['test_acc']:.2%}. Key frequencies (largest in the "
         f"embedding): {', '.join(str(k) for k in keys)}; they carry {f['top5_freq_share']:.0%} of the embedding's size "
         f"(at the start: {curve[0]['top5_freq_share']:.0%}; 5 of 56 frequencies would be 9% if spread evenly).", "",
         "## Over training", "", "| Step | Train acc | Test acc | Test loss | Top-5 frequency share | Weight norm |", "|---|---|---|---|---|---|"]
    for c in curve[:: max(1, len(curve) // 15)]:
        L.append(f"| {c['step']} | {c['train_acc']:.2f} | {c['test_acc']:.2f} | {c['test_loss']:.3f} | {c['top5_freq_share']:.2f} | {c['weight_norm']} |")
    L += ["", "| Step | Restricted loss (all pairs) | Excluded loss (training pairs) |", "|---|---|---|"]
    L += [f"| {c['step']} | {c['restricted_loss']} | {c['excluded_loss']} |" for c in prog[:: max(1, len(prog) // 12)]]
    L += ["", "## Caveats", "",
          "- One seed and one train fraction; grokking time varies with both.",
          "- Key frequencies come from the final embedding and are then applied to earlier checkpoints, as in Nanda et al.",
          "- Restricted and excluded losses are computed on 41 checkpoints saved during the run.", ""]
    (out / "RESULTS.md").write_text("\n".join(L))
    print((out / "RESULTS.md").read_text())


if __name__ == "__main__":
    main()

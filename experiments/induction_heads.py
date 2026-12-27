"""Induction heads form in a phase change (Olsson et al., Anthropic, 2022), reproduced at laptop scale.

A 2-layer attention-only transformer is trained from scratch on sequences of random tokens in which one earlier
stretch of 12 to 24 tokens is copied to a later place. Where and how long the copy is changes from sequence to
sequence, so the model can't copy by position. Outside the copy nothing is predictable; inside it, the only way to
lower the loss is copying: attend to the token after the previous occurrence of the current token and predict it. That
needs two heads working together (a previous-token head in layer 0, an induction head in layer 1), so it can only
appear once both exist.

The paper's claims checked here, on checkpoints saved during training:
  1. In-context learning appears suddenly: the second-half loss drops sharply in a short window of training.
  2. Induction heads (a layer-1 head attending from each repeated token to the token after its earlier copy) appear in
     the same window, together with a previous-token head in layer 0.
  3. They're causal: switching off the induction head removes most of the second-half improvement, more than
     switching off any other single head.

Writes results.json, RESULTS.md and induction.png to --out.
"""
import argparse
import json
import platform
import time
from pathlib import Path

import torch
import torch.nn.functional as F


def make_model(vocab, ctx, seed):
    from transformer_lens import HookedTransformer, HookedTransformerConfig
    cfg = HookedTransformerConfig(n_layers=2, d_model=64, n_heads=4, d_head=16, n_ctx=ctx, d_vocab=vocab, attn_only=True,
                                  normalization_type="LN", positional_embedding_type="standard", seed=seed, device="cpu")
    return HookedTransformer(cfg)


def bigram_table(vocab, gen, branch=4):
    """Each token can be followed by `branch` tokens, with random weights: learnable statistics."""
    nxt = torch.stack([torch.randperm(vocab, generator=gen)[:branch] for _ in range(vocab)])
    w = torch.rand(vocab, branch, generator=gen) + 0.2
    return nxt, w / w.sum(1, keepdim=True)


def sample(nxt, probs, n, ctx, gen):
    """Bigram sequences with one stretch copied later. Returns tokens and a mask of predictable copied positions."""
    vocab = nxt.shape[0]
    if probs is None:                      # uniform random tokens
        x = torch.randint(0, vocab, (n, ctx), generator=gen)
    else:                                  # a bigram model
        x = torch.empty(n, ctx, dtype=torch.long)
        x[:, 0] = torch.randint(0, vocab, (n,), generator=gen)
        for t in range(1, ctx):
            choice = torch.multinomial(probs[x[:, t - 1]], 1, generator=gen).squeeze(1)
            x[:, t] = nxt[x[:, t - 1], choice]
    mask = torch.zeros(n, ctx - 1, dtype=torch.bool)    # mask[b, t]: target x[b, t+1] is inside a copy (after its first token)
    for b in range(n):
        ln = int(torch.randint(12, 25, (1,), generator=gen))
        q = int(torch.randint(0, ctx - 2 * ln - 4 + 1, (1,), generator=gen))
        p = int(torch.randint(q + ln + 4, ctx - ln + 1, (1,), generator=gen))
        x[b, p:p + ln] = x[b, q:q + ln]
        mask[b, p:p + ln - 1] = True
    return x, mask


def per_pos_loss(model, x):
    logits = model(x)
    return F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1), reduction="none").view(x.shape[0], -1)


def head_scores(model, rnds):
    """On random tokens repeated once (several lengths h): induction score = attention from position i in the repeat to
    i - h + 1 (the token after the earlier copy); previous-token score = attention to i - 1."""
    nl, nh = model.cfg.n_layers, model.cfg.n_heads
    ind, prev = torch.zeros(nl, nh), torch.zeros(nl, nh)
    for x in rnds:
        h = x.shape[1] // 2
        _, cache = model.run_with_cache(x, names_filter=lambda n: n.endswith("pattern"))
        i, j = torch.arange(h, 2 * h - 1), torch.arange(1, 2 * h)
        for L in range(nl):
            p = cache[f"blocks.{L}.attn.hook_pattern"]          # [batch, head, q, k]
            ind[L] += p[:, :, i, i - h + 1].mean((0, 2)) / len(rnds)
            prev[L] += p[:, :, j, j - 1].mean((0, 2)) / len(rnds)
    return ind.tolist(), prev.tolist()


def ablated_copy_loss(model, x, mask, layer, head):
    def hook(z, hook):
        z = z.clone(); z[:, :, head] = 0; return z
    with torch.no_grad():
        logits = model.run_with_hooks(x, fwd_hooks=[(f"blocks.{layer}.attn.hook_z", hook)])
    l = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1), reduction="none").view(x.shape[0], -1)
    return float(l[mask].mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--tiny", action="store_true")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    vocab, ctx, batch = 96, 64, 64
    steps = 200 if a.tiny else a.steps
    seeds = 1 if a.tiny else a.seeds
    every = max(1, steps // 120)
    runs = []
    for seed in range(seeds):
        gen = torch.Generator().manual_seed(1000 + seed)
        nxt, probs = torch.zeros(vocab, 1, dtype=torch.long), None
        test, tmask = sample(nxt, probs, 256, ctx, gen)
        rnds = []
        for h in (17, 23, 29):
            r = torch.randint(0, vocab, (64, h), generator=gen); rnds.append(torch.cat([r, r], 1))
        model = make_model(vocab, ctx, seed)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
        curve = []
        for step in range(steps + 1):
            if step % every == 0 or step == steps:
                model.eval()
                with torch.no_grad():
                    pl = per_pos_loss(model, test)
                    ind, prev = head_scores(model, rnds)
                curve.append({"step": step, "other": round(float(pl[~tmask].mean()), 4), "copied": round(float(pl[tmask].mean()), 4),
                              "induction": [[round(v, 3) for v in r] for r in ind], "prev_token": [[round(v, 3) for v in r] for r in prev]})
                model.train()
            if step == steps:
                break
            x, _ = sample(nxt, probs, batch, ctx, gen)
            loss = per_pos_loss(model, x).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        best_ind = max(range(4), key=lambda h: curve[-1]["induction"][1][h])
        best_prev = max(range(4), key=lambda h: curve[-1]["prev_token"][0][h])
        si = [c["induction"][1][best_ind] for c in curve]
        rise = [si[i + 1] - si[i] for i in range(len(si) - 1)]
        k = max(range(len(rise)), key=lambda i: rise[i])
        gap = [c["copied"] - c["other"] for c in curve]   # copied tokens are harder than others until copying works
        first_ind = next((c["step"] for c in curve if c["induction"][1][best_ind] > 0.5), None)
        model.eval()
        with torch.no_grad():
            pl = per_pos_loss(model, test)
        abl = {f"{L}.{h}": round(ablated_copy_loss(model, test, tmask, L, h), 4) for L in range(2) for h in range(4)}
        runs.append({"seed": seed, "curve": curve, "fastest_induction_rise_steps": [curve[k]["step"], curve[k + 1]["step"]],
                     "copied_loss_before": curve[max(0, k - 5)]["copied"], "copied_loss_after": curve[min(len(curve) - 1, k + 6)]["copied"],
                     "induction_head": f"1.{best_ind}", "induction_score_final": si[-1], "first_step_induction_above_0.5": first_ind,
                     "prev_token_head": f"0.{best_prev}", "prev_token_score_final": curve[-1]["prev_token"][0][best_prev],
                     "final_other": round(float(pl[~tmask].mean()), 4), "final_copied": round(float(pl[tmask].mean()), 4),
                     "ablation_copied": abl})
        print(f"[seed {seed}] induction head 1.{best_ind}, fastest rise at {runs[-1]['fastest_induction_rise_steps']}", flush=True)

    res = {"meta": {"seconds": round(time.time() - t0, 1), "steps": steps, "seeds": seeds, "vocab": vocab, "ctx": ctx,
                    "torch": torch.__version__, "machine": platform.machine()}, "runs": runs}
    json.dump(res, open(out / "results.json", "w"), indent=2)

    pics = ""
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
        for r in runs:
            st = [c["step"] for c in r["curve"]]
            axes[0].plot(st, [c["other"] for c in r["curve"]], color="#999", lw=1)
            axes[0].plot(st, [c["copied"] for c in r["curve"]], color="#c8102e", lw=1.5)
            h = int(r["induction_head"].split(".")[1]); p = int(r["prev_token_head"].split(".")[1])
            axes[1].plot(st, [c["induction"][1][h] for c in r["curve"]], color="#c8102e", lw=1.5)
            axes[1].plot(st, [c["prev_token"][0][p] for c in r["curve"]], color="#00804a", lw=1.2)
        axes[0].set_title("loss: copied tokens (red), other tokens (grey)"); axes[0].set_xlabel("training step")
        axes[1].set_title("induction head (red), previous-token head (green)"); axes[1].set_xlabel("training step")
        for ax in axes: ax.set_xscale("symlog", linthresh=100)
        fig.tight_layout(); fig.savefig(out / "induction.png", dpi=130); plt.close(fig)
        pics = " Picture: induction.png."
    except Exception as e:  # noqa: BLE001
        pics = f" No picture ({e})."

    L_ = ["# Induction heads form in a phase change (Olsson et al., Anthropic, 2022), reproduced", "",
          f"2-layer attention-only transformer, 4 heads a layer, trained from scratch {seeds} times for {steps} steps each "
          f"({res['meta']['seconds']} s on {platform.machine()}).{pics} Copied tokens are those inside a repeat, predictable "
          "only by copying; other tokens are random, so their best possible loss is ln(96) = 4.56.", "",
          "| Seed | Fastest rise of the induction score | Copied-token loss before → after that window | Induction head (score at end) | First step its score passes 0.5 | Previous-token head (score) | Final loss, other / copied |",
          "|---|---|---|---|---|---|---|"]
    for r in runs:
        w = r["fastest_induction_rise_steps"]
        L_.append(f"| {r['seed']} | steps {w[0]}–{w[1]} | {r['copied_loss_before']} → {r['copied_loss_after']} | {r['induction_head']} ({r['induction_score_final']:.2f}) | "
                  f"{r['first_step_induction_above_0.5']} | {r['prev_token_head']} ({r['prev_token_score_final']:.2f}) | {r['final_other']} / {r['final_copied']} |")
    L_ += ["", "## Switching off one head at a time (copied-token loss, seed 0)", "",
           f"Without any ablation: {runs[0]['final_copied']}; other tokens: {runs[0]['final_other']}.", "",
           "| Head | Copied-token loss with it switched off |", "|---|---|"]
    L_ += [f"| {h} | {v} |" for h, v in sorted(runs[0]["ablation_copied"].items(), key=lambda x: -x[1])]
    L_ += ["", "## Caveats", "",
           "- Synthetic data (random tokens with copied stretches), as in many replications; the paper used natural "
           "text and many model sizes.",
           "- The induction score uses repeated random tokens, so it measures the mechanism, not the training data.", ""]
    (out / "RESULTS.md").write_text("\n".join(L_))
    print((out / "RESULTS.md").read_text())


if __name__ == "__main__":
    main()

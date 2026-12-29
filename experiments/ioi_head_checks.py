"""Is head 0.9 really the head that decides IOI answers? Cross-checking the link store with four other measures.

The link store's IOI run (link_store_ioi.py) put head 0.9 among the five biggest pushes in 31 of 32 prompts, ahead of
the name movers that Wang et al. (2022) found. Its two measures were a first-order estimate of zeroing each head and
a real zero-ablation checked against random heads from any layer. This script measures every one of the 144 heads in
five ways on the same 32 prompts, so the measures can be compared:

  grad_zero   activation x gradient of the logit difference (the link store's push): first-order zero ablation
  grad_mean   (activation - mean activation) x gradient: first-order mean ablation
  dla         direct logit attribution: the head's own output at the last token, read through the unembedding.
              Only the direct path; a head that works through later heads scores about 0 here
  zero        real zero ablation: set the head's output to 0 at every position, rerun, drop in logit difference
  mean        real mean ablation (the paper's method): replace the head's output with its mean over ABC prompts of
              the same template (three different names, so no right answer), rerun, drop in logit difference

Logit difference = logit(right name) - logit(wrong name) at the last token, as in the paper. Also measured, per head:
how much zeroing or mean-ablating it hurts ordinary text (the rise in next-token loss on a few plain sentences), so a
head that breaks everything can be told apart from one that matters for IOI. For head 0.9 itself: where it attends,
how ablating it moves the right and the wrong name's logits separately, and how it changes where the name movers
look. Writes results.json and RESULTS.md to --out.
"""
import argparse
import json
import platform
import random
import time
from pathlib import Path

import torch

from ioi_patching import NAMES, ROLE, TEMPLATES

PLAIN = ("The river runs past the old mill and under the stone bridge before it reaches the sea. "
         "In the morning the market fills with people buying bread, fruit and fresh fish. "
         "She opened the window, looked at the rain for a while, and then went back to her book. "
         "The committee will meet again next week to discuss the budget and the new schedule. "
         "Most of the trees in the park were planted more than a hundred years ago.")
FOCUS = ["0.9", "0.1", "0.10", "5.9", "9.9", "9.6", "10.0"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--pairs", type=int, default=8, help="name pairs per template (8 x 4 = the link store's 32 prompts)")
    ap.add_argument("--abc", type=int, default=40, help="ABC prompts per template for the mean")
    ap.add_argument("--tiny", action="store_true", help="check the code on a tiny random model (results mean nothing)")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if a.tiny:
        from model_terrarium.testing import tiny_lens
        model, model_name = tiny_lens().model, "tiny"
        a.pairs, a.abc = 2, 4
    else:
        from transformer_lens import HookedTransformer
        model, model_name = HookedTransformer.from_pretrained("gpt2-small", device="cpu"), "gpt2-small"
    model.eval()
    nL, nH = model.cfg.n_layers, model.cfg.n_heads
    print(f"loaded in {time.time() - t0:.0f}s", flush=True)
    names = []
    for n in NAMES:
        try:
            model.to_single_token(n); names.append(n)
        except Exception:  # noqa: BLE001
            pass

    # the same 32 prompts as link_store_ioi.py (same seed and sampling order)
    rng = random.Random(0)
    groups = []
    for tpl in TEMPLATES:
        items = []
        for _ in range(a.pairs):
            A, B = rng.sample(names, 2)
            items.append((tpl.format(A=A, B=B, S=B), A, B))
        groups.append({"tpl": tpl, "items": items})
    rng2 = random.Random(1)
    for g in groups:
        abc = []
        for _ in range(a.abc):
            A, B, C = rng2.sample(names, 3)
            abc.append(g["tpl"].format(A=A, B=B, S=C))
        g["toks"] = torch.cat([model.to_tokens(p) for p, _, _ in g["items"]])
        g["abc"] = torch.cat([model.to_tokens(p) for p in abc])
        assert g["toks"].shape[1] == g["abc"].shape[1], "ABC prompts must have the clean prompts' length"
        g["io"] = torch.tensor([model.to_single_token(x) for _, x, _ in g["items"]])
        g["s"] = torch.tensor([model.to_single_token(x) for _, _, x in g["items"]])
        st = model.to_str_tokens(g["items"][0][0])
        A0, B0 = g["items"][0][1], g["items"][0][2]
        g["pos"] = {"IO": st.index(A0), "S1": st.index(B0), "S2": len(st) - 1 - st[::-1].index(B0), "END": len(st) - 1}

    zname = lambda L: f"blocks.{L}.attn.hook_z"  # noqa: E731
    NM = [h for h in ("9.9", "9.6", "10.0") if int(h.split(".")[0]) < nL and int(h.split(".")[1]) < nH]
    nm_hooks = {f"blocks.{h.split('.')[0]}.attn.hook_pattern" for h in NM}
    focus = [h for h in FOCUS if int(h.split(".")[0]) < nL and int(h.split(".")[1]) < nH] or ["0.1"]

    def ld(logits, g):
        row = logits[:, -1]
        ar = torch.arange(row.shape[0])
        return row[ar, g["io"]] - row[ar, g["s"]], row[ar, g["io"]], row[ar, g["s"]]

    # means over ABC prompts, per template and position (the paper's choice)
    for g in groups:
        with torch.no_grad():
            _, c = model.run_with_cache(g["abc"], names_filter=lambda n: n.endswith("hook_z"))
        g["mean"] = {L: c[zname(L)].mean(0) for L in range(nL)}  # [T, H, dh]
        del c

    # clean run with gradients: grad_zero, grad_mean, dla, attention patterns
    per = {k: torch.zeros(nL, nH) for k in ("grad_zero", "grad_mean", "dla", "zero", "mean")}
    n_prompts = sum(len(g["items"]) for g in groups)
    base = []
    for g in groups:
        acts, grads = {}, {}
        model.reset_hooks()
        for L in range(nL):
            model.add_hook(zname(L), lambda x, hook: acts.__setitem__(hook.name, x.detach()), dir="fwd")
            model.add_hook(zname(L), lambda x, hook: grads.__setitem__(hook.name, x.detach()), dir="bwd")
        try:
            with torch.enable_grad():
                logits = model(g["toks"])
                d, io0, s0 = ld(logits, g)
                g["io0"], g["s0"] = io0.detach(), s0.detach()
                model.zero_grad(set_to_none=True)
                d.sum().backward()
        finally:
            model.reset_hooks()
        g["base"] = d.detach()
        base += d.detach().tolist()
        with torch.no_grad():
            _, cache = model.run_with_cache(g["toks"], names_filter=lambda n: n.endswith("hook_z") or n.endswith("hook_pattern") or n == "ln_final.hook_scale")
            direction = model.W_U[:, g["io"]] - model.W_U[:, g["s"]]                  # [dm, B]
            scale = cache["ln_final.hook_scale"][:, -1]                               # [B, 1]
            for L in range(nL):
                x, gr = acts[zname(L)], grads[zname(L)]
                per["grad_zero"][L] += (-(0 - x) * gr).sum((1, 3)).sum(0)            # effect of removing = x.g
                per["grad_mean"][L] += ((x - g["mean"][L]) * gr).sum((1, 3)).sum(0)
                res = torch.einsum("bhd,hdm->bhm", cache[zname(L)][:, -1], model.W_O[L]) / scale[:, :, None]
                per["dla"][L] += torch.einsum("bhm,mb->bh", res, direction).sum(0)
            g["pattern0"] = cache["blocks.0.attn.hook_pattern"].clone()               # [B, H, T, T]
            g["nm_pat"] = {h: cache[f"blocks.{h.split('.')[0]}.attn.hook_pattern"][:, int(h.split('.')[1]), -1].clone()
                           for h in NM}
        del cache, acts, grads
    print(f"gradients and direct attribution done ({time.time() - t0:.0f}s)", flush=True)

    plain = model.to_tokens(PLAIN)[:, : model.cfg.n_ctx]
    with torch.no_grad():
        _, pc = model.run_with_cache(plain, names_filter=lambda n: n.endswith("hook_z"))
    plain_mean = {L: pc[zname(L)].mean((0, 1)) for L in range(nL)}  # [H, dh], over all positions
    del pc

    def plain_loss(hooks=()):
        with torch.no_grad():
            return float(model.run_with_hooks(plain, return_type="loss", fwd_hooks=list(hooks)))
    plain_base = plain_loss()
    plain_rise = {"zero": torch.zeros(nL, nH), "mean": torch.zeros(nL, nH)}

    def setter(L, h, value):
        def hook(z, hook):
            z = z.clone(); z[:, :, h] = value; return z
        return (zname(L), hook)

    focus_detail = {}
    for L in range(nL):
        for h in range(nH):
            for kind in ("zero", "mean"):
                drops, dio, ds, nm = [], [], [], {}
                for g in groups:
                    val = 0.0 if kind == "zero" else g["mean"][L][:, h]
                    with torch.no_grad():
                        if f"{L}.{h}" in focus:
                            model.reset_hooks()
                            model.add_hook(*setter(L, h, val))
                            try:
                                logits, c = model.run_with_cache(g["toks"], names_filter=lambda n: n in nm_hooks)
                            finally:
                                model.reset_hooks()
                            for hh in NM:
                                Lh, Hh = map(int, hh.split("."))
                                nm.setdefault(hh, []).append(c[f"blocks.{Lh}.attn.hook_pattern"][:, Hh, -1])
                        else:
                            logits = model.run_with_hooks(g["toks"], fwd_hooks=[setter(L, h, val)])
                    d, lio, lse = ld(logits, g)
                    if f"{L}.{h}" in focus:
                        dio.append(g["io0"] - lio); ds.append(g["s0"] - lse)
                    drops.append(g["base"] - d)
                per[kind][L, h] = torch.cat(drops).sum()
                pv = 0.0 if kind == "zero" else plain_mean[L][h]
                plain_rise[kind][L, h] = plain_loss([setter(L, h, pv)]) - plain_base
                if f"{L}.{h}" in focus:
                    det = focus_detail.setdefault(f"{L}.{h}", {})
                    det[kind] = {"drop_io_logit": float(torch.cat(dio).mean()), "drop_s_logit": float(torch.cat(ds).mean())}
                    shares = {}
                    for hh, rows in nm.items():
                        io_s, s_s = [], []
                        for g, row in zip(groups, rows):
                            p = g["pos"]
                            io_s.append(row[:, p["IO"]]); s_s.append(row[:, p["S1"]] + row[:, p["S2"]])
                        shares[hh] = {"to_IO": float(torch.cat(io_s).mean()), "to_S": float(torch.cat(s_s).mean())}
                    det[kind]["name_mover_attention"] = shares
        print(f"layer {L} ablations done ({time.time() - t0:.0f}s)", flush=True)

    for k in per:
        per[k] /= n_prompts
    mean_base = sum(base) / len(base)

    # head 0.9's attention, and the name movers' attention on the clean run
    def attn_summary(L, h):
        tot = {"self": 0.0, "previous": 0.0, "BOS": 0.0, "earlier copy of the same token": 0.0}
        n = 0
        at = {}
        for g in groups:
            pat = g["pattern0"][:, h]                                            # [B, T, T], layer 0 only
            T = pat.shape[-1]
            toks = g["toks"]
            for q in range(1, T):
                tot["self"] += float(pat[:, q, q].sum())
                tot["previous"] += float(pat[:, q, q - 1].sum())
                tot["BOS"] += float(pat[:, q, 0].sum())
                same = (toks[:, :q] == toks[:, q:q + 1]).float()
                same[:, 0] = 0
                tot["earlier copy of the same token"] += float((pat[:, q, :q] * same).sum())
                n += pat.shape[0]
            p = g["pos"]
            for qn in ("S2", "END"):
                row = pat[:, p[qn]]
                for kn in ("BOS", "IO", "S1", "S2", "END"):
                    if kn == "BOS":
                        val = row[:, 0]
                    elif p.get(kn, 99) <= p[qn]:
                        val = row[:, p[kn]]
                    else:
                        continue
                    at.setdefault(f"from {qn} to {kn}", []).append(val)
        return ({k: round(v / n, 4) for k, v in tot.items()},
                {k: round(float(torch.cat(v).mean()), 4) for k, v in at.items()})
    zero_heads = [f"0.{h}" for h in range(nH)]
    attn0 = {hn: attn_summary(0, int(hn.split(".")[1])) for hn in zero_heads}
    nm_clean = {}
    for hh in NM:
        io_s, s_s = [], []
        for g in groups:
            row, p = g["nm_pat"][hh], g["pos"]
            io_s.append(row[:, p["IO"]]); s_s.append(row[:, p["S1"]] + row[:, p["S2"]])
        nm_clean[hh] = {"to_IO": round(float(torch.cat(io_s).mean()), 4), "to_S": round(float(torch.cat(s_s).mean()), 4)}

    def rank(t, hname, signed=True):
        v = t.flatten() if signed else t.flatten().abs()
        order = sorted(range(v.numel()), key=lambda i: -float(v[i]))
        L, h = map(int, hname.split("."))
        return order.index(L * nH + h) + 1

    table = []
    for L in range(nL):
        for h in range(nH):
            hn = f"{L}.{h}"
            table.append({"head": hn, "role": ROLE.get(hn, ""), **{k: round(float(per[k][L, h]), 4) for k in per},
                          "plain_rise_zero": round(float(plain_rise["zero"][L, h]), 4),
                          "plain_rise_mean": round(float(plain_rise["mean"][L, h]), 4)})
    ranks = {hn: {k: rank(per[k], hn) for k in per} for hn in focus}
    ranks_plain = {hn: {k: rank(plain_rise[k], hn) for k in plain_rise} for hn in focus}
    # same-layer controls for 0.9: the other layer-0 heads
    layer0 = {k: [round(float(per[k][0, h]), 3) for h in range(nH)] for k in per}
    res = {"meta": {"model": model_name, "prompts": n_prompts, "abc_per_template": a.abc, "seconds": round(time.time() - t0, 1),
                    "torch": torch.__version__, "machine": platform.machine()},
           "mean_logit_diff": round(mean_base, 4), "correct": sum(1 for x in base if x > 0), "plain_loss": round(plain_base, 4),
           "heads": table, "ranks": ranks, "ranks_plain_damage": ranks_plain, "layer0": layer0,
           "head_0_9": {"attention": attn0.get("0.9"), "ablations": focus_detail.get("0.9")},
           "layer0_attention": {k: v[0] for k, v in attn0.items()},
           "focus": focus_detail, "name_mover_attention_clean": nm_clean}
    json.dump(res, open(out / "results.json", "w"), indent=2)

    def top(k, n=10):
        return sorted(table, key=lambda r: -r[k])[:n]
    Lm = [f"# Cross-checking head 0.9 on IOI: {model_name}", "",
          f"{n_prompts} prompts (the link store's), mean logit difference {mean_base:.2f}, right name ahead in "
          f"{res['correct']} of {n_prompts}. Means for mean ablation over {a.abc} ABC prompts per template. "
          f"{res['meta']['seconds']:.0f} s on {platform.machine()}.", "",
          "## Rank of each head of interest among all 144 (1 = biggest drop or push toward the right name)", "",
          "| Head | Role (Wang et al.) | grad_zero | grad_mean | dla | zero | mean | Plain-text damage rank (zero / mean) |",
          "|---|---|---|---|---|---|---|---|"]
    for hn in focus:
        r, rp = ranks[hn], ranks_plain[hn]
        Lm.append(f"| {hn} | {ROLE.get(hn, '—')} | {r['grad_zero']} | {r['grad_mean']} | {r['dla']} | {r['zero']} | {r['mean']} | {rp['zero']} / {rp['mean']} |")
    for k, title in (("zero", "zero ablation"), ("mean", "mean ablation (the paper's method)"), ("dla", "direct logit attribution")):
        Lm += ["", f"## Top 10 heads by {title}", "", "| Head | Role | Drop or push | Plain-text loss rise (zero / mean) |", "|---|---|---|---|"]
        Lm += [f"| {r['head']} | {r['role'] or '—'} | {r[k]:+.3f} | {r['plain_rise_zero']:+.3f} / {r['plain_rise_mean']:+.3f} |" for r in top(k)]
    d9 = focus_detail.get("0.9", {})
    if d9:
        Lm += ["", "## Head 0.9 up close", "", f"Attention, averaged over every query position: {attn0['0.9'][0]}", "",
               f"Attention at the repeated name (S2) and the last token (END): {attn0['0.9'][1]}", ""]
        for kind in ("zero", "mean"):
            x = d9[kind]
            Lm.append(f"- {kind} ablation: right name's logit falls {x['drop_io_logit']:+.2f}, wrong name's falls "
                      f"{x['drop_s_logit']:+.2f}; name movers' attention from END (to IO / to S): "
                      + ", ".join(f"{hh} {v['to_IO']:.2f}/{v['to_S']:.2f}" for hh, v in x["name_mover_attention"].items()))
        Lm.append("- clean run, name movers' attention from END (to IO / to S): "
                  + ", ".join(f"{hh} {v['to_IO']:.2f}/{v['to_S']:.2f}" for hh, v in nm_clean.items()))
    Lm += ["", "## The other layer-0 heads (same-layer controls)", "", "| Head | zero | mean | Plain-text rise (zero / mean) |", "|---|---|---|---|"]
    Lm += [f"| 0.{h} | {layer0['zero'][h]:+.3f} | {layer0['mean'][h]:+.3f} | {float(plain_rise['zero'][0, h]):+.3f} / {float(plain_rise['mean'][0, h]):+.3f} |" for h in range(nH)]
    Lm.append("")
    (out / "RESULTS.md").write_text("\n".join(Lm))
    print((out / "RESULTS.md").read_text())


if __name__ == "__main__":
    main()

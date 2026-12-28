"""A mixture-of-experts language model trained from scratch, against dense models, and a look inside it.

Question: at the same compute per token, does a model with 8 experts (2 run per token) learn better than a dense
model, and how close does it get to a dense model with as many weights in total? Then: what do its experts and
router do?

Models (all: 4 layers, d_model 128, 4 heads, context 128, pre-LayerNorm, GELU, tied embeddings, a vocabulary of the
8,191 most frequent GPT-2 tokens in the training text plus one for the rest):
  dense-512    one MLP of 512 neurons per layer: the same compute per token as the MoE (active-matched).
  moe-8x256    8 experts of 256 neurons, top-2 routing (softmax over the two chosen logits, as in Mixtral, Jiang et
               al. 2024), a load-balancing loss of 0.01 x 8 x sum(f_i x P_i) (Switch Transformer, Fedus et al.
               2021), no capacity limit: 2 x 256 = 512 neurons run per token, 2,048 stored.
  dense-2048   one MLP of 2,048 neurons: the same weights in total as the MoE, 4 times its MLP compute.
Training: the same token stream for every model and seed, AdamW (lr 3e-3, weight decay 0.1, cosine to 10%, 100
warm-up steps), batch 16 x 128 tokens, --steps steps; held-out loss every 250 steps on a separate held-out split.

Pre-registered comparisons: final held-out loss of moe-8x256 vs dense-512 (same compute) and vs dense-2048 (same
weights), mean and spread over seeds; wall-clock per step. Then, on seed 0's MoE (held-out text):
  I1. expert load per layer and router entropy (how evenly tokens spread over experts);
  I2. specialisation: for each expert, the tokens most over-represented among the tokens routed to it, relative to
      their overall frequency;
  I3. keep every weight, run fewer: top-1 instead of top-2 at inference, held-out loss;
  I4. each expert's push on the next-token log-probability (gate x output . gradient, summed over held-out tokens)
      and the measured loss change when that expert is switched off, against switching off other experts of the
      same layer.

Data: TinyStories (Eldan and Li 2023), streamed from the Hugging Face hub; if that fails, wikitext-2 (the run says
which). Writes results.json, RESULTS.md and the MoE checkpoint (moe_seed0.pt) to --out.
"""
import argparse
import json
import math
import platform
import sys
import time
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

D, NL, NH, CTX, VOCAB = 128, 4, 4, 128, 8192


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


class Attn(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv, self.o = nn.Linear(D, 3 * D), nn.Linear(D, D)

    def forward(self, x):
        B, T, _ = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, NH, D // NH).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o(y.transpose(1, 2).reshape(B, T, D))


class Dense(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.up, self.down = nn.Linear(D, width), nn.Linear(width, D)

    def forward(self, x):
        return self.down(F.gelu(self.up(x))), torch.zeros((), device=x.device)


class MoE(nn.Module):
    def __init__(self, n_experts=8, width=256, k=2):
        super().__init__()
        self.E, self.k = n_experts, k
        self.router = nn.Linear(D, n_experts, bias=False)
        self.up = nn.Parameter(torch.randn(n_experts, D, width) / math.sqrt(D))
        self.b_up = nn.Parameter(torch.zeros(n_experts, width))
        self.down = nn.Parameter(torch.randn(n_experts, width, D) / math.sqrt(width))
        self.b_down = nn.Parameter(torch.zeros(D))
        self.off: set[int] = set()       # experts switched off (for the inside look)
        self.record = None               # when a list, (top, gates, per-expert contributions) are appended

    def forward(self, x):
        B, T, _ = x.shape
        h = x.reshape(-1, D)
        logits = self.router(h)                                    # [N, E]
        probs = logits.softmax(-1)
        tl, top = logits.topk(self.k, -1)
        gates = tl.softmax(-1)                                     # [N, k]
        if self.off:
            keep = torch.ones_like(gates)
            for e in self.off:
                keep = keep * (top != e)
            gates = gates * keep
        out = torch.zeros_like(h)
        contrib = {}
        for e in range(self.E):
            rows, slot = (top == e).nonzero(as_tuple=True)
            if rows.numel() == 0:
                continue
            y = F.gelu(h[rows] @ self.up[e] + self.b_up[e]) @ self.down[e]
            y = y * gates[rows, slot, None]
            out = out.index_add(0, rows, y)
            if self.record is not None:
                contrib[e] = (rows, y)
        if self.record is not None:
            self.record.append({"top": top.detach(), "gates": gates.detach(), "probs": probs.detach(), "contrib": contrib})
        # Switch-style balance loss: E x sum_i (share of tokens whose first choice is i) x (mean router prob of i)
        f = torch.bincount(top[:, 0], minlength=self.E).float() / top.shape[0]
        aux = self.E * (f * probs.mean(0)).sum()
        return (out + self.b_down).reshape(B, T, D), aux


class Block(nn.Module):
    def __init__(self, mlp):
        super().__init__()
        self.ln1, self.ln2, self.attn, self.mlp = nn.LayerNorm(D), nn.LayerNorm(D), Attn(), mlp

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        y, aux = self.mlp(self.ln2(x))
        return x + y, aux


class LM(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.emb, self.pos = nn.Embedding(VOCAB, D), nn.Embedding(CTX, D)
        mk = {"dense-512": lambda: Dense(512), "dense-2048": lambda: Dense(2048), "moe-8x256": lambda: MoE()}[kind]
        self.blocks = nn.ModuleList(Block(mk()) for _ in range(NL))
        self.ln = nn.LayerNorm(D)
        nn.init.normal_(self.emb.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.02)

    def forward(self, toks):
        x = self.emb(toks) + self.pos(torch.arange(toks.shape[1]))
        aux = 0
        for b in self.blocks:
            x, a = b(x)
            aux = aux + a
        return self.ln(x) @ self.emb.weight.T, aux / NL

    def counts(self):
        total = sum(p.numel() for p in self.parameters())
        mlp = sum(p.numel() for b in self.blocks for p in b.mlp.parameters())
        if isinstance(self.blocks[0].mlp, MoE):
            m = self.blocks[0].mlp
            per_expert = m.up[0].numel() + m.b_up[0].numel() + m.down[0].numel()
            active = total - NL * (m.E - m.k) * per_expert
        else:
            active = total
        return {"total": total, "mlp": mlp, "active": active}


def load_text(n_chars: int):
    try:
        from datasets import load_dataset
        ds = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
        parts, n = [], 0
        for row in ds:
            parts.append(row["text"]); n += len(row["text"])
            if n >= n_chars:
                break
        val = load_dataset("roneneldan/TinyStories", split="validation", streaming=True)
        vparts, vn = [], 0
        for row in val:
            vparts.append(row["text"]); vn += len(row["text"])
            if vn >= n_chars // 20:
                break
        return "\n".join(parts), "\n".join(vparts), "TinyStories"
    except Exception as e:  # noqa: BLE001
        log(f"TinyStories unavailable ({type(e).__name__}: {e}); using wikitext-2")
        from datasets import load_dataset
        tr = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
        va = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
        return "".join(tr["text"])[:n_chars], "".join(va["text"]), "wikitext-2"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tiny", action="store_true", help="a few steps on random tokens, to check the code")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    if a.tiny:
        a.steps, a.seeds = 30, 2
        g = torch.Generator().manual_seed(0)
        train = torch.randint(0, VOCAB, (200_000,), generator=g)
        held = torch.randint(0, VOCAB, (20_000,), generator=g)
        source, words = "random tokens", {i: f"t{i}" for i in range(VOCAB)}
    else:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("gpt2")
        need = a.steps * a.batch * CTX
        text, vtext, source = load_text(int(need * 4.5))
        ids = tok(text)["input_ids"]
        vids = tok(vtext)["input_ids"]
        common = [t for t, _ in Counter(ids).most_common(VOCAB - 1)]
        remap = {t: i + 1 for i, t in enumerate(common)}                     # 0 = any other token
        train = torch.tensor([remap.get(t, 0) for t in ids])
        held = torch.tensor([remap.get(t, 0) for t in vids])
        words = {0: "<other>", **{i + 1: tok.decode([t]) for i, t in enumerate(common)}}
        unk = float((train == 0).float().mean())
        log(f"{source}: {len(train):,} train tokens (need {need:,}), {len(held):,} held-out; {unk:.2%} outside the vocabulary")
        if len(train) < need:
            log(f"only {len(train):,} train tokens: batches repeat")
    n_held = min(64, (len(held) - 1) // CTX)
    held_b = held[: n_held * CTX + 1]
    hx = held_b[:-1].view(n_held, CTX); hy = held_b[1:].view(n_held, CTX)

    def batch(step):
        g = torch.Generator().manual_seed(1000 + step)
        s = torch.randint(0, len(train) - CTX - 1, (a.batch,), generator=g)
        x = torch.stack([train[i:i + CTX] for i in s]); y = torch.stack([train[i + 1:i + CTX + 1] for i in s])
        return x, y

    @torch.no_grad()
    def held_loss(m):
        m.eval()
        tot = 0.0
        for i in range(0, n_held, 16):
            lg, _ = m(hx[i:i + 16])
            tot += float(F.cross_entropy(lg.reshape(-1, VOCAB), hy[i:i + 16].reshape(-1), reduction="sum"))
        m.train()
        return tot / hy.numel()

    kinds = ["dense-512", "moe-8x256", "dense-2048"]
    runs = []
    moe0 = None
    for seed in range(a.seeds):
        for kind in kinds:
            torch.manual_seed(seed)
            m = LM(kind)
            opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.1, betas=(0.9, 0.95))
            sched = torch.optim.lr_scheduler.LambdaLR(
                opt, lambda s: min(1, (s + 1) / 100) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, s / a.steps)))))
            curve, t1 = [], time.time()
            for step in range(a.steps):
                x, y = batch(step)
                lg, aux = m(x)
                loss = F.cross_entropy(lg.reshape(-1, VOCAB), y.reshape(-1))
                total = loss + (0.01 * aux if kind.startswith("moe") else 0)
                opt.zero_grad(set_to_none=True)
                total.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step(); sched.step()
                if not math.isfinite(float(loss)):
                    sys.exit(f"{kind} seed {seed}: loss is {float(loss)} at step {step}")
                if (step + 1) % (250 if not a.tiny else 10) == 0 or step == 0:
                    curve.append({"step": step + 1, "train": round(float(loss), 4), "held": round(held_loss(m), 4),
                                  "aux": round(float(aux), 4)})
            sec = time.time() - t1
            r = {"kind": kind, "seed": seed, "final_held": curve[-1]["held"], "curve": curve,
                 "ms_per_step": round(1000 * sec / a.steps, 1), **m.counts()}
            runs.append(r)
            log(f"{kind} seed {seed}: held-out loss {r['final_held']} ({r['ms_per_step']} ms/step), "
                f"{r['total']:,} weights, {r['active']:,} active")
            if kind == "moe-8x256" and seed == 0:
                moe0 = m
                torch.save(m.state_dict(), out / "moe_seed0.pt")

    summary = {}
    for kind in kinds:
        v = [r["final_held"] for r in runs if r["kind"] == kind]
        mean = sum(v) / len(v)
        sd = (sum((x - mean) ** 2 for x in v) / max(1, len(v) - 1)) ** 0.5
        ms = [r["ms_per_step"] for r in runs if r["kind"] == kind]
        summary[kind] = {"held_mean": round(mean, 4), "held_sd": round(sd, 4), "seeds": v,
                         "ms_per_step": round(sum(ms) / len(ms), 1),
                         **{k: runs[[r["kind"] for r in runs].index(kind)][k] for k in ("total", "active", "mlp")}}
    log("summary:", json.dumps(summary))

    # ---- inside seed 0's MoE, on held-out text
    m = moe0
    m.eval()
    mods = [b.mlp for b in m.blocks]
    for md in mods:
        md.record = []
    with torch.no_grad():
        for i in range(0, n_held, 16):
            m(hx[i:i + 16])
    inside = {"layers": []}
    flat_x = hx.reshape(-1)
    base_freq = Counter(flat_x.tolist())
    N = len(flat_x)
    for L, md in enumerate(mods):
        top = torch.cat([r["top"] for r in md.record])           # [N, k]
        probs = torch.cat([r["probs"] for r in md.record])
        load = torch.bincount(top.flatten(), minlength=md.E).float() / top.numel()
        first = torch.bincount(top[:, 0], minlength=md.E).float() / top.shape[0]
        ent = float(-(probs * probs.clamp_min(1e-9).log()).sum(-1).mean())
        experts = []
        for e in range(md.E):
            rows = (top == e).any(-1).nonzero()[:, 0]
            cnt = Counter(flat_x[rows].tolist())
            over = []
            for t, c in cnt.most_common(400):
                if base_freq[t] >= 8:
                    over.append((c / base_freq[t], t, c))
            over.sort(reverse=True)
            experts.append({"expert": e, "load": round(float(load[e]), 4),
                            "top_tokens": [{"token": words.get(t, str(t)), "share_routed": round(s, 3), "count": c}
                                           for s, t, c in over[:8]]})
        inside["layers"].append({"layer": L, "load": [round(float(x), 4) for x in load],
                                 "first_choice": [round(float(x), 4) for x in first], "router_entropy": round(ent, 4),
                                 "max_entropy": round(math.log(md.E), 4), "experts": experts})
        md.record = None

    # I3: top-1 at inference
    base_loss = held_loss(m)
    for md in mods:
        md.k = 1
    top1 = held_loss(m)
    for md in mods:
        md.k = 2
    inside["top1_inference"] = {"top2_loss": round(base_loss, 4), "top1_loss": round(top1, 4),
                                "dense512_mean": summary["dense-512"]["held_mean"]}

    # I4: each expert's push on log p(next token), and the measured change when it is switched off
    x16, y16 = hx[:16], hy[:16]
    for md in mods:
        md.record = []
    outs = {}

    def keep_grad(L):
        def f(g):
            outs[L] = g
        return f

    m.zero_grad(set_to_none=True)
    xemb = m.emb(x16) + m.pos(torch.arange(CTX))
    hid = xemb
    for L, b in enumerate(m.blocks):
        hid = hid + b.attn(b.ln1(hid))
        y, _ = b.mlp(b.ln2(hid))
        y.register_hook(keep_grad(L))
        hid = hid + y
    lg = m.ln(hid) @ m.emb.weight.T
    lp = -F.cross_entropy(lg.reshape(-1, VOCAB), y16.reshape(-1), reduction="sum")
    lp.backward()
    pushes = []
    for L, md in enumerate(mods):
        g = outs[L].reshape(-1, D)
        rec = md.record[0]
        for e in range(md.E):
            if e in rec["contrib"]:
                rows, contrib = rec["contrib"][e]
                pushes.append({"layer": L, "expert": e, "push": round(float((contrib.detach() * g[rows]).sum()), 3)})
        md.record = None
    m.zero_grad(set_to_none=True)

    def loss16():
        with torch.no_grad():
            lg, _ = m(x16)
            return float(F.cross_entropy(lg.reshape(-1, VOCAB), y16.reshape(-1), reduction="sum"))

    l0 = loss16()
    ablate = []
    for L, md in enumerate(mods):
        for e in range(md.E):
            md.off = {e}
            ablate.append({"layer": L, "expert": e, "loss_increase": round(loss16() - l0, 3)})
            md.off = set()
    pe = {(p["layer"], p["expert"]): p["push"] for p in pushes}
    for r in ablate:
        r["push"] = pe.get((r["layer"], r["expert"]), 0.0)
        others = [x["loss_increase"] for x in ablate if x["layer"] == r["layer"] and x["expert"] != r["expert"]]
        r["same_layer_others_mean"] = None if not others else round(sum(others) / len(others), 3)
    xs = [r["push"] for r in ablate]; ys = [r["loss_increase"] for r in ablate]

    def corr(u, v):
        mu, mv = sum(u) / len(u), sum(v) / len(v)
        su = sum((p - mu) ** 2 for p in u) ** 0.5; sv = sum((q - mv) ** 2 for q in v) ** 0.5
        return round(sum((p - mu) * (q - mv) for p, q in zip(u, v)) / (su * sv + 1e-12), 4)

    inside["expert_effects"] = {"tokens": int(y16.numel()), "loss_sum": round(l0, 3), "experts": ablate,
                                "pearson_push_vs_measured": corr(xs, ys)}

    res = {"source": source, "steps": a.steps, "batch_tokens": a.batch * CTX, "tokens_per_run": a.steps * a.batch * CTX,
           "seeds": a.seeds, "summary": summary, "runs": runs, "inside": inside,
           "machine": {"platform": platform.platform(), "machine": platform.machine(), "torch": torch.__version__,
                       "threads": torch.get_num_threads()}, "seconds": round(time.time() - t0)}
    (out / "results.json").write_text(json.dumps(res, indent=1))
    Lr = [f"# A mixture-of-experts model trained from scratch, against dense models ({source})", "",
          f"{a.steps} steps x {a.batch * CTX} tokens per run, {a.seeds} seeds; {platform.machine()}, torch "
          f"{torch.__version__}, {torch.get_num_threads()} threads, {res['seconds']} s.", "",
          "| model | weights | active per token | held-out loss (mean ± sd) | ms per step |", "|---|---|---|---|---|"]
    for kind, s in summary.items():
        Lr.append(f"| {kind} | {s['total']:,} | {s['active']:,} | {s['held_mean']} ± {s['held_sd']} | {s['ms_per_step']} |")
    t1i = inside["top1_inference"]
    Lr += ["", f"Top-1 instead of top-2 at inference (seed 0): held-out loss {t1i['top2_loss']} -> {t1i['top1_loss']} "
           f"(dense-512: {t1i['dense512_mean']}).", "",
           f"Expert push vs measured loss increase when switched off: Pearson {inside['expert_effects']['pearson_push_vs_measured']}.", "",
           "| layer | router entropy (max) | biggest load | smallest load |", "|---|---|---|---|"]
    for ly in inside["layers"]:
        Lr.append(f"| {ly['layer']} | {ly['router_entropy']} ({ly['max_entropy']}) | {max(ly['load']):.1%} | {min(ly['load']):.1%} |")
    Lr += ["", "Most over-represented tokens per expert, layer 1:", ""]
    for ex in inside["layers"][min(1, NL - 1)]["experts"]:
        Lr.append(f"- expert {ex['expert']} ({ex['load']:.1%} of slots): " +
                  ", ".join(f"{t['token']!r} {t['share_routed']:.0%}" for t in ex["top_tokens"][:6]))
    (out / "RESULTS.md").write_text("\n".join(Lr) + "\n")
    log(f"done in {res['seconds']}s -> {out}")


if __name__ == "__main__":
    main()

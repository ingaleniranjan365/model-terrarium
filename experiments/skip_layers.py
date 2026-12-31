"""Can each token skip the layers it doesn't need? GPT-2 small, frozen, with layers skipped per token for real.

Question: GPT-2 small runs every token through all 12 layers. Surely some tokens need less, such as a comma or the
second half of a word. Each token can decide, right before each layer, whether to run it. How much compute does that
save, at what cost in quality? Does deciding per token beat skipping the same layers for every token? And can
model-terrarium's traces make the decision?

How skipping works (model_terrarium.skip.Skipper). A token that skips layer L adds the layer's average output instead
(mean fill, as in the mixture-of-experts report) and goes on to the next layer. It still provides its key and value, so
the tokens that run can read it (visible). In the invisible variant, as in Mixture-of-Depths (Raposo et al. 2024,
arXiv:2404.02258), the running tokens can't read it either. The first position always runs. Skipped work is not done:
queries, attention, the output projection and the MLP run only for the tokens that run the layer.

Deciders. All of them see only the token's own residual stream before the layer, so they also work while generating
text.
- size router: one linear map per layer. It predicts log ||what the layer adds to this token, minus its average||^2:
  how much the layer changes this token, compared with usual. It is fitted on train text in closed form, with the
  model frozen.
- push router: the same, but predicting the log of the squared push toward the next token. The push is (what the layer
  adds - its average) . gradient, with the next token sampled from the model. That is model-terrarium's attribution
  trace, and squared it estimates how much the prediction would change.
- random: a fixed random choice of tokens, at the same share per layer.
- ceiling (not a real decider): the true size from a full run, which needs the layer to be run first. It shows how
  well any size router could do.
- static: whole layers removed for every token, the layer removal of the trace-guided edits report.

The budget per layer is found by greedy search on train text. Start with every token running every layer. At each
step, cut one layer's share of tokens by a quarter (static: remove one whole layer): the layer whose cut raises the
train loss least. Repeat down to half of the layer work. Within a layer, a router runs its highest-scoring tokens
(threshold set on train text), and random runs a random share.

Pre-registered comparisons (reported whatever the outcome), at 11/12 to 6/12 of the layer work:
  S1. per token (size router, its own budget) vs static whole layers vs random tokens (their own budget): held-out
      perplexity.
  S2. the size router's budget with different token choices: size router vs push router vs random vs ceiling. Does
      choosing tokens matter, and do the traces choose well?
  S3. at 9/12: visible vs invisible skipped tokens (size router); mean fill vs nothing (random choice, the same tokens).
  S4. name swaps (IOI) and capitals at 10/12 and 8/12: static vs size router vs random.
  S5. cost: multiply-adds per token, and real CPU time in interleaved rounds, for the full model, static and the size
      router at 9/12 and 6/12.
  Also: which tokens skip most (size router at 9/12), and one held-out passage with the layers each token ran.

Expected, written before the run. S1: unclear. A first look on another copy of wikitext-2 found static whole-layer
removal ahead of per-token rules whose budget came from comparing scores across layers; with a greedy budget, per
token should do at least as well as static. S2: size router better than random, ceiling better than size router,
push router no better than size router. S3: visible better than invisible, mean better than nothing. S5: the real
speed-up is smaller than the compute saved, because the 50,257-word readout doesn't shrink and gathering tokens costs
time. A short check of the code on 8 held-out chunks (other text, 11/12 only) had the size router behind random tokens;
that is too small to count, so the expectations stand as written.

Writes results.json, RESULTS.md, skip.png and passage.png to --out.
"""
import argparse
import collections
import json
import math
import platform
import random
import sys
import time
from pathlib import Path

import torch

from model_terrarium import edit
from model_terrarium.skip import Skipper, cost_per_token, fit_router
from trace_guided_edit import CAPITALS, FACT_HELD, FACT_TRAIN, IOI_HELD, NAMES

STEP = 0.25


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def load_text(model, a):
    """wikitext-2 (raw) train and test text as token ids: from the Hugging Face hub, or from --text-dir."""
    try:
        from datasets import load_dataset
        tr = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
        te = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        tr_t, te_t = "".join(t for t in tr["text"] if t.strip()), "".join(t for t in te["text"] if t.strip())
        src = "wikitext-2-raw-v1 (Hugging Face)"
    except Exception as e:  # noqa: BLE001
        if not a.text_dir:
            sys.exit(f"could not load wikitext-2 ({e}); pass --text-dir with train.txt and test.txt")
        d = Path(a.text_dir)
        tr_t, te_t, src = (d / "train.txt").read_text(), (d / "test.txt").read_text(), f"local files in {d}"
    tok = model.tokenizer       # enough text for the chunks used, which come from the start of each split
    return tok(tr_t[:600_000])["input_ids"], tok(te_t[:300_000])["input_ids"], src


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tiny", action="store_true", help="check the code on a tiny random model (results mean nothing)")
    ap.add_argument("--text-dir", help="folder with train.txt and test.txt, if the Hugging Face hub can't be reached")
    ap.add_argument("--fit-chunks", type=int, default=160, help="128-token train chunks for averages and routers")
    ap.add_argument("--greedy-chunks", type=int, default=16, help="128-token train chunks for the budget search")
    ap.add_argument("--held-chunks", type=int, default=64, help="128-token test chunks for perplexity")
    ap.add_argument("--ioi", type=int, default=200)
    ap.add_argument("--levels", type=int, default=6, help="how many twelfths of the layer work to take away, at most")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    torch.set_grad_enabled(False)
    rng = random.Random(0)

    if a.tiny:
        from model_terrarium.testing import tiny_lens
        model, model_name = tiny_lens(layers=4, d_model=64).model, "tiny"
        a.fit_chunks, a.greedy_chunks, a.held_chunks, a.ioi, a.levels = 6, 4, 4, 16, 2
        g = torch.Generator().manual_seed(0)
        tr_ids = torch.randint(1, model.cfg.d_vocab, (64 * 12,), generator=g).tolist()
        te_ids = torch.randint(1, model.cfg.d_vocab, (64 * 6,), generator=g).tolist()
        bos, src = 0, "random tokens"
    else:
        from transformer_lens import HookedTransformer
        model, model_name = HookedTransformer.from_pretrained("gpt2-small", device="cpu"), "gpt2-small"
        tr_ids, te_ids, src = load_text(model, a)
        bos = model.tokenizer.bos_token_id
    model.eval()
    cfg = model.cfg
    nL, d = cfg.n_layers, cfg.d_model
    CH = min(128, cfg.n_ctx)
    K = min(a.levels, nL)                       # static removes 1..K layers; per token takes away 4 quarters per layer
    shares = [round(1 - k / nL, 4) for k in range(1, K + 1)]

    def chunks(ids, n, start=0):
        need = (CH - 1) * (start + n)
        if len(ids) < need:
            sys.exit(f"only {len(ids)} tokens, need {need}")
        return torch.stack([torch.tensor([bos] + ids[i * (CH - 1):(i + 1) * (CH - 1)]) for i in range(start, start + n)])

    fit = chunks(tr_ids, a.fit_chunks)
    greedy_set = chunks(tr_ids, a.greedy_chunks, start=a.fit_chunks)
    held = chunks(te_ids, a.held_chunks)
    log(f"loaded {model_name} in {time.time() - t0:.0f}s; text: {src}; {len(fit)} fit, {len(greedy_set)} greedy, "
        f"{len(held)} held-out chunks of {CH}")

    rpre = [f"blocks.{L}.hook_resid_pre" for L in range(nL)]
    rpost = [f"blocks.{L}.hook_resid_post" for L in range(nL)]
    ln1 = [f"blocks.{L}.ln1.hook_normalized" for L in range(nL)]

    # ---- what each layer adds on average (positions after the first)
    s, n = torch.zeros(nL, d), 0
    for i in range(0, len(fit), 8):
        _, c = model.run_with_cache(fit[i:i + 8], names_filter=lambda k: k in rpre + rpost)
        s += torch.stack([(c[rpost[L]] - c[rpre[L]])[:, 1:].reshape(-1, d).sum(0) for L in range(nL)])
        n += c[rpre[0]][:, 1:].shape[0] * c[rpre[0]][:, 1:].shape[1]
    mean = s / n
    sk = Skipper(model, mean)
    skI, sk0 = sk.variant(visible=False), sk.variant(fill="nothing")       # the same weights, not copies
    full_check = float((sk(held[:2]) - model(held[:2])).abs().max())
    assert full_check < 1e-2, full_check

    # ---- traces: how much each layer changes each token, and its push toward a sampled next token
    def traces(toks, seed):
        acts, grads = {}, {}
        model.reset_hooks()
        for k in rpre + rpost + ln1:
            model.add_hook(k, lambda x, hook: acts.__setitem__(hook.name, x.detach()), dir="fwd")
        for k in rpost:
            model.add_hook(k, lambda gr, hook: grads.__setitem__(hook.name, gr.detach()), dir="bwd")
        try:
            with torch.enable_grad():
                lp = model(toks)[:, :-1].log_softmax(-1)
                y = torch.multinomial(lp.detach().exp().reshape(-1, lp.shape[-1]), 1,
                                      generator=torch.Generator().manual_seed(seed)).view(toks.shape[0], -1)
                model.zero_grad(set_to_none=True)
                lp.gather(-1, y[..., None]).sum().backward()
        finally:
            model.reset_hooks()
            model.zero_grad(set_to_none=True)
        delta = torch.stack([acts[rpost[L]] - acts[rpre[L]] - mean[L] for L in range(nL)], 2)  # [B, T, L, d]
        push = (delta * torch.stack([grads[k] for k in rpost], 2)).sum(-1)                      # [B, T, L]
        h = torch.stack([acts[k] for k in ln1], 2)
        return h[:, 1:], (delta[:, 1:].pow(2).sum(-1) + 1e-6).log(), (push[:, 1:].pow(2) + 1e-4).log()

    t1 = time.time()
    xtx = torch.zeros(nL, d + 1, d + 1)
    xty = {"size": torch.zeros(nL, d + 1), "push": torch.zeros(nL, d + 1)}
    N = 0
    for i in range(0, len(fit), 4):
        h, ls, lp = traces(fit[i:i + 4], seed=i)
        X = torch.cat([h.reshape(-1, nL, d), torch.ones(h.shape[0] * h.shape[1], nL, 1)], -1)
        xtx += torch.einsum("nla,nlb->lab", X, X)
        xty["size"] += torch.einsum("nla,nl->la", X, ls.reshape(-1, nL))
        xty["push"] += torch.einsum("nla,nl->la", X, lp.reshape(-1, nL))
        N += X.shape[0]
    routers = {k: fit_router(xtx, v, N) for k, v in xty.items()}
    del xtx

    def spearman(x, y):
        rx, ry = x.argsort().argsort().float(), y.argsort().argsort().float()
        return float(torch.corrcoef(torch.stack([rx, ry]))[0, 1])

    parts = [traces(greedy_set[i:i + 4], seed=10_000 + i) for i in range(0, len(greedy_set), 4)]
    h, ls, lp = (torch.cat([p[j] for p in parts]) for j in range(3))
    del parts
    quality = {k: [round(spearman(routers[k].score(L, h[:, :, L]).flatten(), t[:, :, L].flatten()), 3) for L in range(nL)]
               for k, t in (("size", ls), ("push", lp))}
    quality["size_vs_push_truth"] = [round(spearman(ls[:, :, L].flatten(), lp[:, :, L].flatten()), 3) for L in range(nL)]
    log(f"traces on {N} tokens and routers in {time.time() - t1:.0f}s; rank correlation with the truth on the greedy "
        f"set: size {quality['size']}, push {quality['push']}")

    def full_sizes(toks):
        res = []
        for i in range(0, len(toks), 8):
            _, c = model.run_with_cache(toks[i:i + 8], names_filter=lambda k: k in rpre + rpost)
            res.append(torch.stack([(c[rpost[L]] - c[rpre[L]] - mean[L]).pow(2).sum(-1) for L in range(nL)], -1))
        return torch.cat(res)

    S = {"greedy": full_sizes(greedy_set), "held": full_sizes(held)}
    U = {"greedy": torch.rand(len(greedy_set), CH, nL, generator=torch.Generator().manual_seed(1)),
         "held": torch.rand(len(held), CH, nL, generator=torch.Generator().manual_seed(2))}

    # ---- policies: a Skipper `run` argument for a set of chunks
    def quantile_mask(score, rates):
        """Run the top share rates[L] of positions (after the first) in each layer, by score [B, T, L]."""
        m = torch.ones_like(score, dtype=torch.bool)
        for L, r in enumerate(rates):
            if r < 1:
                q = torch.quantile(score[:, 1:, L].flatten(), 1 - r) if r > 0 else float("inf")
                m[:, :, L] = score[:, :, L] > q
        return m

    def router_run(P, router, rates, thr=None, record=None):
        """With thr: fixed thresholds (causal). Without: thresholds from this batch's quantiles, appended to record."""
        def run(L, x):
            B, T = x.shape[:2]
            if rates[L] >= 1:
                t = -math.inf
            elif rates[L] <= 0:
                t = math.inf
            else:
                sc = router.score(L, P._norm(x, P.layers[L]["ln1"]))
                t = thr[L] if thr is not None else float(torch.quantile(sc[:, 1:].flatten(), 1 - rates[L]))
                if record is not None:
                    record.append(t)
                return sc > t
            if record is not None:
                record.append(t)
            return torch.full((B, T), t < 0)
        return run

    def nll(P, toks, run, bs=8):
        """Mean next-token loss and the share of layer work done (positions after the first)."""
        tot, k, done = 0.0, 0, 0.0
        for i in range(0, len(toks), bs):
            t = toks[i:i + bs]
            r = run[i:i + bs] if isinstance(run, torch.Tensor) else run
            x, ran = P(t, r, return_run=True, readout=False)
            for j in range(0, len(t), 4):                  # the 50,257-word readout in slices, to keep memory low
                lg = P.readout(x[j:j + 4, :-1])
                tot += float(torch.nn.functional.cross_entropy(lg.reshape(-1, lg.shape[-1]), t[j:j + 4, 1:].reshape(-1),
                                                               reduction="sum"))
            k += t[:, 1:].numel()
            done += float(ran[:, 1:].float().sum())
        return tot / k, done / (len(toks) * (toks.shape[1] - 1) * nL)

    def mask_for(method, rates, where):
        if method == "static":
            return torch.tensor(rates)[None, None, :].expand(len(S[where]), CH, nL) >= 1
        if method == "random":
            return U[where] < torch.tensor(rates)[None, None, :]
        if method == "ceiling":
            return quantile_mask(S[where], rates)
        raise ValueError(method)

    def greedy_loss(method, rates, P=sk):
        if method in ("size", "push"):
            return nll(P, greedy_set, router_run(P, routers[method], rates), bs=len(greedy_set))[0]
        return nll(P, greedy_set, mask_for(method, rates, "greedy"))[0]

    def greedy(method, step, n_steps):
        rates = [1.0] * nL
        hist = [{"rates": rates[:], "loss": round(greedy_loss(method, rates), 4), "cut": None}]
        for _ in range(n_steps):
            best = None
            for L in range(nL):
                if rates[L] < step - 1e-9:
                    continue
                r = rates[:]
                r[L] = round(r[L] - step, 4)
                lo = greedy_loss(method, r)
                if best is None or lo < best[0]:
                    best = (lo, L, r)
            rates = best[2]
            hist.append({"rates": rates[:], "loss": round(best[0], 4), "cut": best[1]})
        return hist

    t1 = time.time()
    budgets = {"static": greedy("static", 1.0, K)}
    log(f"static budget in {time.time() - t1:.0f}s: removed layers {[h_['cut'] for h_ in budgets['static'][1:]]}")
    per = int(round(1 / STEP))
    for method in ("size", "random"):
        t1 = time.time()
        budgets[method] = greedy(method, STEP, per * K)
        log(f"{method} budget in {time.time() - t1:.0f}s; at {shares[-1]:.0%}: {budgets[method][-1]['rates']}")

    def held_eval(method, rates, P=sk, router_key=None):
        """Held-out perplexity and share. Routers get fixed thresholds, set on the greedy set with the same budget."""
        if method in ("size", "push"):
            rec = []
            nll(P, greedy_set, router_run(P, routers[router_key or method], rates, record=rec), bs=len(greedy_set))
            lo, sh = nll(P, held, router_run(P, routers[router_key or method], rates, thr=rec))
        else:
            lo, sh = nll(P, held, mask_for(method, rates, "held"))
        return {"ppl": round(math.exp(lo), 2), "share": round(sh, 4)}

    t1 = time.time()
    lo, _ = nll(sk, held, None)
    base = {"ppl": round(math.exp(lo), 2), "share": 1.0}
    log("full model, held out:", base)
    rows = []
    for k, sh in enumerate(shares, start=1):
        st, sz, rd = budgets["static"][k]["rates"], budgets["size"][per * k]["rates"], budgets["random"][per * k]["rates"]
        row = {"target": sh, "static": held_eval("static", st), "size": held_eval("size", sz),
               "random_own": held_eval("random", rd), "push_same": held_eval("push", sz),
               "random_same": held_eval("random", sz), "ceiling_same": held_eval("ceiling", sz),
               "rates": {"static": st, "size": sz, "random": rd}}
        rows.append(row)
        log(f"{sh:.0%}: static {row['static']['ppl']}, size {row['size']['ppl']} ({row['size']['share']:.3f}), random "
            f"{row['random_own']['ppl']}; same budget: push {row['push_same']['ppl']}, random {row['random_same']['ppl']}, "
            f"ceiling {row['ceiling_same']['ppl']}")
    log(f"held-out evaluation in {time.time() - t1:.0f}s")

    # ---- S3 at 9/12 (or the nearest level)
    k3 = min(range(1, K + 1), key=lambda k: abs(shares[k - 1] - 0.75))
    sz3 = budgets["size"][per * k3]["rates"]
    s3 = {"share": shares[k3 - 1], "visible": rows[k3 - 1]["size"], "invisible": held_eval("size", sz3, P=skI),
          "random_mean_fill": rows[k3 - 1]["random_same"]}
    lo, sh = nll(sk0, held, mask_for("random", sz3, "held"))
    s3["random_no_fill"] = {"ppl": round(math.exp(lo), 2), "share": round(sh, 4)}
    log("S3:", s3)

    # ---- S4: name swaps and capitals
    def single(t):
        try:
            return int(model.to_single_token(t))
        except Exception:  # noqa: BLE001
            return None

    names = [x for x in NAMES if single(x) is not None]
    ioi = []
    for i in range(a.ioi):
        tpl = IOI_HELD[i % len(IOI_HELD)]
        x, y = rng.sample(names, 2)
        if rng.random() < 0.5:
            p, right, wrong = tpl.format(A=x, B=y, S=y).lstrip(), x, y
        else:
            p, right, wrong = tpl.format(A=x, B=y, S=x).lstrip(), y, x
        ioi.append({"toks": model.to_tokens(p)[0], "right": single(right), "wrong": single(wrong)})
    facts = []
    for c_, k_ in CAPITALS:
        ans = single(" " + k_)
        if ans is None and not a.tiny:
            continue
        for tpl in FACT_TRAIN + FACT_HELD:
            facts.append({"toks": model.to_tokens(tpl.format(C=c_).lstrip())[0], "ans": ans if ans is not None else 1})

    def tests(method, rates, router_thr=None):
        res = {}
        for name, rows_, kind in (("ioi", ioi, "ioi"), ("capitals", facts, "fact")):
            hits = []
            for i in range(0, len(rows_), 32):
                part = rows_[i:i + 32]
                toks, last = edit.pad([r_["toks"] for r_ in part])
                if method == "full":
                    run = None
                elif method == "size":
                    run = router_run(sk, routers["size"], rates, thr=router_thr)
                else:
                    gen = torch.Generator().manual_seed(100 + i)
                    run = (torch.rand(toks.shape[0], toks.shape[1], nL, generator=gen) < torch.tensor(rates)) \
                        if method == "random" else torch.tensor(rates)[None, None, :].expand(*toks.shape, nL) >= 1
                lg = sk(toks, run)[torch.arange(len(part)), last]
                if kind == "ioi":
                    hits.append(lg[torch.arange(len(part)), torch.tensor([p["right"] for p in part])] >
                                lg[torch.arange(len(part)), torch.tensor([p["wrong"] for p in part])])
                else:
                    hits.append(lg.argmax(-1) == torch.tensor([p["ans"] for p in part]))
            res[name] = round(float(torch.cat(hits).float().mean()), 4)
        return res

    def thresholds(rates):
        rec = []
        nll(sk, greedy_set, router_run(sk, routers["size"], rates, record=rec), bs=len(greedy_set))
        return rec

    s4 = {"full": tests("full", None)}
    for k in sorted({min(2, K), min(4, K)}):
        sz, st, rd = budgets["size"][per * k]["rates"], budgets["static"][k]["rates"], budgets["random"][per * k]["rates"]
        s4[str(shares[k - 1])] = {"static": tests("static", st), "size": tests("size", sz, thresholds(sz)),
                                  "random": tests("random", rd)}
    log("S4:", s4)

    # ---- S5: cost and real CPU time
    k6 = K
    plans = {"full": None}
    for k in sorted({k3, k6}):
        sz = budgets["size"][per * k]["rates"]
        thr = thresholds(sz)
        plans[f"static {shares[k - 1]:.3f}"] = budgets["static"][k]["rates"]
        plans[f"size {shares[k - 1]:.3f}"] = (sz, thr)

    def runner(spec, toks):
        if spec is None:
            return None
        if isinstance(spec, tuple):
            return router_run(sk, routers["size"], spec[0], thr=spec[1])
        return torch.tensor(spec)[None, None, :].expand(*toks.shape, nL) >= 1

    def ms(toks, spec, reps=3):
        sk(toks, runner(spec, toks))
        ts = []
        for _ in range(reps):
            t_ = time.perf_counter()
            sk(toks, runner(spec, toks))
            ts.append((time.perf_counter() - t_) * 1000)
        return sorted(ts)[len(ts) // 2]

    timing = {}
    for label, toks in (("8x128", held[:8]), ("1x64", held[:1, :64])):
        rounds = {p: [] for p in plans}
        for _ in range(5):
            for p, spec in plans.items():
                rounds[p].append(ms(toks, spec))
        timing[label] = {p: round(sorted(v)[2], 1) for p, v in rounds.items()}
    cost = {"full": cost_per_token(cfg, 1.0, ctx=CH)}
    for p, spec in plans.items():
        if spec is None:
            continue
        sh = sum(spec[0] if isinstance(spec, tuple) else spec) / nL
        cost[p] = cost_per_token(cfg, sh, ctx=CH, visible=not p.startswith("static"))
    log("S5 timing (ms):", timing)

    # ---- which tokens skip most, and one passage
    sz, thr = budgets["size"][per * k3]["rates"], thresholds(budgets["size"][per * k3]["rates"])
    cnt, tot = collections.Counter(), collections.Counter()
    kinds = collections.defaultdict(list)
    passage = None
    for i in range(0, len(held), 8):
        _, ran = sk(held[i:i + 8], router_run(sk, routers["size"], sz, thr=thr), return_run=True)
        for b, (row, rr) in enumerate(zip(held[i:i + 8], ran)):
            used = rr.float().sum(-1)
            for j, (tk, u) in enumerate(zip(row[1:].tolist(), used[1:].tolist())):
                w = model.tokenizer.decode([tk])
                cnt[w] += 1
                tot[w] += u
                kind = ("punctuation" if w.strip() and not any(ch.isalnum() for ch in w) else
                        "number" if w.strip().isdigit() else "word start" if w.startswith(" ") else "word piece")
                kinds[kind].append(u)
            if passage is None:
                passage = [{"token": model.tokenizer.decode([tk]), "layers": [int(L) for L in range(nL) if rr[j + 1, L]]}
                           for j, tk in enumerate(row[1:61].tolist())]
    freq = [w for w, c_ in cnt.items() if c_ >= (10 if not a.tiny else 1)]
    avg = sorted((tot[w] / cnt[w], w, cnt[w]) for w in freq)
    tokens = {"fewest": [(w, round(v, 2), c_) for v, w, c_ in avg[:15]],
              "most": [(w, round(v, 2), c_) for v, w, c_ in avg[-15:][::-1]],
              "by_kind": {k_: [round(sum(v) / len(v), 2), len(v)] for k_, v in kinds.items()}}
    log("fewest layers:", tokens["fewest"][:8])
    log("most layers:", tokens["most"][:8])
    log("by kind:", tokens["by_kind"])

    res = {"meta": {"model": model_name, "text": src, "seconds": round(time.time() - t0, 1), "torch": torch.__version__,
                    "machine": platform.machine(), "threads": torch.get_num_threads(), "chunk": CH,
                    "fit_tokens": N, "greedy_chunks": len(greedy_set), "held_chunks": len(held), "step": STEP,
                    "full_check_max_abs": full_check},
           "router_quality_spearman": quality, "base": base, "budgets": budgets, "rows": rows, "s3": s3, "s4": s4,
           "timing_ms": timing, "cost": cost, "tokens": tokens, "passage": passage}
    json.dump(res, open(out / "results.json", "w"), indent=1)

    pics = ""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        xs = [r["target"] for r in rows]
        for key, label, col, ls_ in (("static", "whole layers, for every token", "#555555", "-"),
                                     ("size", "per token: size router", "#c8102e", "-"),
                                     ("random_own", "per token: random tokens", "#1f77b4", "-"),
                                     ("push_same", "push router (size router's budget)", "#ff7f0e", "--"),
                                     ("ceiling_same", "ceiling: true size (not a real decider)", "#2ca02c", ":")):
            ax.plot([r[key]["share"] for r in rows], [r[key]["ppl"] for r in rows], ls_, marker="o", ms=4,
                    color=col, label=label)
        ax.axhline(base["ppl"], color="#999999", lw=0.8)
        ax.set_yscale("log"); ax.set_xlim(max(xs) + 0.03, min(xs) - 0.03)
        ax.set_xlabel("share of the layer work done"); ax.set_ylabel("held-out perplexity (log scale)")
        ax.legend(fontsize=8, frameon=False); fig.tight_layout(); fig.savefig(out / "skip.png", dpi=140); plt.close(fig)
        fig, ax = plt.subplots(figsize=(10, 2.8)); ax.axis("off")
        x_, y_ = 0.0, 0.9
        cmap = plt.get_cmap("Reds")
        for tkn in passage:
            txt = tkn["token"].replace("\n", " ")
            w_ = 0.0105 * max(len(txt), 1) + 0.004
            if x_ + w_ > 1.0:
                x_, y_ = 0.0, y_ - 0.2
            ax.text(x_, y_, txt, fontsize=9, family="monospace", va="top",
                    bbox=dict(boxstyle="square,pad=0.15", fc=cmap(0.15 + 0.85 * len(tkn["layers"]) / nL), ec="none"))
            x_ += w_
        ax.set_title(f"Layers each token ran (lighter = fewer, darker = all {nL}), size router at {shares[k3 - 1]:.0%}",
                     fontsize=9, loc="left")
        fig.savefig(out / "passage.png", dpi=140, bbox_inches="tight"); plt.close(fig)
        pics = " Pictures: skip.png, passage.png."
    except Exception as e:  # noqa: BLE001
        pics = f" No pictures ({e})."

    L_ = [f"# Skipping layers per token: {model_name}, {time.strftime('%Y-%m-%d')}", "",
          f"{src}; {N} train tokens for averages and routers, {len(greedy_set)} train chunks for the budget search, "
          f"{len(held)} held-out test chunks of {CH} tokens. {platform.machine()}, torch {torch.__version__}, "
          f"{torch.get_num_threads()} threads, {res['meta']['seconds']} s.{pics}", "",
          f"Full model, held out: perplexity {base['ppl']}.", "",
          "## Perplexity at each share of the layer work (held out)", "",
          "| Layer work (target) | Whole layers for every token | Size router | Random tokens | Push router, same budget | "
          "Random, same budget | Ceiling, same budget |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        L_.append(f"| {r['target']:.1%} | {r['static']['ppl']} | {r['size']['ppl']} ({r['size']['share']:.1%}) | "
                  f"{r['random_own']['ppl']} | {r['push_same']['ppl']} ({r['push_same']['share']:.1%}) | "
                  f"{r['random_same']['ppl']} | {r['ceiling_same']['ppl']} |")
    L_ += ["", "Routers' thresholds are set on train text, so their share on held-out text can differ a little: it is "
           "shown in brackets.", "", "## Budgets found on train text", "",
           f"- Whole layers, in the order removed: {[h_['cut'] for h_ in budgets['static'][1:]]}"]
    for r in rows:
        L_.append(f"- {r['target']:.1%}: size router {r['rates']['size']}; random {r['rates']['random']}")
    L_ += ["", f"## At {s3['share']:.1%}: visible or invisible, mean fill or nothing", "",
           f"- Size router, skipped tokens visible: {s3['visible']['ppl']}; invisible: {s3['invisible']['ppl']} "
           f"(share {s3['invisible']['share']:.1%})",
           f"- Random tokens, mean fill: {s3['random_mean_fill']['ppl']}; nothing added: {s3['random_no_fill']['ppl']}", "",
           "## Name swaps and capitals (accuracy)", "", f"- Full model: {s4['full']}"]
    for k_, v in s4.items():
        if k_ != "full":
            L_.append(f"- {float(k_):.1%}: {v}")
    L_ += ["", "## Cost", "", "| Variant | Multiply-adds per token | " + " | ".join(f"ms, {t}" for t in timing) + " |",
           "|---|---|" + "---|" * len(timing)]
    for p in plans:
        L_.append(f"| {p} | {cost[p]['total'] / 1e6:.1f} M | " + " | ".join(str(timing[t][p]) for t in timing) + " |")
    L_ += ["", f"## Tokens (size router at {s3['share']:.1%})", "",
           "- Fewest layers: " + ", ".join(f"{w!r} {v}" for w, v, _ in tokens["fewest"][:12]),
           "- Most layers: " + ", ".join(f"{w!r} {v}" for w, v, _ in tokens["most"][:12]),
           "- By kind (average layers, tokens): " + ", ".join(f"{k_} {v[0]} ({v[1]})" for k_, v in tokens["by_kind"].items()),
           "", "## Router quality (rank correlation with the true value, per layer, on the budget-search text)", "",
           f"- size: {quality['size']}", f"- push: {quality['push']}",
           f"- true size vs true push: {quality['size_vs_push_truth']}", ""]
    (out / "RESULTS.md").write_text("\n".join(L_))
    print((out / "RESULTS.md").read_text())


if __name__ == "__main__":
    main()

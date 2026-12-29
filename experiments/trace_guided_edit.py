"""Can what traces measure make GPT-2 small cheaper, or more accurate? Compared against blind baselines.

Test suites (each with a train split used to choose what to change, and held-out splits used only to measure):
- IOI (Wang et al. 2022): "When Mary and John went to the store, John gave a drink to" -> " Mary". 4 train
  templates and 4 held-out templates, names drawn at random, either name order. Metric: logit(right) - logit(wrong).
- Capital cities: "The capital of France is" -> " Paris". Countries split 60/40 into train and held-out; 3 train
  templates and 2 held-out templates. Correct = the capital's first token is the model's top next token.
- General text: wikitext-2 (test split) in 128-token chunks; a train set for averages and scores, a separate
  held-out set for perplexity, to show damage to everything the tests don't cover.

Trace scores (model_terrarium.edit.scores): per prompt, (activation - its average) . gradient of the metric, summed over
positions, for every head, MLP neuron and layer. This is the push `model-terrarium links` records, measured against the
average instead of zero. "Task" scores use the IOI and capitals train prompts; "general" scores use the text train
chunks. Importance = mean absolute score. Before using them, the head and layer scores are checked against real
mean ablation, one part at a time.

Pre-registered comparisons (reported whatever the outcome):
Cheaper. Parts are removed for real (model_terrarium.edit.Pruned folds a removed part's average output into a bias, so
the matrices shrink), least important first, at several fractions:
  C1. heads, MLP neurons and whole layers ranked by task trace scores vs random (3 seeds) vs weight magnitude:
      held-out IOI accuracy and logit difference, held-out capitals accuracy.
  C2. the same removals ranked by general trace scores: held-out perplexity; and how task-ranked removal compares on
      perplexity (expected: it keeps the tests and loses general text, a trade-off, not a free saving).
  C3. early exit: the smallest number of layers whose train accuracy (read out with the logit lens) is within 1
      point of the full model, then measured on held-out splits. Parameters used and CPU time are reported for all.
More accurate (capitals):
  A1. fine-tune only the 2 MLP layers that traces say are most involved in recalling capitals (train prompts), with
      everything else frozen, vs the 2 least involved, vs 2 random MLP layers, vs the whole model. Same data, steps,
      batch and learning rate; 3 seeds. Measured on train facts in held-out templates (same facts, new wording),
      held-out countries, IOI and perplexity (side effects). Expected: wording generalises, new countries mostly
      don't, because fine-tuning on France cannot teach the capital of Kenya.
  A2. steering: add (mean residual stream of correctly answered train prompts - of wrongly answered ones) at the last
      position before one layer; layer and scale chosen on train only. Same held-out measures, plus perplexity with
      the vector added at every position (the worst case for side effects).

Writes results.json and RESULTS.md to --out.
"""
import argparse
import json
import math
import platform
import random
import sys
import time
from pathlib import Path

import torch

from model_terrarium import edit

IOI_TRAIN = [
    "When{A} and{B} went to the store,{S} gave a drink to",
    "When{A} and{B} went to the park,{S} gave a ball to",
    "After{A} and{B} went to the office,{S} gave a book to",
    "While{A} and{B} were working at the house,{S} gave a key to",
]
IOI_HELD = [
    "Then,{A} and{B} had a long argument. Afterwards,{S} said to",
    "When{A} and{B} got a snack at the cafe,{S} decided to give it to",
    "Friends{A} and{B} found a necklace at the beach.{S} gave it to",
    "After the lunch,{A} and{B} went to the garden.{S} gave a flower to",
]
NAMES = [" Mary", " John", " Tom", " James", " Dan", " Sarah", " Paul", " Kate", " Mark", " Anna", " Lisa", " David",
         " Emma", " Peter", " Jack", " Alice", " Michael", " Laura", " Steven", " Rachel", " George", " Amy", " Robert",
         " Emily", " Brian", " Helen", " Kevin", " Linda", " Eric", " Susan", " Adam", " Jessica"]
CAPITALS = [
    ("France", "Paris"), ("Germany", "Berlin"), ("Italy", "Rome"), ("Spain", "Madrid"), ("Portugal", "Lisbon"),
    ("Russia", "Moscow"), ("Japan", "Tokyo"), ("China", "Beijing"), ("Egypt", "Cairo"), ("Greece", "Athens"),
    ("Turkey", "Ankara"), ("Poland", "Warsaw"), ("Austria", "Vienna"), ("Hungary", "Budapest"),
    ("Sweden", "Stockholm"), ("Norway", "Oslo"), ("Finland", "Helsinki"), ("Denmark", "Copenhagen"),
    ("Ireland", "Dublin"), ("Belgium", "Brussels"), ("the Netherlands", "Amsterdam"), ("Switzerland", "Bern"),
    ("the Czech Republic", "Prague"), ("Romania", "Bucharest"), ("Bulgaria", "Sofia"), ("Serbia", "Belgrade"),
    ("Croatia", "Zagreb"), ("Belarus", "Minsk"), ("Lithuania", "Vilnius"), ("Latvia", "Riga"),
    ("Estonia", "Tallinn"), ("Iceland", "Reykjavik"), ("Canada", "Ottawa"), ("Cuba", "Havana"),
    ("Jamaica", "Kingston"), ("Peru", "Lima"), ("Chile", "Santiago"), ("Colombia", "Bogota"),
    ("Venezuela", "Caracas"), ("Ecuador", "Quito"), ("Uruguay", "Montevideo"), ("Paraguay", "Asuncion"),
    ("Brazil", "Brasilia"), ("Australia", "Canberra"), ("Indonesia", "Jakarta"), ("Thailand", "Bangkok"),
    ("Vietnam", "Hanoi"), ("the Philippines", "Manila"), ("Pakistan", "Islamabad"), ("Afghanistan", "Kabul"),
    ("Iran", "Tehran"), ("Iraq", "Baghdad"), ("Syria", "Damascus"), ("Lebanon", "Beirut"), ("Jordan", "Amman"),
    ("Saudi Arabia", "Riyadh"), ("Qatar", "Doha"), ("Oman", "Muscat"), ("Kenya", "Nairobi"), ("Nigeria", "Abuja"),
    ("Ghana", "Accra"), ("Senegal", "Dakar"), ("Morocco", "Rabat"), ("Algeria", "Algiers"), ("Tunisia", "Tunis"),
    ("Libya", "Tripoli"), ("Sudan", "Khartoum"), ("Uganda", "Kampala"), ("Tanzania", "Dodoma"),
    ("Zimbabwe", "Harare"), ("Zambia", "Lusaka"), ("Angola", "Luanda"), ("Mozambique", "Maputo"),
    ("South Korea", "Seoul"), ("North Korea", "Pyongyang"), ("Mongolia", "Ulaanbaatar"), ("Nepal", "Kathmandu"),
    ("Bangladesh", "Dhaka"), ("Laos", "Vientiane"), ("Kazakhstan", "Astana"), ("Uzbekistan", "Tashkent"),
    ("Armenia", "Yerevan"), ("Azerbaijan", "Baku"), ("Cyprus", "Nicosia"), ("Malta", "Valletta"),
    ("Albania", "Tirana"), ("Slovakia", "Bratislava"), ("Slovenia", "Ljubljana"), ("New Zealand", "Wellington"),
    ("Fiji", "Suva"), ("Nicaragua", "Managua"), ("Honduras", "Tegucigalpa"), ("the Bahamas", "Nassau"),
    ("Taiwan", "Taipei"), ("Rwanda", "Kigali"), ("Somalia", "Mogadishu"), ("Mali", "Bamako"), ("Niger", "Niamey"),
    ("Botswana", "Gaborone"), ("Namibia", "Windhoek"), ("Bhutan", "Thimphu"), ("Kyrgyzstan", "Bishkek"),
    ("Tajikistan", "Dushanbe"), ("the United Kingdom", "London"), ("Scotland", "Edinburgh"), ("Wales", "Cardiff"),
]
FACT_TRAIN = ["The capital of {C} is", "{C}'s capital city is", "The capital city of {C} is"]
FACT_HELD = ["The government of {C} is based in the city of", "{C} has its capital in"]

HEAD_FRACS = [0.1, 0.2, 0.3, 0.5, 0.7, 0.9]
NEURON_FRACS = [0.1, 0.25, 0.5, 0.75, 0.9]
LAYER_COUNTS = [1, 2, 3, 4, 6]
SEEDS = [0, 1, 2]


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def fmt(t, **k):
    return t.format(**k).lstrip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tiny", action="store_true", help="check the code on a tiny random model (results mean nothing)")
    ap.add_argument("--ioi", type=int, default=200, help="IOI prompts per split")
    ap.add_argument("--text-train", type=int, default=32, help="128-token text chunks for averages and scores")
    ap.add_argument("--text-held", type=int, default=32, help="128-token text chunks for held-out perplexity")
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--lr", type=float, default=1e-4)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    torch.set_grad_enabled(False)
    rng = random.Random(0)

    # ---- model and general text first, so a missing download fails in seconds
    if a.tiny:
        from model_terrarium.testing import tiny_lens
        model, model_name = tiny_lens(layers=4, d_model=64).model, "tiny"
        a.ioi, a.text_train, a.text_held, a.steps = 24, 4, 4, 5
        g = torch.Generator().manual_seed(0)
        text_ids = torch.randint(1, model.cfg.d_vocab, (128 * 8,), generator=g).tolist()
        bos = 0
    else:
        from transformer_lens import HookedTransformer
        model, model_name = HookedTransformer.from_pretrained("gpt2-small", device="cpu"), "gpt2-small"
        try:
            from datasets import load_dataset
            ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        except Exception as e:  # noqa: BLE001
            sys.exit(f"could not load wikitext-2 for the perplexity check: {e}")
        text = "".join(t for t in ds["text"] if t.strip())
        text_ids = model.tokenizer(text[:2_000_000])["input_ids"]
        bos = model.tokenizer.bos_token_id
    model.eval()
    cfg = model.cfg
    nL, nH, dM = cfg.n_layers, cfg.n_heads, cfg.d_mlp
    log(f"loaded {model_name} in {time.time() - t0:.0f}s; {len(text_ids)} text tokens")
    CH = min(128, cfg.n_ctx)                 # tokens per text chunk, BOS included
    need = (CH - 1) * (a.text_train + a.text_held)
    if len(text_ids) < need:
        sys.exit(f"only {len(text_ids)} text tokens, need {need}")
    chunks = [torch.tensor([bos] + text_ids[i * (CH - 1):(i + 1) * (CH - 1)]) for i in range(a.text_train + a.text_held)]
    text_train, text_held = chunks[:a.text_train], chunks[a.text_train:]

    # ---- task prompts
    def single(t):
        try:
            return int(model.to_single_token(t))
        except Exception:  # noqa: BLE001
            return None

    names = [n for n in NAMES if single(n) is not None]
    if len(names) < 8:
        sys.exit(f"only {len(names)} single-token names")

    def ioi_set(templates, n):
        rows = []
        for i in range(n):
            tpl = templates[i % len(templates)]
            x, y = rng.sample(names, 2)
            if rng.random() < 0.5:   # the repeated name is the second one: answer the first
                p, right, wrong = fmt(tpl, A=x, B=y, S=y), x, y
            else:                    # the repeated name is the first one: answer the second
                p, right, wrong = fmt(tpl, A=x, B=y, S=x), y, x
            rows.append({"prompt": p, "toks": model.to_tokens(p)[0], "right": single(right), "wrong": single(wrong)})
        return rows

    ioi_train, ioi_held = ioi_set(IOI_TRAIN, a.ioi), ioi_set(IOI_HELD, a.ioi)
    caps = [(c, k) for c, k in CAPITALS if single(" " + k) is not None or a.tiny]
    order = list(range(len(caps))); random.Random(1).shuffle(order)
    n_tr = int(round(0.6 * len(caps)))
    tr_c, ho_c = [caps[i] for i in order[:n_tr]], [caps[i] for i in order[n_tr:]]

    def fact_set(countries, templates):
        rows = []
        for c, k in countries:
            for tpl in templates:
                p = fmt(tpl, C=c)
                ans = single(" " + k) if single(" " + k) is not None else int(model.to_tokens(" " + k)[0, 1])
                rows.append({"prompt": p, "toks": model.to_tokens(p)[0], "ans": ans, "country": c})
        return rows

    facts = {"train": fact_set(tr_c, FACT_TRAIN), "held_templates": fact_set(tr_c, FACT_HELD),
             "held_countries": fact_set(ho_c, FACT_TRAIN), "held_both": fact_set(ho_c, FACT_HELD)}
    facts_held_all = facts["held_templates"] + facts["held_countries"] + facts["held_both"]
    log(f"{len(names)} names, {len(caps)} single-token capitals ({len(tr_c)} train, {len(ho_c)} held-out countries)")

    def batches(rows, bs=32):
        for i in range(0, len(rows), bs):
            part = rows[i:i + bs]
            toks, last = edit.pad([r["toks"] for r in part])
            yield part, toks, last

    # ---- evaluation, with any forward function (TransformerLens or edit.Pruned)
    def ioi_eval(fwd, rows, steer_last=None):
        lds = []
        for part, toks, last in batches(rows):
            lg = fwd(toks, steer_last(last) if steer_last else None)
            idx = torch.arange(len(part))
            r = torch.tensor([p["right"] for p in part]); w = torch.tensor([p["wrong"] for p in part])
            lds.append(lg[idx, last, r] - lg[idx, last, w])
        ld = torch.cat(lds)
        return {"acc": round(float((ld > 0).float().mean()), 4), "ld": round(float(ld.mean()), 4)}

    def facts_eval(fwd, rows, steer_last=None):
        hit = []
        for part, toks, last in batches(rows):
            lg = fwd(toks, steer_last(last) if steer_last else None)
            top = lg[torch.arange(len(part)), last].argmax(-1)
            hit.append(top == torch.tensor([p["ans"] for p in part]))
        return round(float(torch.cat(hit).float().mean()), 4)

    def ppl(fwd, chs, steer_all=None):
        tot, n = 0.0, 0
        for i in range(0, len(chs), 8):
            toks = torch.stack(chs[i:i + 8])
            lg = fwd(toks, steer_all)
            ce = torch.nn.functional.cross_entropy(lg[:, :-1].reshape(-1, lg.shape[-1]), toks[:, 1:].reshape(-1),
                                                   reduction="sum")
            tot += float(ce); n += toks[:, 1:].numel()
        return round(math.exp(tot / n), 3)

    lat_in = torch.stack(text_held[:1])[:, :min(64, CH)]

    def evaluate(P, steer_last=None, steer_all=None, with_latency=True):
        fwd = lambda t, s: P(t, s)  # noqa: E731
        res = {"ioi": ioi_eval(fwd, ioi_held, steer_last), "facts": facts_eval(fwd, facts_held_all, steer_last),
               "ppl": ppl(fwd, text_held, steer_all), "params": P.params()}
        if with_latency:
            res["ms"] = round(P.latency_ms(lat_in, reps=7), 2)
        return res

    full = edit.Pruned(model)
    with torch.no_grad():
        chk = model(lat_in)
    assert torch.allclose(full(lat_in), chk, atol=1e-3), "plain forward pass does not match TransformerLens"
    base = evaluate(full)
    base["facts_cells"] = {k: facts_eval(lambda t, s: full(t, s), v) for k, v in facts.items()}
    base["ioi_train"] = ioi_eval(lambda t, s: full(t, s), ioi_train)
    log("full model:", json.dumps(base))

    # ---- averages and trace scores
    ref_batches = [(t, l) for _, t, l in batches(ioi_train + facts["train"])]
    ref_batches += [(torch.stack(text_train[i:i + 8]), torch.full((len(text_train[i:i + 8]),), CH - 1))
                    for i in range(0, len(text_train), 8)]
    ref = edit.means(model, ref_batches)

    def task_scores(rows, kind):
        acc = {"head": [], "neuron": [], "layer": []}
        for part, toks, last in batches(rows, 16):
            if kind == "ioi":
                r = torch.tensor([p["right"] for p in part]); w = torch.tensor([p["wrong"] for p in part])
                metric = lambda lg, t, l, r=r, w=w: lg[torch.arange(len(l)), l, r] - lg[torch.arange(len(l)), l, w]  # noqa: E731
            else:
                ans = torch.tensor([p["ans"] for p in part])
                metric = lambda lg, t, l, ans=ans: lg[torch.arange(len(l)), l].log_softmax(-1)[torch.arange(len(l)), ans]  # noqa: E731
            s = edit.scores(model, [(toks, last)], metric, ref)
            for k in acc:
                acc[k].append(s[k])
        return {k: torch.cat(v) for k, v in acc.items()}

    def text_metric(lg, toks, last):
        lp = lg[:, :-1].log_softmax(-1).gather(-1, toks[:, 1:, None])[..., 0]
        return lp.mean(-1)

    t1 = time.time()
    s_ioi, s_fact = task_scores(ioi_train, "ioi"), task_scores(facts["train"], "fact")
    s_text = {"head": [], "neuron": [], "layer": []}
    for i in range(0, len(text_train), 4):
        toks = torch.stack(text_train[i:i + 4])
        s = edit.scores(model, [(toks, torch.full((len(toks),), CH - 1))], text_metric, ref)
        for k in s_text:
            s_text[k].append(s[k])
    s_text = {k: torch.cat(v) for k, v in s_text.items()}
    log(f"trace scores in {time.time() - t1:.0f}s")

    def importance(*ss):
        out = {}
        for k in ("head", "neuron", "layer"):
            parts = [s[k].abs().mean(0) for s in ss]
            out[k] = sum(p / p.sum() for p in parts)
        return out

    imp_task, imp_gen = importance(s_ioi, s_fact), importance(s_text)
    imp_facts = importance(s_fact)

    # ---- check the scores against real mean ablation, one part at a time (train prompts)
    def hook_mean_head(L, h):
        def f(z, hook):
            z = z.clone(); z[:, :, h] = ref.z[L, h]; return z
        return [(f"blocks.{L}.attn.hook_z", f)]

    def per_prompt_metric(hooks, rows, kind):
        vals = []
        for part, toks, last in batches(rows, 64):
            lg = model.run_with_hooks(toks, fwd_hooks=hooks) if hooks else model(toks)
            idx = torch.arange(len(part))
            if kind == "ioi":
                vals.append(lg[idx, last, torch.tensor([p["right"] for p in part])] -
                            lg[idx, last, torch.tensor([p["wrong"] for p in part])])
            else:
                vals.append(lg[idx, last].log_softmax(-1)[idx, torch.tensor([p["ans"] for p in part])])
        return torch.cat(vals)

    t1 = time.time()
    check = {}
    for kind, rows, s in (("ioi", ioi_train, s_ioi), ("fact", facts["train"], s_fact)):
        b0 = per_prompt_metric([], rows, kind)
        est_mean, real_mean, est_abs, real_abs = [], [], [], []
        for L in range(nL):
            for h in range(nH):
                d = b0 - per_prompt_metric(hook_mean_head(L, h), rows, kind)
                est_mean.append(float(s["head"][:, L, h].mean())); real_mean.append(float(d.mean()))
                est_abs.append(float(s["head"][:, L, h].abs().mean())); real_abs.append(float(d.abs().mean()))
        check[kind] = {"pearson_mean": _corr(est_mean, real_mean), "spearman_mean": _spearman(est_mean, real_mean),
                       "spearman_abs": _spearman(est_abs, real_abs),
                       "top10_overlap": len(set(_topk(est_abs, 10)) & set(_topk(real_abs, 10))),
                       "points": [[round(x, 5), round(y, 5)] for x, y in zip(est_abs, real_abs)],
                       "top": [{"head": f"{i // nH}.{i % nH}", "est": round(est_mean[i], 4),
                                "real": round(real_mean[i], 4)} for i in _topk(real_abs, 10)]}
    log(f"score check in {time.time() - t1:.0f}s:",
        {k: (v["spearman_abs"], v["top10_overlap"]) for k, v in check.items()})

    # ---- baselines: weight magnitude, random
    mag_head = torch.stack([torch.stack([(model.blocks[L].attn.W_V[h] @ model.blocks[L].attn.W_O[h]).norm()
                                         for h in range(nH)]) for L in range(nL)])
    mag_neur = torch.stack([model.blocks[L].mlp.W_in.norm(dim=0) * model.blocks[L].mlp.W_out.norm(dim=1)
                            for L in range(nL)])
    mag_layer = torch.stack([sum(p.norm() for n, p in model.blocks[L].named_parameters() if n.split(".")[-1]
                                 in ("W_Q", "W_K", "W_V", "W_O", "W_in", "W_out")) for L in range(nL)])
    mag = {"head": mag_head, "neuron": mag_neur, "layer": mag_layer}

    def order_of(kind, method, seed=0):
        if method.startswith("random"):
            n = {"head": nL * nH, "neuron": nL * dM, "layer": nL}[kind]
            idx = list(range(n)); random.Random(100 + seed).shuffle(idx)
            return idx
        src = {"trace_task": imp_task, "trace_general": imp_gen}.get(method)
        v = (src[kind] if src is not None else mag[kind]).flatten()
        return [int(i) for i in v.argsort()]  # least important first

    def plan_for(kind, idx):
        if kind == "layer":
            return edit.keep_plan(model, "layer", idx)
        w = nH if kind == "head" else dM
        return edit.keep_plan(model, kind, [(i // w, i % w) for i in idx])

    methods = ["trace_task", "trace_general", "magnitude"] + [f"random{s}" for s in SEEDS]
    curves = {}
    t1 = time.time()
    for kind, grid in (("head", HEAD_FRACS), ("neuron", NEURON_FRACS), ("layer", LAYER_COUNTS)):
        n = {"head": nL * nH, "neuron": nL * dM, "layer": nL}[kind]
        curves[kind] = []
        for x in grid:
            k = x if kind == "layer" else int(round(x * n))
            for mth in methods:
                seed = int(mth[6:]) if mth.startswith("random") else 0
                P = edit.Pruned(model, plan_for(kind, order_of(kind, mth, seed)[:k]), ref)
                r = evaluate(P)
                r.update(kind=kind, method=mth, removed=k, frac=round(k / n, 4))
                curves[kind].append(r)
            log(f"{kind} {x}: " + ", ".join(f"{c['method']} ioi {c['ioi']['acc']} facts {c['facts']} ppl {c['ppl']}"
                                           for c in curves[kind][-len(methods):]))
    log(f"pruning curves in {time.time() - t1:.0f}s")

    # ---- early exit: choose on train with the logit lens, measure on held-out
    exits = []
    full_train = (base["ioi_train"]["acc"] + base["facts_cells"]["train"]) / 2
    chosen = nL
    for k in range(1, nL + 1):
        P = edit.Pruned(model, edit.Plan(exit_layer=k))
        tr = (ioi_eval(lambda t, s: P(t, s), ioi_train)["acc"] + facts_eval(lambda t, s: P(t, s), facts["train"])) / 2
        row = {"layers": k, "train_acc": round(tr, 4)}
        if k >= nL // 2:
            row.update(evaluate(P))
        exits.append(row)
        if tr >= full_train - 0.01 and chosen == nL:
            chosen = k
    log(f"early exit: chosen {chosen} layers;", [(e["layers"], e["train_acc"]) for e in exits])

    # ---- more accurate: fine-tune chosen MLP layers on train capitals
    involve = imp_facts["neuron"].sum(1)            # how much each layer's MLP matters for recalling capitals
    most = [int(i) for i in involve.argsort(descending=True)[:2]]
    least = [int(i) for i in involve.argsort()[:2]]
    orig = {k: v.clone() for k, v in model.state_dict().items()}
    train_rows = facts["train"]

    def finetune(layers, seed):
        model.load_state_dict(orig)
        torch.manual_seed(seed)
        for n, p in model.named_parameters():
            p.requires_grad_(layers is None or any(n.startswith(f"blocks.{L}.mlp.") for L in layers))
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
        r = random.Random(seed)
        with torch.enable_grad():
            for step in range(a.steps):
                part = r.sample(train_rows, min(16, len(train_rows)))
                toks, last = edit.pad([p["toks"] for p in part])
                lg = model(toks)[torch.arange(len(part)), last]
                loss = torch.nn.functional.cross_entropy(lg, torch.tensor([p["ans"] for p in part]))
                opt.zero_grad(); loss.backward(); opt.step()
        for p in model.parameters():
            p.requires_grad_(False)
        P = edit.Pruned(model)
        res = {"trained_params": sum(p.numel() for p in params), "final_loss": round(float(loss), 4),
               "facts_cells": {k: facts_eval(lambda t, s: P(t, s), v) for k, v in facts.items()},
               "ioi": ioi_eval(lambda t, s: P(t, s), ioi_held), "ppl": ppl(lambda t, s: P(t, s), text_held)}
        return res

    t1 = time.time()
    ft = []
    for seed in SEEDS:
        rand = random.Random(200 + seed).sample(range(nL), 2)
        for arm, layers in (("most_involved", most), ("least_involved", least), ("random", rand), ("full", None)):
            r = finetune(layers, seed)
            r.update(arm=arm, seed=seed, layers=layers)
            ft.append(r)
            log(f"fine-tune {arm} {layers} seed {seed}: {r['facts_cells']} ppl {r['ppl']}")
    model.load_state_dict(orig)
    log(f"fine-tuning in {time.time() - t1:.0f}s")

    # ---- more accurate: steering with a direction from traced activations
    resid = {L: [] for L in range(nL)}
    right = []
    for part, toks, last in batches(train_rows):
        lg, cache = model.run_with_cache(toks, names_filter=lambda n: n.endswith("hook_resid_pre"))
        idx = torch.arange(len(part))
        right.append(lg[idx, last].argmax(-1) == torch.tensor([p["ans"] for p in part]))
        for L in range(nL):
            resid[L].append(cache[f"blocks.{L}.hook_resid_pre"][idx, last])
    right = torch.cat(right)
    steer_res = {"n_right": int(right.sum()), "n_wrong": int((~right).sum()), "grid": []}
    best = None
    if right.any() and (~right).any():
        for L in range(1, nL, 2):
            R = torch.cat(resid[L])
            d = R[right].mean(0) - R[~right].mean(0)
            for alpha in (0.5, 1.0, 2.0, 4.0):
                def steer_last(last, L=L, d=d, alpha=alpha):
                    def f(layer, x):
                        if layer != L:
                            return x
                        x = x.clone(); x[torch.arange(len(last)), last] += alpha * d; return x
                    return f
                tr = facts_eval(lambda t, s: full(t, s), train_rows, steer_last)
                steer_res["grid"].append({"layer": L, "alpha": alpha, "train_facts": tr})
                if best is None or tr > best[0]:
                    best = (tr, L, alpha, d)
        tr, L, alpha, d = best

        def steer_last(last):
            def f(layer, x):
                if layer != L:
                    return x
                x = x.clone(); x[torch.arange(len(last)), last] += alpha * d; return x
            return f

        def steer_all(layer, x):
            return x + alpha * d if layer == L else x

        fw = lambda t, s: full(t, s)  # noqa: E731
        steer_res.update(layer=L, alpha=alpha, train_facts=tr, direction_norm=round(float(d.norm()), 3),
                         facts_cells={k: facts_eval(fw, v, steer_last) for k, v in facts.items()},
                         ioi=ioi_eval(fw, ioi_held, steer_last), ppl_every_position=ppl(fw, text_held, steer_all))
    log("steering:", {k: v for k, v in steer_res.items() if k != "grid"})

    res = {"meta": {"model": model_name, "seconds": round(time.time() - t0, 1), "torch": torch.__version__,
                    "machine": platform.machine(), "ioi_per_split": a.ioi, "names": len(names),
                    "capitals": len(caps), "train_countries": [c for c, _ in tr_c],
                    "held_countries": [c for c, _ in ho_c], "text_tokens_held": (CH - 1) * len(text_held),
                    "steps": a.steps, "lr": a.lr, "fact_rows": {k: len(v) for k, v in facts.items()}},
           "base": base, "check": check, "curves": curves, "exits": exits, "exit_chosen": chosen,
           "involvement": [round(float(v), 4) for v in involve], "most": most, "least": least,
           "finetune": ft, "steering": steer_res,
           "top_task_heads": [f"{i // nH}.{i % nH}" for i in imp_task["head"].flatten().argsort(descending=True)[:15]],
           "top_general_heads": [f"{i // nH}.{i % nH}" for i in imp_gen["head"].flatten().argsort(descending=True)[:15]],
           "layer_importance": {"task": [round(float(v), 4) for v in imp_task["layer"]],
                                "general": [round(float(v), 4) for v in imp_gen["layer"]]}}
    json.dump(res, open(out / "results.json", "w"), indent=2)
    write_md(out, res)
    log(f"done in {time.time() - t0:.0f}s")


def _topk(v, k):
    return sorted(range(len(v)), key=lambda i: -v[i])[:k]


def _corr(x, y):
    t = torch.tensor([x, y], dtype=torch.float64)
    return round(float(torch.corrcoef(t)[0, 1]), 4)


def _spearman(x, y):
    rx = torch.tensor(x).argsort().argsort().double(); ry = torch.tensor(y).argsort().argsort().double()
    return round(float(torch.corrcoef(torch.stack([rx, ry]))[0, 1]), 4)


def write_md(out: Path, r: dict) -> None:
    b = r["base"]
    L = [f"# Trace-guided edits: {r['meta']['model']}", "",
         f"Ran in {r['meta']['seconds']:.0f} s on {r['meta']['machine']} (torch {r['meta']['torch']}). Held-out sets: "
         f"{r['meta']['ioi_per_split']} IOI prompts from templates never used to choose, "
         f"{sum(v for k, v in r['meta']['fact_rows'].items() if k != 'train')} capital prompts, "
         f"{r['meta']['text_tokens_held']} tokens of wikitext-2.", "",
         "## Full model", "",
         f"IOI accuracy {b['ioi']['acc']:.1%} (logit difference {b['ioi']['ld']}), capitals {b['facts']:.1%}, "
         f"perplexity {b['ppl']}, {b['params']:,} weights, {b['ms']} ms per 64-token pass.", "",
         "Capitals by cell: " + ", ".join(f"{k} {v:.1%}" for k, v in b["facts_cells"].items()), "",
         "## Do the trace scores match real mean ablation?", "",
         "| Task | Spearman (importance) | Pearson (signed effect) | Top-10 overlap |", "|---|---|---|---|"]
    for k, v in r["check"].items():
        L.append(f"| {k} | {v['spearman_abs']} | {v['pearson_mean']} | {v['top10_overlap']}/10 |")
    for kind in ("head", "neuron", "layer"):
        L += ["", f"## Removing {kind}s", "",
              "| Removed | Method | IOI acc | IOI logit diff | Capitals | Perplexity | Weights | ms |",
              "|---|---|---|---|---|---|---|---|"]
        for c in r["curves"][kind]:
            L.append(f"| {c['removed']} ({c['frac']:.0%}) | {c['method']} | {c['ioi']['acc']:.1%} | {c['ioi']['ld']} | "
                     f"{c['facts']:.1%} | {c['ppl']} | {c['params']:,} | {c['ms']} |")
    L += ["", f"## Early exit (chosen on train: {r['exit_chosen']} layers)", "",
          "| Layers run | Train acc | IOI acc | Capitals | Perplexity | ms |", "|---|---|---|---|---|---|"]
    for e in r["exits"]:
        if "ioi" in e:
            L.append(f"| {e['layers']} | {e['train_acc']:.1%} | {e['ioi']['acc']:.1%} | {e['facts']:.1%} | {e['ppl']} | "
                     f"{e['ms']} |")
    L += ["", f"## Fine-tuning (most involved MLPs {r['most']}, least involved {r['least']})", "",
          "| Arm | Seed | Layers | Trained weights | Train | Held-out wording | Held-out countries | Both | IOI acc | "
          "Perplexity |", "|---|---|---|---|---|---|---|---|---|---|"]
    for f in r["finetune"]:
        c = f["facts_cells"]
        L.append(f"| {f['arm']} | {f['seed']} | {f['layers']} | {f['trained_params']:,} | {c['train']:.1%} | "
                 f"{c['held_templates']:.1%} | {c['held_countries']:.1%} | {c['held_both']:.1%} | "
                 f"{f['ioi']['acc']:.1%} | {f['ppl']} |")
    s = r["steering"]
    L += ["", "## Steering", ""]
    if "facts_cells" in s:
        c = s["facts_cells"]
        L.append(f"Layer {s['layer']}, scale {s['alpha']} (chosen on train). Capitals: train {c['train']:.1%}, held-out "
                 f"wording {c['held_templates']:.1%}, held-out countries {c['held_countries']:.1%}, both "
                 f"{c['held_both']:.1%}. IOI with the vector added at the last position: {s['ioi']['acc']:.1%}. "
                 f"Perplexity with it added at every position: {s['ppl_every_position']}.")
    else:
        L.append("Not run: every train prompt was answered the same way, so there is no difference to take.")
    (out / "RESULTS.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()

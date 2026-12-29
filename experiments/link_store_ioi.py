"""The cross-prompt link store on IOI in GPT-2 small: record many prompts, then ask questions that span them.

Prompts: the IOI templates from ioi_patching.py with random name pairs, e.g. "When Mary and John went to the store,
John gave a drink to" (answer " Mary", wrong " John"). Metric: logit(right name) - logit(wrong name) at the last token.
Each run stores every head's estimated push, the top neurons, what the top heads read, and ablation evidence against
random controls from the same layer for the top 5 heads and neurons (model_terrarium.links). Ablation is the paper's mean
ablation by default: each head or neuron is set to its mean over 40 ABC prompts of the same template (three
different names, so no right answer). --ablation zero gives the first run's zero ablation (28 Dec, r20), which made
head 0.9 look decisive; docs/reports/2026-12-28-ioi-head-0-9.md explains why.

Then, across runs: which heads were among the top 5 pushes most often, how often zeroing them was confirmed, and how
that list compares with the published IOI circuit (Wang et al. 2022). Writes links.sqlite, results.json and
RESULTS.md to --out.
"""
import argparse
import json
import platform
import random
import time
from pathlib import Path

import torch

from model_terrarium import links
from ioi_patching import NAMES, ROLE, TEMPLATES


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--pairs", type=int, default=8, help="name pairs per template")
    ap.add_argument("--controls", type=int, default=10)
    ap.add_argument("--ablation", choices=["mean", "zero"], default="mean")
    ap.add_argument("--abc", type=int, default=40, help="ABC prompts per template for the means")
    ap.add_argument("--tiny", action="store_true", help="check the code on a tiny random model (results mean nothing)")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if a.tiny:
        from model_terrarium.testing import tiny_lens
        model, model_name, pairs = tiny_lens().model, "tiny", 1
    else:
        from transformer_lens import HookedTransformer
        model, model_name, pairs = HookedTransformer.from_pretrained("gpt2-small", device="cpu"), "gpt2-small", a.pairs
    print(f"loaded in {time.time() - t0:.0f}s", flush=True)
    names = []
    for n in NAMES:
        try:
            model.to_single_token(n); names.append(n)
        except Exception:  # noqa: BLE001
            pass
    rng = random.Random(0)
    prompts = []
    for tpl in TEMPLATES:
        for _ in range(pairs):
            A, B = rng.sample(names, 2)
            prompts.append((tpl.format(A=A, B=B, S=B), A, B, tpl))
    means = {}
    if a.ablation == "mean":
        rng2 = random.Random(1)
        for tpl in TEMPLATES:
            abc = [tpl.format(A=x, B=y, S=z) for x, y, z in (rng2.sample(names, 3) for _ in range(a.abc if not a.tiny else 4))]
            means[tpl] = links.means_from(model, abc)
    db = out / "links.sqlite"
    if db.exists():
        db.unlink()
    store = links.Store(str(db))
    t1 = time.time()
    for i, (p, right, wrong, tpl) in enumerate(prompts):
        links.record(store, model, p, answer=right, wrong=wrong, model_name=model_name, controls=a.controls, seed=i,
                     means=means.get(tpl), tags=f"ablation={a.ablation}")
        print(f"[{i + 1}/{len(prompts)}] {p!r}", flush=True)
    secs = time.time() - t1

    runs = [dict(r) for r in store.db.execute("SELECT id, prompt, answer, answer_prob, top_token, metric_value FROM runs")]
    correct = sum(1 for r in runs if r["top_token"] == r["answer"])
    heads = store.top_components("head", top=5, limit=15)
    neurons = store.top_components("neuron", top=5, limit=8)
    best = heads[0]["name"] if heads else None
    best_runs = store.runs_for(best, top=5) if best else []
    example = store.run_view(1, top=5)
    res = {"meta": {"model": model_name, "prompts": len(prompts), "seconds": round(time.time() - t0, 1),
                    "seconds_recording": round(secs, 1), "torch": torch.__version__, "machine": platform.machine()},
           "correct": correct, "heads": heads, "neurons": neurons, "best": best, "best_runs": best_runs,
           "example": example}
    json.dump(res, open(out / "results.json", "w"), indent=2, default=str)
    store.close()

    role = lambda n: ROLE.get(n.split()[1], "—") if n.startswith("head ") else "—"  # noqa: E731
    L = [f"# The link store on IOI: {model_name}", "",
         f"{len(prompts)} prompts from {len(TEMPLATES)} templates, recorded in {secs:.0f} s on {platform.machine()} "
         f"({secs / max(len(prompts), 1):.1f} s per prompt, including {a.controls} control ablations for each of the "
         f"top 5 heads and neurons). The model's top token is the right name in {correct} of {len(prompts)}. "
         "Layers and heads count from 0, as in TransformerLens.", "",
         "## Heads that decided the answer most often", "",
         f"Counted when a head was among the 5 biggest estimated effects of {a.ablation}-ablating it on logit(right) - "
         "logit(wrong), of either sign: a negative push works against the right name. Confirmed = ablating it dropped "
         "the logit difference more than every random control from the same layer and by more than 3x their mean, so "
         "only heads that help can be confirmed.", "",
         "| Head | Runs in the top 5 | Mean push | Tested | Confirmed | Mean drop when ablated | Published role |",
         "|---|---|---|---|---|---|---|"]
    for h in heads:
        md = f"{h['mean_drop']:.2f}" if h["mean_drop"] is not None else "—"
        L.append(f"| {h['name']} | {h['top_runs']} of {h['runs']} | {h['mean_push']:+.3f} | {h['tested']} | {h['confirmed']} | {md} | {role(h['name'])} |")
    L += ["", "## Neurons that pushed most often", "", "| Neuron | Runs in the top 5 | Mean push | Tested | Confirmed |",
          "|---|---|---|---|---|"]
    L += [f"| {n['name']} | {n['top_runs']} | {n['mean_push']:+.3f} | {n['tested']} | {n['confirmed']} |" for n in neurons]
    if best:
        L += ["", f"## Every run where {best} was in the top 5 or tested", "", "| Run | Prompt | Push rank | Drop when ablated | Verdict |", "|---|---|---|---|---|"]
        for r in best_runs:
            d = f"{r['drop_']:.2f}" if r["drop_"] is not None else "—"
            v = (r["verdict"] or "—").split(":")[0]
            L.append(f"| {r['run_id']} | {r['prompt']} | {r['rank']} | {d} | {v} |")
    L += ["", "## One run as linked objects", "", f"Prompt: `{example['prompt']}`, answer {example['answer']!r} "
          f"({example['answer_prob'] * 100:.1f}%), logit difference {example['metric_value']:.2f}.", "",
          "| Head | Push | Reads (share) | Drop when ablated | Controls (mean) | Verdict |", "|---|---|---|---|---|---|"]
    for c in example["components"].get("head", []):
        rd = ", ".join(f"{x['token'].strip() or '·'} {x['share'] * 100:.0f}%" for x in c["reads"]) or "—"
        e = c.get("confirmed_by")
        L.append(f"| {c['component']} | {c['pushes_toward']:+.3f} | {rd} | {e['drop']:.2f} | {e['control_mean']:.2f} | {e['verdict'].split(':')[0]} |"
                 if e else f"| {c['component']} | {c['pushes_toward']:+.3f} | {rd} | — | — | — |")
    L += ["", "## Caveats", "",
          f"- Push is a first-order estimate of {a.ablation}-ablating a component. Heads that only matter together, or "
          "that backup heads replace, are missed one at a time; path patching would separate direct from indirect effects.",
          "- A head's attention share says where it reads from, not what it copies.",
          f"- {len(prompts)} prompts; the published work used hundreds.", "",
          "Query the file yourself: `model-terrarium links top --db links.sqlite`, `model-terrarium links component \"head 9.9\" "
          "--db links.sqlite`, `model-terrarium links run 1 --db links.sqlite`.", ""]
    (out / "RESULTS.md").write_text("\n".join(L))
    print((out / "RESULTS.md").read_text())


if __name__ == "__main__":
    main()

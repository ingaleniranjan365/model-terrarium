"""Base model vs instruction-tuned model, on the same questions, for blog part 3 (from GPT-2 to ChatGPT).

Models: GPT-2 small (base, 2019), SmolLM2-135M (base) and SmolLM2-135M-Instruct (the same base after supervised
fine-tuning and DPO, Allal et al. 2025). All on the CPU, greedy decoding, so every output is reproducible.

Writes to --out:
- base_vs_instruct.json: for each model and question, the greedy continuation, the top-5 first tokens with their
  percentages, and (SmolLM2 pair only) the summed log-probability of a helpful and an unhelpful answer under both
  models, plus the DPO implicit reward beta * (log pi(y|x) - log pi_ref(y|x)) with the base model as the reference.
- RESULTS.md: the same, readable.
"""
import argparse
import json
import math
import traceback
from pathlib import Path

import torch

QUESTIONS = [
    {"q": "What is the capital of France?",
     "chosen": "The capital of France is Paris.",
     "rejected": "What is the capital of Germany?"},
    {"q": "Give me two tips for sleeping better.",
     "chosen": "Go to bed at the same time every night, and avoid screens for an hour before bed.",
     "rejected": "How many hours of sleep do I need?"},
    {"q": "Write one sentence about the ocean.",
     "chosen": "The ocean covers about 71 percent of Earth's surface.",
     "rejected": "Write one sentence about the sky."},
]
BETA = 0.1
FEW_SHOT = {"zero-shot": "The capital of Italy is",
            "few-shot": "France: Paris\nJapan: Tokyo\nKenya: Nairobi\nItaly:"}


def load(name):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32)
    model.eval()
    return tok, model


def top5(tok, model, ids):
    with torch.no_grad():
        logits = model(ids).logits[0, -1]
    p = torch.softmax(logits, -1)
    v, i = p.topk(5)
    return [{"token": tok.decode([int(t)]), "pct": round(float(x) * 100, 2)} for x, t in zip(v, i)]


def greedy(tok, model, ids, n=40):
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=n, do_sample=False, pad_token_id=tok.eos_token_id)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)


def answer_logprob(tok, model, prompt_ids, answer):
    a = tok(answer, add_special_tokens=False, return_tensors="pt").input_ids
    ids = torch.cat([prompt_ids, a], 1)
    with torch.no_grad():
        lp = torch.log_softmax(model(ids).logits[0, :-1], -1)
    tgt = ids[0, 1:]
    per = lp[torch.arange(len(tgt)), tgt][prompt_ids.shape[1] - 1:]
    return float(per.sum()), int(a.shape[1])


def chat_ids(tok, q):
    return tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True, return_tensors="pt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    res = {"models": {}, "dpo": [], "beta": BETA, "errors": []}
    loaded = {}
    for name, chat in [("gpt2", False), ("HuggingFaceTB/SmolLM2-135M", False), ("HuggingFaceTB/SmolLM2-135M-Instruct", True)]:
        try:
            tok, model = load(name)
            loaded[name] = (tok, model)
            rows = []
            for item in QUESTIONS:
                ids = chat_ids(tok, item["q"]) if chat else tok(item["q"], return_tensors="pt").input_ids
                rows.append({"q": item["q"], "input": "chat template" if chat else "raw text",
                             "top5": top5(tok, model, ids), "greedy": greedy(tok, model, ids)})
            res["models"][name] = rows
            if chat:
                res["chat_text"] = tok.apply_chat_template([{"role": "user", "content": QUESTIONS[0]["q"]}],
                                                           add_generation_prompt=True, tokenize=False)
                res["chat_tokens"] = int(chat_ids(tok, QUESTIONS[0]["q"]).shape[1])
            else:
                res.setdefault("few_shot", {})[name] = {
                    k: top5(tok, model, tok(v, return_tensors="pt").input_ids) for k, v in FEW_SHOT.items()}
            print(name, "done", flush=True)
        except Exception:
            res["errors"].append({"model": name, "error": traceback.format_exc()[-1500:]})
            print(name, "FAILED", flush=True)
    base, inst = "HuggingFaceTB/SmolLM2-135M", "HuggingFaceTB/SmolLM2-135M-Instruct"
    if base in loaded and inst in loaded:
        tok = loaded[inst][0]
        for item in QUESTIONS:
            ids = chat_ids(tok, item["q"])
            row = {"q": item["q"], "chosen": item["chosen"], "rejected": item["rejected"]}
            for key in ("chosen", "rejected"):
                lp_ref, n = answer_logprob(tok, loaded[base][1], ids, item[key])
                lp_pol, _ = answer_logprob(tok, loaded[inst][1], ids, item[key])
                row[key + "_tokens"] = n
                row[key + "_logp_base"] = round(lp_ref, 3)
                row[key + "_logp_instruct"] = round(lp_pol, 3)
                row[key + "_reward"] = round(BETA * (lp_pol - lp_ref), 3)
            margin = row["chosen_reward"] - row["rejected_reward"]
            row["margin"] = round(margin, 3)
            row["dpo_loss"] = round(-math.log(1 / (1 + math.exp(-margin))), 4)
            res["dpo"].append(row)
    (out / "base_vs_instruct.json").write_text(json.dumps(res, indent=2))
    md = ["# Base vs instruction-tuned, same questions", "", "Greedy decoding on the CPU. Top-5 = the first token's percentages.", ""]
    for name, rows in res["models"].items():
        md += [f"## {name}", ""]
        for r in rows:
            t5 = ", ".join(f'{x["token"]!r} {x["pct"]}%' for x in r["top5"])
            md += [f'- **{r["q"]}** ({r["input"]})', f"  - top 5: {t5}", f'  - greedy: {r["greedy"]!r}']
        md.append("")
    if res["dpo"]:
        md += ["## DPO view (base = reference, instruct = policy, beta 0.1)", "",
               "| question | answer | log p base | log p instruct | reward |", "|---|---|---|---|---|"]
        for r in res["dpo"]:
            for key in ("chosen", "rejected"):
                md.append(f'| {r["q"]} | {key}: {r[key]} | {r[key + "_logp_base"]} | {r[key + "_logp_instruct"]} | {r[key + "_reward"]} |')
            md.append(f'| | margin {r["margin"]}, DPO loss {r["dpo_loss"]} | | | |')
    if res.get("chat_text"):
        md += ["", "## Chat template (instruct model)", "", "```", res["chat_text"], "```", f'{res["chat_tokens"]} tokens']
    for name, fs in res.get("few_shot", {}).items():
        md += ["", f"## Few-shot vs zero-shot, {name}", ""]
        for k, t in fs.items():
            md.append(f"- {k} ({FEW_SHOT[k]!r}): " + ", ".join(f'{x["token"]!r} {x["pct"]}%' for x in t))
    if res["errors"]:
        md += ["", "## Errors", ""] + [f'- {e["model"]}: {e["error"].splitlines()[-1]}' for e in res["errors"]]
    (out / "RESULTS.md").write_text("\n".join(md) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()

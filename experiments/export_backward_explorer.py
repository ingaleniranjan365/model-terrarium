"""Export one real training-style backward pass through GPT-2 small, for the interactive backward-pass explorer.

Same text and loss as export_backward_ioi.py: the IOI sentence ending with its answer, loss = average next-token
cross-entropy over every position. Saves the slope (gradient of the loss) at every place the forward-pass explorer
shows a value:
  residgrad  [13, T, 768]   slope on each token's residual-stream vector entering layers 1..12, then after layer 12
  patgrad    [12, 12, T, T] slope on each head's attention pattern (signed: + means the loss wants less of that link)
  pattern    [12, 12, T, T] the attention patterns themselves, for context
  mlpgrad    [12, T, 3072]  slope on each MLP neuron's output (after GELU), per token (signed)
  headw      [12, 12]       size of each head's weight slopes (W_Q, W_K, W_V, W_O)
  neuronw    [12, 3072]     size of each neuron's weight slopes (its W_in column and W_out row)
plus per-position loss, the probability given to each right next token, and the top 3 guesses at each position.
Arrays are float16, base64, row-major. Writes data.json and RESULTS.md to --out.
"""
import argparse
import base64
import json
import time
from pathlib import Path

import numpy as np
import torch

PROMPT = "When Mary and John went to the store, John gave a drink to Mary"


def b64(t) -> str:
    return base64.b64encode(t.detach().float().cpu().numpy().astype(np.float16).tobytes()).decode()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tiny", action="store_true")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if a.tiny:
        from model_terrarium.testing import tiny_lens
        model = tiny_lens().model
    else:
        from transformer_lens import HookedTransformer
        model = HookedTransformer.from_pretrained("gpt2-small", device="cpu")
    cfg = model.cfg
    toks = model.to_tokens(PROMPT); strs = model.to_str_tokens(PROMPT); T = toks.shape[1]
    grads, fwd = {}, {}

    def keep_grad(key):
        def f(g, hook):
            grads[key] = g[0].detach().clone()
        return f

    def keep_fwd(key):
        def f(x, hook):
            fwd[key] = x[0].detach().clone()
        return f

    model.reset_hooks()
    for L in range(cfg.n_layers):
        model.add_hook(f"blocks.{L}.hook_resid_pre", keep_grad(f"resid{L}"), dir="bwd")
        model.add_hook(f"blocks.{L}.attn.hook_pattern", keep_grad(f"pat{L}"), dir="bwd")
        model.add_hook(f"blocks.{L}.attn.hook_pattern", keep_fwd(f"pat{L}"), dir="fwd")
        model.add_hook(f"blocks.{L}.mlp.hook_post", keep_grad(f"mlp{L}"), dir="bwd")
    model.add_hook(f"blocks.{cfg.n_layers - 1}.hook_resid_post", keep_grad("resid_final"), dir="bwd")
    model.zero_grad(set_to_none=True)
    with torch.enable_grad():
        logits = model(toks)
        logp = torch.log_softmax(logits[0, :-1].float(), -1)
        tgt = toks[0, 1:]
        per_pos = -logp.gather(1, tgt[:, None])[:, 0]
        loss = per_pos.mean()
        loss.backward()
    model.reset_hooks()
    dec = (lambda i: model.tokenizer.decode([int(i)])) if not a.tiny else (lambda i: str(int(i)))
    top3 = []
    for p in range(T - 1):
        tp = logp[p].exp().topk(3)
        top3.append([[dec(i), round(float(v), 4)] for v, i in zip(tp.values, tp.indices)])
    residgrad = torch.stack([grads[f"resid{L}"] for L in range(cfg.n_layers)] + [grads["resid_final"]])
    patgrad = torch.stack([grads[f"pat{L}"] for L in range(cfg.n_layers)])
    pattern = torch.stack([fwd[f"pat{L}"] for L in range(cfg.n_layers)])
    mlpgrad = torch.stack([grads[f"mlp{L}"] for L in range(cfg.n_layers)])
    headw, neuronw, totals = [], [], []
    for L in range(cfg.n_layers):
        at, m = model.blocks[L].attn, model.blocks[L].mlp
        h = (at.W_Q.grad.pow(2).sum((1, 2)) + at.W_K.grad.pow(2).sum((1, 2)) + at.W_V.grad.pow(2).sum((1, 2))
             + at.W_O.grad.pow(2).sum((1, 2))).sqrt()
        n = (m.W_in.grad.pow(2).sum(0) + m.W_out.grad.pow(2).sum(1)).sqrt()
        headw.append(h); neuronw.append(n)
        totals.append({"attn": float(h.pow(2).sum().sqrt()), "mlp": float(n.pow(2).sum().sqrt())})
    data = {
        "model": "tiny (code check only)" if a.tiny else "gpt2-small", "prompt": PROMPT, "tokens": strs,
        "targets": [dec(t) for t in tgt], "cfg": {"n_layers": cfg.n_layers, "n_heads": cfg.n_heads,
                                                 "d_model": cfg.d_model, "d_mlp": cfg.d_mlp, "d_vocab": cfg.d_vocab},
        "params": int(sum(p.numel() for p in model.parameters())),
        "loss": float(loss), "per_pos_loss": per_pos.tolist(), "p_target": per_pos.neg().exp().tolist(), "top3": top3,
        "totals": totals,
        "residgrad": b64(residgrad), "patgrad": b64(patgrad), "pattern": b64(pattern), "mlpgrad": b64(mlpgrad),
        "headw": b64(torch.stack(headw)), "neuronw": b64(torch.stack(neuronw)),
        "shapes": {"residgrad": list(residgrad.shape), "patgrad": list(patgrad.shape), "pattern": list(pattern.shape),
                   "mlpgrad": list(mlpgrad.shape), "headw": [cfg.n_layers, cfg.n_heads],
                   "neuronw": [cfg.n_layers, cfg.d_mlp]},
    }
    (out / "data.json").write_text(json.dumps(data))
    size = (out / "data.json").stat().st_size
    rn = residgrad.norm(dim=-1)
    (out / "RESULTS.md").write_text("\n".join([
        f"# Backward-pass explorer export: {data['model']}", "", f"Text: `{PROMPT}`, {T} tokens. "
        f"Loss {data['loss']:.3f}. data.json is {size / 1e6:.2f} MB. Took {time.time() - t0:.0f} s.", "",
        "Size of the slope on the residual stream, summed over tokens, entering each layer (then after layer 12):", "",
        " ".join(f"{float(rn[i].sum()):.3f}" for i in range(rn.shape[0])), ""]))
    print((out / "RESULTS.md").read_text())


if __name__ == "__main__":
    main()

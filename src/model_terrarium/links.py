"""A store of what drove a model's answers, across many prompts, as linked objects with evidence.

One run (a prompt through a model) produces objects and links between them:

  objects   run (the prompt and the answer), component (an attention head L.H, an MLP neuron L.N, an expert L.E of
            a mixture-of-experts layer, or an SAE feature L:id, with Neuronpedia's label when there is one). Layers
            and heads count from 0, as in TransformerLens: head 9.9 is layer 9 (the tenth layer), head 9.
  links     pushes_toward  component -> answer: first-order estimate of how much the component moved the metric,
                           activation x gradient of the metric, summed over positions. For a head or neuron this
                           estimates the effect of zeroing it.
            reads          head -> token: the head's attention from the predicting position to an earlier token.
            confirmed_by   component -> answer, with evidence: ablate the component (zero it, or with reference
                           prompts set it to its mean over them), rerun, and measure the drop in the metric, next to
                           controls that each ablate one random other component of the same kind in the same layer.
                           Stored with the control mean and max and a p-value; the verdict says which ablation.

The metric is logit(answer) - logit(wrong) when a wrong token is given (the IOI convention), else log p(answer).

Because every run goes into one SQLite file, questions can span prompts: which heads decided the answer most often,
every run where head 9.9 was confirmed, how a component's effect varies across prompts.

Schema (SQLite):
  runs(id, prompt, model, created, position, answer, answer_prob, top_token, wrong, metric, metric_value, tags)
  components(id, model, kind ['head'|'neuron'|'feature'|'expert'], layer, idx, label)  unique (model, kind, layer, idx)
  links(id, run_id, component_id, kind ['pushes_toward'|'reads'|'confirmed_by'], value, rank,
        token, token_pos, control_mean, control_max, controls, p_value, verdict)
    pushes_toward: value = estimated effect on the metric; rank = 1 for the biggest |value| among its kind in the run
    reads:         value = attention share; token, token_pos = the token read
    confirmed_by:  value = measured drop in the metric; control_* and p_value from the random controls; verdict text

Same-layer controls and mean ablation matter for early components: zeroing a layer-0 head moves every later layer
off its usual inputs, so it can look decisive next to random heads from late layers that barely do anything (see
docs/reports/2026-12-28-ioi-head-0-9.md).

What it is not: first-order attribution and single-component ablation are cruder than path patching, a head's
attention share says where it reads, not what it copies, and feature labels are generated hypotheses.
"""
from __future__ import annotations

import datetime as _dt
import json
import random
import sqlite3
import time
from dataclasses import dataclass

import torch

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
  id INTEGER PRIMARY KEY, prompt TEXT NOT NULL, model TEXT NOT NULL, created TEXT NOT NULL, position INTEGER,
  answer TEXT, answer_prob REAL, top_token TEXT, wrong TEXT, metric TEXT, metric_value REAL, tags TEXT);
CREATE TABLE IF NOT EXISTS components (
  id INTEGER PRIMARY KEY, model TEXT NOT NULL, kind TEXT NOT NULL CHECK (kind IN ('head','neuron','feature','expert')),
  layer INTEGER NOT NULL, idx INTEGER NOT NULL, label TEXT, UNIQUE (model, kind, layer, idx));
CREATE TABLE IF NOT EXISTS links (
  id INTEGER PRIMARY KEY, run_id INTEGER NOT NULL REFERENCES runs(id), component_id INTEGER NOT NULL REFERENCES components(id),
  kind TEXT NOT NULL CHECK (kind IN ('pushes_toward','reads','confirmed_by')), value REAL, rank INTEGER,
  token TEXT, token_pos INTEGER, control_mean REAL, control_max REAL, controls INTEGER, p_value REAL, verdict TEXT);
CREATE INDEX IF NOT EXISTS links_by_component ON links(component_id, kind);
CREATE INDEX IF NOT EXISTS links_by_run ON links(run_id, kind);
"""

CAUSAL = "causal: zeroing it drops the metric more than every random control and by more than 3x their mean"
NOT_SHOWN = "not shown: the drop is not clearly bigger than zeroing random components"


def name(kind: str, layer: int, idx: int) -> str:
    if kind in ("head", "neuron", "expert"):
        return f"{kind} {layer}.{idx}"
    return f"feature L{layer}:{idx}"


def parse(spec: str) -> tuple[str, int, int]:
    """'head 9.9', 'neuron 10.2378', 'expert 5.17', 'feature L8:1234' -> (kind, layer, idx)."""
    kind, rest = spec.strip().split(None, 1)
    if kind == "feature":
        layer, idx = rest.lstrip("L").split(":")
    else:
        layer, idx = rest.split(".")
    return kind, int(layer), int(idx)


class Store:
    def __init__(self, path: str = ":memory:"):
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)

    def close(self) -> None:
        self.db.commit()
        self.db.close()

    def component(self, model: str, kind: str, layer: int, idx: int, label: str | None = None) -> int:
        self.db.execute("INSERT OR IGNORE INTO components(model, kind, layer, idx, label) VALUES (?,?,?,?,?)",
                        (model, kind, layer, idx, label))
        if label:
            self.db.execute("UPDATE components SET label=? WHERE model=? AND kind=? AND layer=? AND idx=? AND label IS NULL",
                            (label, model, kind, layer, idx))
        return self.db.execute("SELECT id FROM components WHERE model=? AND kind=? AND layer=? AND idx=?",
                               (model, kind, layer, idx)).fetchone()[0]

    def add_run(self, **r) -> int:
        cur = self.db.execute(
            "INSERT INTO runs(prompt, model, created, position, answer, answer_prob, top_token, wrong, metric, metric_value, tags)"
            " VALUES (:prompt,:model,:created,:position,:answer,:answer_prob,:top_token,:wrong,:metric,:metric_value,:tags)",
            {"tags": None, "wrong": None, **r})
        return cur.lastrowid

    def add_link(self, run_id: int, component_id: int, kind: str, value: float, **extra) -> None:
        cols = {"rank": None, "token": None, "token_pos": None, "control_mean": None, "control_max": None,
                "controls": None, "p_value": None, "verdict": None, **extra}
        self.db.execute(
            "INSERT INTO links(run_id, component_id, kind, value, rank, token, token_pos, control_mean, control_max, controls, p_value, verdict)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (run_id, component_id, kind, value, cols["rank"], cols["token"], cols["token_pos"], cols["control_mean"],
             cols["control_max"], cols["controls"], cols["p_value"], cols["verdict"]))

    # ---- queries -------------------------------------------------------------------------------------------------

    def top_components(self, kind: str = "head", top: int = 5, limit: int = 15, model: str | None = None) -> list[dict]:
        """Components ranked by how many runs had them among the `top` biggest pushes toward the answer, with how
        often an ablation confirmed them and their mean estimated and measured effect."""
        q = """
        SELECT c.kind, c.layer, c.idx, c.label,
          SUM(CASE WHEN l.kind='pushes_toward' AND l.rank<=:top THEN 1 ELSE 0 END) AS top_runs,
          AVG(CASE WHEN l.kind='pushes_toward' THEN l.value END) AS mean_push,
          SUM(CASE WHEN l.kind='confirmed_by' THEN 1 ELSE 0 END) AS tested,
          SUM(CASE WHEN l.kind='confirmed_by' AND l.verdict LIKE 'causal%' THEN 1 ELSE 0 END) AS confirmed,
          AVG(CASE WHEN l.kind='confirmed_by' THEN l.value END) AS mean_drop,
          COUNT(DISTINCT l.run_id) AS runs
        FROM links l JOIN components c ON c.id=l.component_id
        WHERE c.kind=:kind AND (:model IS NULL OR c.model=:model)
        GROUP BY c.id HAVING top_runs>0 ORDER BY top_runs DESC, confirmed DESC, ABS(mean_push) DESC LIMIT :limit"""
        return [dict(r, name=name(r["kind"], r["layer"], r["idx"])) for r in
                self.db.execute(q, {"kind": kind, "top": top, "limit": limit, "model": model})]

    def runs_for(self, spec: str, top: int = 5, model: str | None = None) -> list[dict]:
        """Every run where the component was among the top pushes or was tested, with its push, drop and verdict."""
        kind, layer, idx = parse(spec)
        q = """
        SELECT r.id AS run_id, r.prompt, r.answer, r.answer_prob,
          MAX(CASE WHEN l.kind='pushes_toward' THEN l.value END) AS push,
          MAX(CASE WHEN l.kind='pushes_toward' THEN l.rank END) AS rank,
          MAX(CASE WHEN l.kind='confirmed_by' THEN l.value END) AS drop_,
          MAX(CASE WHEN l.kind='confirmed_by' THEN l.control_mean END) AS control_mean,
          MAX(CASE WHEN l.kind='confirmed_by' THEN l.verdict END) AS verdict
        FROM links l JOIN components c ON c.id=l.component_id JOIN runs r ON r.id=l.run_id
        WHERE c.kind=? AND c.layer=? AND c.idx=? AND (? IS NULL OR c.model=?)
        GROUP BY r.id HAVING rank<=? OR drop_ IS NOT NULL ORDER BY rank, r.id"""
        return [dict(r) for r in self.db.execute(q, (kind, layer, idx, model, model, top))]

    def run_view(self, run_id: int, top: int = 8) -> dict:
        """One run as linked objects: the answer, the components that pushed it most, what each head read, and the
        evidence for each tested link."""
        r = dict(self.db.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone())
        rows = self.db.execute(
            "SELECT l.*, c.kind AS ckind, c.layer, c.idx, c.label FROM links l JOIN components c ON c.id=l.component_id"
            " WHERE l.run_id=? ORDER BY l.kind, l.rank, ABS(l.value) DESC", (run_id,)).fetchall()
        comps: dict[str, dict] = {}
        for row in rows:
            n = name(row["ckind"], row["layer"], row["idx"])
            c = comps.setdefault(n, {"component": n, "label": row["label"], "reads": []})
            if row["kind"] == "pushes_toward":
                c["pushes_toward"], c["rank"] = round(row["value"], 4), row["rank"]
            elif row["kind"] == "reads":
                c["reads"].append({"token": row["token"], "position": row["token_pos"], "share": round(row["value"], 4)})
            else:
                c["confirmed_by"] = {"drop": round(row["value"], 4), "control_mean": round(row["control_mean"], 4),
                                     "control_max": round(row["control_max"], 4), "controls": row["controls"],
                                     "p_value": row["p_value"], "verdict": row["verdict"]}
        ranked = sorted((c for c in comps.values() if c.get("rank")), key=lambda c: c["rank"])
        by_kind: dict[str, list] = {}
        for c in ranked:
            by_kind.setdefault(c["component"].split()[0], []).append(c)
        r["components"] = {k: v[:top] for k, v in by_kind.items()}
        return r

    def view_html(self, out: str | None = None, keep: int = 20, title: str | None = None) -> str:
        """The store as one self-contained HTML page (data embedded, no server): components ranked across runs, every
        run where one mattered, and one run's linked objects as a diagram. Writes it to `out` when given; returns the
        HTML. Per run and kind, components with rank <= `keep` (and every tested one) are included."""
        from . import viewer
        html = viewer.render(viewer.view_data(self, keep, title))
        if out:
            viewer.save(html, out)
        return html

    def to_otel(self, run_id: int, endpoint: str | None = "http://localhost:4318", exporter=None, top: int = 8,
                parent=None) -> str:
        """The run as one OpenTelemetry trace: a root span for the answer and a child span per top component, with its
        push, what it read and its evidence as typed attributes. Timing is synthetic (1 ms per component span, in
        rank order; `model_terrarium.timing = "synthetic"`). `parent` (Context or W3C traceparent string) nests the root
        under an application's span. Pass `exporter` to send somewhere other than OTLP."""
        from opentelemetry import trace as ot

        from .export import SPAN_NS, _provider, parent_context
        v = self.run_view(run_id, top)
        provider = _provider("model-terrarium", v["model"], endpoint, exporter)
        tracer = provider.get_tracer("model_terrarium.links")
        start = time.time_ns()
        root = tracer.start_span("answer", context=parent_context(parent), start_time=start)
        root.set_attribute("model_terrarium.run", run_id)
        root.set_attribute("model_terrarium.prompt", v["prompt"])
        root.set_attribute("model_terrarium.answer", v["answer"])
        root.set_attribute("model_terrarium.answer_prob", float(v["answer_prob"]))
        root.set_attribute("model_terrarium.metric", f"{v['metric']} = {v['metric_value']:.4f}")
        root.set_attribute("model_terrarium.metric_value", float(v["metric_value"]))
        root.set_attribute("model_terrarium.timing", "synthetic")
        ctx = ot.set_span_in_context(root)
        i = 0
        for kind, comps in v["components"].items():
            for c in comps:
                s = tracer.start_span(c["component"], context=ctx, start_time=start + i * SPAN_NS)
                s.set_attribute("model_terrarium.kind", kind)
                s.set_attribute("model_terrarium.component", c["component"])
                s.set_attribute("model_terrarium.pushes_toward", float(c["pushes_toward"]))
                s.set_attribute("model_terrarium.rank", int(c["rank"]))
                s.set_attribute("model_terrarium.timing", "synthetic")
                if c.get("label"):
                    s.set_attribute("model_terrarium.label", c["label"])
                    s.set_attribute("model_terrarium.label_is", "hypothesis")
                if c["reads"]:
                    s.set_attribute("model_terrarium.reads", [f"{x['token']!r}@{x['position']} {x['share']}" for x in c["reads"]])
                    top_read = max(c["reads"], key=lambda x: x["share"])
                    s.set_attribute("model_terrarium.reads.top_token", str(top_read["token"]))
                    s.set_attribute("model_terrarium.reads.top_position", int(top_read["position"]))
                    s.set_attribute("model_terrarium.reads.top_share", float(top_read["share"]))
                if "confirmed_by" in c:
                    e = c["confirmed_by"]
                    s.set_attribute("model_terrarium.ablation.drop", float(e["drop"]))
                    s.set_attribute("model_terrarium.ablation.control_mean", float(e["control_mean"]))
                    s.set_attribute("model_terrarium.ablation.p_value", float(e["p_value"]))
                    s.set_attribute("model_terrarium.ablation.verdict", e["verdict"])
                s.end(end_time=start + (i + 1) * SPAN_NS)
                i += 1
        tid = format(root.get_span_context().trace_id, "032x")
        root.end(end_time=start + max(i, 1) * SPAN_NS)
        provider.shutdown()
        return tid


# ---- recording ---------------------------------------------------------------------------------------------------

@dataclass
class _Ctx:
    model: object
    toks: torch.Tensor
    position: int
    right: int
    wrong: int | None

    def metric(self, logits) -> torch.Tensor:
        row = logits[0, self.position]
        if self.wrong is not None:
            return row[self.right] - row[self.wrong]
        return row.log_softmax(-1)[self.right]

    def run(self, hooks=()) -> float:
        with torch.no_grad():
            logits = self.model.run_with_hooks(self.toks, fwd_hooks=list(hooks)) if hooks else self.model(self.toks)
        return float(self.metric(logits))


def _hook_name(kind: str, layer: int) -> str:
    return f"blocks.{layer}.attn.hook_z" if kind == "head" else f"blocks.{layer}.mlp.hook_post"


def _zero(kind: str, layer: int, idx: int, means: dict | None = None):
    """A hook that removes one head's or neuron's output: sets it to 0, or with `means` to its mean over reference
    prompts (mean ablation, which keeps the model on its usual inputs)."""
    hn = _hook_name(kind, layer)
    value = 0.0 if means is None else (means[hn][..., idx, :] if kind == "head" else means[hn][..., idx])

    def hook(x, hook):
        x = x.clone(); x[:, :, idx] = value; return x
    return (hn, hook)


def means_from(model, prompts) -> dict:
    """Mean head outputs (hook_z) and neuron activations (mlp hook_post) over reference prompts, for mean ablation.
    If every prompt has the same number of tokens the mean is per position (the IOI paper's choice: e.g. ABC prompts
    of the same template); otherwise it is one mean over all positions."""
    toks = [model.to_tokens(p) if isinstance(p, str) else p for p in prompts]
    same = len({t.shape[1] for t in toks}) == 1
    sums: dict[str, torch.Tensor] = {}
    count = 0
    names = lambda n: n.endswith("attn.hook_z") or n.endswith("mlp.hook_post")  # noqa: E731
    for t in toks:
        with torch.no_grad():
            _, cache = model.run_with_cache(t, names_filter=names)
        for k, v in cache.items():
            x = v[0] if same else v[0].sum(0)
            sums[k] = sums[k] + x if k in sums else x.clone()
        count += 1 if same else t.shape[1]
    return {k: v / count for k, v in sums.items()}


def _token_id(model, t) -> int:
    return t if isinstance(t, int) else int(model.to_single_token(t))


def _decode(model, i: int) -> str:
    tok = getattr(model, "tokenizer", None)
    return tok.decode([i]) if tok is not None else str(i)


def record(store: Store, lens_or_model, prompt, answer=None, wrong=None, model_name: str | None = None,
           position: int = -1, top: int = 8, neurons: int = 20, prove_top: int = 5, controls: int = 10,
           reads: int = 3, features: bool = False, labels: bool = False, offline: bool = True, seed: int = 0,
           tags: str | None = None, means: dict | None = None) -> int:
    """Run one prompt and store its objects and links. Returns the run id.

    Every head gets a pushes_toward link; the `neurons` biggest neurons do too. The `top` heads get reads links to
    the `reads` tokens they attend to most from the predicting position. The `prove_top` heads and neurons get
    confirmed_by links from ablation against `controls` random components of the same kind in the same layer.
    Ablation is zeroing by default; pass `means` (from `means_from` on reference prompts) for mean ablation, which
    is fairer to early components: zeroing a layer-0 head moves every later layer off its usual inputs. With
    `means`, pushes estimate the effect of mean ablation too: (activation - mean) x gradient. With `features` (needs a Lens
    with SAEs), the trace's top features are stored as well, with core.prove's evidence for the set."""
    from . import core
    lens = lens_or_model if isinstance(lens_or_model, core.Lens) else None
    model = lens.model if lens else lens_or_model
    model_name = model_name or (lens.preset if lens and lens.preset else getattr(model.cfg, "model_name", "model"))
    toks = model.to_tokens(prompt) if isinstance(prompt, str) else prompt
    str_toks = model.to_str_tokens(prompt) if isinstance(prompt, str) else [str(int(t)) for t in toks[0]]
    nL, nH = model.cfg.n_layers, model.cfg.n_heads

    with torch.no_grad():
        logits0 = model(toks)
    probs = logits0[0, position].softmax(-1)
    right = int(probs.argmax()) if answer is None else _token_id(model, answer)
    wid = _token_id(model, wrong) if wrong is not None else None
    ctx = _Ctx(model, toks, position, right, wid)

    names_z = [f"blocks.{L}.attn.hook_z" for L in range(nL)]
    names_m = [f"blocks.{L}.mlp.hook_post" for L in range(nL)]
    acts, grads = {}, {}

    def keep_act(x, hook):
        acts[hook.name] = x.detach()

    def keep_grad(g, hook):
        grads[hook.name] = g.detach()

    model.reset_hooks()
    for n in names_z + names_m:
        model.add_hook(n, keep_act, dir="fwd")
        model.add_hook(n, keep_grad, dir="bwd")
    try:
        with torch.enable_grad():
            m = ctx.metric(model(toks))
            model.zero_grad(set_to_none=True)
            m.backward()
    finally:
        model.reset_hooks()
    metric_value = float(m)
    # estimated effect of zeroing each component = activation . gradient (first order), summed over positions
    # with means: estimated effect of mean ablation = (activation - mean) . gradient
    if means is not None and any(means[n].shape[0] != acts[n].shape[1] for n in names_z if means[n].dim() == 3):
        raise ValueError("per-position means need prompts with the same number of tokens as this one")
    base = (lambda n: means[n]) if means is not None else (lambda n: 0.0)
    head_push = torch.stack([((acts[n] - base(n)) * grads[n]).sum((0, 1, 3)) for n in names_z])  # [nL, nH]
    neur_push = torch.stack([((acts[n] - base(n)) * grads[n]).sum((0, 1)) for n in names_m])     # [nL, d_mlp]

    run_id = store.add_run(prompt=prompt if isinstance(prompt, str) else " ".join(str_toks), model=model_name,
                           created=_dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"), position=position,
                           answer=_decode(model, right), answer_prob=round(float(probs[right]), 5),
                           top_token=_decode(model, int(probs.argmax())), wrong=_decode(model, wid) if wid is not None else None,
                           metric="logit_diff" if wid is not None else "log_prob", metric_value=metric_value, tags=tags)

    hv = head_push.flatten()
    head_order = sorted(range(hv.numel()), key=lambda i: -abs(float(hv[i])))
    head_rank = {i: k + 1 for k, i in enumerate(head_order)}
    for i in range(hv.numel()):
        L, h = divmod(i, nH)
        store.add_link(run_id, store.component(model_name, "head", L, h), "pushes_toward", float(hv[i]), rank=head_rank[i])
    nv = neur_push.flatten(); d_mlp = neur_push.shape[1]
    neur_order = sorted(range(nv.numel()), key=lambda i: -abs(float(nv[i])))[:neurons]
    for k, i in enumerate(neur_order):
        L, n = divmod(i, d_mlp)
        store.add_link(run_id, store.component(model_name, "neuron", L, n), "pushes_toward", float(nv[i]), rank=k + 1)

    # reads: attention from the predicting position for the top heads
    top_heads = [divmod(i, nH) for i in head_order[:top]]
    pat_names = {f"blocks.{L}.attn.hook_pattern" for L, _ in top_heads}
    with torch.no_grad():
        _, cache = model.run_with_cache(toks, names_filter=lambda n: n in pat_names)
    for L, h in top_heads:
        row = cache[f"blocks.{L}.attn.hook_pattern"][0, h, position]
        cid = store.component(model_name, "head", L, h)
        for share, p in zip(*row.topk(min(reads, row.numel()))):
            store.add_link(run_id, cid, "reads", float(share), token=str_toks[int(p)], token_pos=int(p))

    # confirmed_by: ablate each of the top components, next to ablating random others of the same kind and layer
    rng = random.Random(seed)
    how = f"[{'mean' if means is not None else 'zero'} ablation, controls from the same layer]"

    def evidence(kind, L, idx, pool):
        after = ctx.run([_zero(kind, L, idx, means)])
        drop = metric_value - after
        ctrl = [metric_value - ctx.run([_zero(kind, cl, ci, means)]) for cl, ci in rng.sample(pool, min(controls, len(pool)))]
        cm = sum(ctrl) / len(ctrl) if ctrl else 0.0
        cx = max(ctrl, default=0.0)
        p = (1 + sum(1 for c in ctrl if c >= drop)) / (1 + len(ctrl)) if ctrl else None
        verdict = CAUSAL if ctrl and drop > cx and drop > 3 * max(cm, 0.0) and drop > 0.05 else NOT_SHOWN
        store.add_link(run_id, store.component(model_name, kind, L, idx), "confirmed_by", drop, control_mean=cm,
                       control_max=cx, controls=len(ctrl), p_value=round(p, 4) if p is not None else None,
                       verdict=f"{verdict} {how}")

    chosen_heads = top_heads[:prove_top]
    top_set = set(top_heads)
    for L, h in chosen_heads:
        pool = [(L, j) for j in range(nH) if (L, j) not in top_set]
        evidence("head", L, h, pool or [(L, j) for j in range(nH) if j != h])
    for i in neur_order[:prove_top if neurons else 0]:
        L, n = divmod(i, d_mlp)
        taken = {divmod(k, d_mlp)[1] for k in neur_order if divmod(k, d_mlp)[0] == L}
        evidence("neuron", L, n, [(L, j) for j in range(d_mlp) if j not in taken])

    if features:
        if lens is None or not lens.saes:
            raise ValueError("features=True needs a Lens with SAEs")
        from . import export
        t = core.trace(lens, toks, top_k=top, target=right, position=position)
        if labels:
            export.add_labels(t, lens.preset, offline)
        feats = t.top(top, by="attribution")
        for k, f in enumerate(feats):
            store.add_link(run_id, store.component(model_name, "feature", f.layer, f.id, f.label), "pushes_toward",
                           f.attribution, rank=k + 1)
        pos_feats = [f for f in feats if f.attribution > 0][:prove_top]
        if pos_feats:
            res = core.prove(lens, toks, pos_feats, target=right, position=position, controls=controls, seed=seed)
            for f in pos_feats:  # evidence is for the set; stored on each member, said so in the verdict
                store.add_link(run_id, store.component(model_name, "feature", f.layer, f.id), "confirmed_by",
                               res["drop"], control_mean=res["control_drop_mean"], control_max=res["control_drop_max"],
                               controls=res["controls"], p_value=res["p_value"],
                               verdict=f"as a set of {len(pos_feats)} (probability): {res['verdict']}")
    store.db.commit()
    return run_id


def read_prompts(path: str) -> list[tuple[str, str | None, str | None]]:
    """One prompt per line; optional tab-separated answer and wrong token. Lines starting with # are skipped.
    Leading spaces inside the answer/wrong fields are kept (GPT-2 tokens usually start with a space)."""
    out = []
    for line in open(path, encoding="utf-8"):
        line = line.rstrip("\n")
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.split("\t")
        out.append((parts[0], parts[1] if len(parts) > 1 and parts[1] else None, parts[2] if len(parts) > 2 and parts[2] else None))
    return out


def main(argv: list[str] | None = None) -> int:
    """model-terrarium links record "When Mary and John went to the store, John gave a drink to" --db runs.sqlite --wrong " John"
    model-terrarium links batch prompts.tsv --db runs.sqlite
    model-terrarium links top --db runs.sqlite --kind head
    model-terrarium links component "head 9.9" --db runs.sqlite
    model-terrarium links run 1 --db runs.sqlite [--otlp http://localhost:4318]
    model-terrarium links view --db runs.sqlite --out viewer.html    # one static HTML page to browse the store"""
    import argparse
    import sys
    ap = argparse.ArgumentParser(prog="model-terrarium links", description=main.__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("record", "batch"):
        p = sub.add_parser(n, help="run one prompt and store it" if n == "record" else "run every prompt in a file")
        if n == "record":
            p.add_argument("prompt")
        else:
            p.add_argument("file", help="one prompt per line, optionally TAB answer TAB wrong-answer")
        p.add_argument("--db", required=True, help="SQLite file to add to (created if missing)")
        p.add_argument("--preset", default="gpt2-small", help="gpt2-small, gemma-2-2b, or tiny (no download)")
        if n == "record":
            p.add_argument("--answer", help="the token to explain (default: the model's top prediction)")
            p.add_argument("--wrong", help="a wrong token: the metric becomes logit(answer) - logit(wrong)")
        p.add_argument("--top", type=int, default=8, help="heads whose attention (reads) is stored per run")
        p.add_argument("--prove-top", type=int, default=5,
                       help="biggest heads and neurons per run to prove by switching off")
        p.add_argument("--controls", type=int, default=10, help="random same-layer components per proof")
        p.add_argument("--features", action="store_true", help="also store SAE features (downloads the preset's SAEs)")
        p.add_argument("--labels", action="store_true", help="fetch Neuronpedia labels for stored features")
        p.add_argument("--means-from", metavar="FILE",
                       help="reference prompts, one per line, for mean ablation instead of zeroing (fairer to early "
                            "components). Same token count as the recorded prompts gives per-position means; "
                            "otherwise one mean over all positions")
    p = sub.add_parser("top", help="components that were a top push in the most runs")
    p.add_argument("--db", required=True); p.add_argument("--kind", default="head", help="head, neuron or feature")
    p.add_argument("--within", type=int, default=5, help="count runs where it was among this many biggest pushes")
    p = sub.add_parser("component", help="every run where one component mattered")
    p.add_argument("spec", help='e.g. "head 9.9" or "neuron 6.330"'); p.add_argument("--db", required=True)
    p = sub.add_parser("run", help="one run's linked objects")
    p.add_argument("id", type=int, help="run id, as printed by record and batch"); p.add_argument("--db", required=True)
    p.add_argument("--otlp", help="also send the run as a trace to this OTLP endpoint")
    p = sub.add_parser("view", help="write one self-contained HTML page to browse the store")
    p.add_argument("--db", required=True); p.add_argument("--out", default="viewer.html", help="HTML file to write")
    p.add_argument("--title", help="page title (default: the database file name)")
    a = ap.parse_args(argv)
    if a.cmd == "view":
        import os
        if not os.path.exists(a.db):
            ap.error(f"no such database: {a.db}")
    store = Store(a.db)
    try:
        if a.cmd == "view":
            import os
            store.view_html(a.out, title=a.title or os.path.basename(a.db))
            print(a.out)
            return 0
        if a.cmd in ("record", "batch"):
            from . import core
            if a.preset == "tiny":
                lens = core.load("tiny")
                target = lens if a.features else lens.model
            elif a.features:
                target = core.load(a.preset)
            else:
                from transformer_lens import HookedTransformer
                target = HookedTransformer.from_pretrained(core.PRESETS[a.preset]["model"], device="cpu")
            items = [(a.prompt, a.answer, a.wrong)] if a.cmd == "record" else read_prompts(a.file)
            means = None
            if a.means_from:
                with open(a.means_from) as fh:
                    refs = [ln.rstrip("\n") for ln in fh if ln.strip()]
                means = means_from(getattr(target, "model", target), refs)
            for i, (pr, ans, wr) in enumerate(items):
                rid = record(store, target, pr, answer=ans, wrong=wr, model_name=a.preset, top=a.top,
                             prove_top=a.prove_top, controls=a.controls, features=a.features, labels=a.labels,
                             offline=not a.labels, means=means)
                print(f"[{i + 1}/{len(items)}] run {rid}: {pr!r}", file=sys.stderr, flush=True)
            out = store.top_components("head") if a.cmd == "batch" else store.run_view(rid)
        elif a.cmd == "top":
            out = store.top_components(a.kind, top=a.within)
        elif a.cmd == "component":
            out = store.runs_for(a.spec)
        else:
            out = store.run_view(a.id)
            if a.otlp:
                out["otel_trace_id"] = store.to_otel(a.id, a.otlp)
        json.dump(out, sys.stdout, indent=2, default=str)
        print()
    finally:
        store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

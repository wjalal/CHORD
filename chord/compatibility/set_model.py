"""Stage B set-validity model: P(evidence set is valid | question, parsed op, chart pixels).

Tokens = [question+operation] + one per chart (frozen pixel embedding, optionally with an embedding
of OCR text from that chart's pixels); a small transformer encoder with no positional encoding
(order-invariant over charts); the question token's output gives the logit. Pairwise models
cannot express complementary coverage (two partial charts that only jointly cover the entities);
attention over the whole set can.

Optional coverage features (``EntityCoverage``) give each chart token an explicit view of which
of the question's entity mentions its OCR'd legend covers, plus female/male/total role cues, so the
union over a set is easy to compute. They use only the question text and each chart's own OCR.

Labels come from the set-level oracle on the training split only: every 2- and 3-subset of each
question's in-lineage corpus pool, plus sampled wrong-entity substitutions from other lineages in
the same split.
"""

from __future__ import annotations

import io
import itertools
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from chord.compatibility.labels import OPS
from chord.compatibility.train import best_threshold, fit_temperature, pair_metrics, sigmoid
from chord.hashing import stable_hash
from chord.io import atomic_write_bytes, read_jsonl, write_jsonl
from chord.programs.oracle import validate_evidence_set
from chord.programs.taxonomy import parse_operation
from chord.retrieval.embed import CachedEmbeddingRetriever, text_key
from chord.schemas import PublicQuestion
from chord.seed import seed_everything

MAX_SET = 3


class SetTransformer(nn.Module):
    def __init__(self, dim: int, text_dim: int = 0, d_model: int = 256, nhead: int = 4,
                 layers: int = 2, dropout: float = 0.1, n_ops: int = len(OPS), cov_dim: int = 0):
        super().__init__()
        self.config = {"dim": dim, "text_dim": text_dim, "d_model": d_model, "nhead": nhead,
                       "layers": layers, "dropout": dropout, "n_ops": n_ops, "cov_dim": cov_dim}
        self.text_dim = text_dim + cov_dim  # t carries [ocr-text embedding, coverage features]
        self.inp = nn.Linear(dim + self.text_dim, d_model)
        self.qproj = nn.Linear(dim, d_model)
        self.op = nn.Embedding(n_ops, d_model)
        layer = nn.TransformerEncoderLayer(d_model, nhead, 4 * d_model, dropout, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 1))

    def forward(self, q, x, t, pad, op):
        """q (B,d); x (B,n,d); t (B,n,dt+dc); pad (B,n) True = padding; op (B,)."""
        tok = self.inp(torch.cat([x, t], dim=-1) if self.text_dim else x)
        cls = (self.qproj(q) + self.op(op)).unsqueeze(1)
        mask = torch.cat([torch.zeros_like(pad[:, :1]), pad], dim=1)
        h = self.enc(torch.cat([cls, tok], dim=1), src_key_padding_mask=mask)
        return self.head(h[:, 0]).squeeze(-1)


@dataclass
class SetTrainConfig:
    d_model: int = 256
    layers: int = 2
    dropout: float = 0.1
    lr: float = 5e-4
    weight_decay: float = 1e-4
    batch_size: int = 256
    max_epochs: int = 40
    patience: int = 6
    seed: int = 42
    extra_negatives: int = 6
    use_ocr_text: bool = False
    grad_clip: float = 0.0   # 0 = off; v1 runs used 0
    coverage: bool = False   # EntityCoverage features from an OCR run
    pool_sets: int = 0       # extra oracle-labelled sets per question sampled from its BM25+OCR pool
    pool_k: int = 40
    exclude_lineage_prefix: str | None = None  # drop these lineages from the train split (zero-shot runs)
    keep_lineages: int = 0  # ... except this many of them (fixed hash order): few-shot curves
    # main.tex Stage B: a listwise loss per question (valid minimal sets above every other candidate, including
    # twin-corrupted sets and, with topk_sets, the relevance-only top-2 / top-3 sets), added to the BCE with this
    # weight. 0 = BCE only, with the v1 batching.
    listwise_weight: float = 0.0
    topk_sets: bool = False  # add each question's relevance-only top-2 / top-3 pool sets (needs coverage OCR)
    text_dropout: float = 0.0  # caption dropout: zero a chart's OCR-text embedding with this probability (training)


# Role words cover both publishers' vocabularies: World Bank titles say "female"/"male", OWID titles
# "women"/"men". WDI OCR contains neither "women" nor "men", so WDI features are unchanged by the synonyms.
_ROLE = {"female": re.compile(r"\b(female|women|woman)\b", re.I), "male": re.compile(r"\b(male|men)\b", re.I),
         "total": re.compile(r"\btotal\b", re.I)}
_NOT_ENTITY = re.compile(r"\b(female|male|women|woman|men|total|years?|rates?|ratio|index|percent|per|life|labou?r|"
                         r"unemployment|birth|population|participation)\b|%|\d", re.I)


class EntityCoverage:
    """Per-chart coverage of the question's entity mentions, from public text only.

    The gazetteer is every OCR line in the corpus that looks like a legend entry (no measure words,
    digits or units). A question's slots are its non-overlapping longest gazetteer matches, in order
    of appearance (at most ``SLOTS``). Each chart gets [covers slot i for i < SLOTS, n_slots/SLOTS,
    fraction of the chart's legend entries that are question slots, female, male, total]."""

    SLOTS = 4
    DIM = SLOTS + 5

    def __init__(self, ocr_texts: dict[str, str]):
        self.lines = {cid: {ln.strip() for ln in txt.splitlines() if self._entity_like(ln.strip())}
                      for cid, txt in ocr_texts.items()}
        self.roles = {cid: [float(bool(r.search(txt))) for r in _ROLE.values()]
                      for cid, txt in ocr_texts.items()}
        names = sorted({n for v in self.lines.values() for n in v}, key=lambda n: (-len(n), n))
        self._names = [(n, re.compile(r"(?<!\w)" + re.escape(n) + r"(?!\w)")) for n in names]
        self._slot_cache: dict[str, list[tuple[int, int, str]]] = {}

    @staticmethod
    def _entity_like(line: str) -> bool:
        return 3 <= len(line) <= 48 and any(ch.isalpha() for ch in line) and not _NOT_ENTITY.search(line)

    def slot_spans(self, question: str) -> list[tuple[int, int, str]]:
        """Non-overlapping (start, end, name) gazetteer matches in order of appearance."""
        if question not in self._slot_cache:
            found = []
            for name, pat in self._names:  # longest first: "Equatorial Guinea" before "Guinea"
                for m in pat.finditer(question):
                    if all(m.end() <= a or m.start() >= b for a, b, _ in found):
                        found.append((m.start(), m.end(), name))
            self._slot_cache[question] = sorted(found)[: self.SLOTS]
        return self._slot_cache[question]

    def slots(self, question: str) -> list[str]:
        return [n for _, _, n in self.slot_spans(question)]

    def vector(self, question: str, chart_id: str) -> np.ndarray:
        sl = self.slots(question)
        legend = self.lines.get(chart_id, set())
        v = np.zeros(self.DIM, np.float32)
        for i, n in enumerate(sl):
            v[i] = float(n in legend)
        v[self.SLOTS] = len(sl) / self.SLOTS
        v[self.SLOTS + 1] = len(legend & set(sl)) / len(legend) if legend else 0.0
        v[self.SLOTS + 2:] = self.roles.get(chart_id, [0.0, 0.0, 0.0])
        return v


def label_sets(ds, split: str, seed: int, extra_negatives: int = 6) -> list[dict]:
    """Oracle labels for candidate sets of every question in ``split`` (training data)."""
    store = ds.store
    by_lineage, by_concept = {}, {}
    for cid, c in store.charts.items():
        if c.in_corpus and c.split == split:
            by_lineage.setdefault(c.lineage_group, []).append(cid)
            by_concept.setdefault(c.concept_id, []).append(cid)
    out = []
    for q in (q for q in ds.questions if q.split == split):
        pool = sorted(by_lineage.get(q.lineage_group, []))
        sets = [list(s) for size in range(2, MAX_SET + 1) for s in itertools.combinations(pool, size)]
        kinds = ["within_lineage"] * len(sets)
        rng = np.random.default_rng(int(stable_hash([seed, q.question_id, "setneg"], 8), 16))
        for _ in range(extra_negatives):  # gold with one member swapped for another lineage's chart
            g = list(q.gold_chart_ids)
            k = int(rng.integers(len(g)))
            others = [c for c in by_concept.get(store.chart(g[k]).concept_id, [])
                      if store.chart(c).lineage_group != q.lineage_group]
            if others:
                g[k] = others[int(rng.integers(len(others)))]
                sets.append(g)
                kinds.append("cross_lineage_topical")
        status = {tuple(sorted(s)): validate_evidence_set(q, s, store) for s in sets}
        for s, kind in zip(sets, kinds):
            v = status[tuple(sorted(s))]
            if v.status == "ambiguous":
                continue
            valid = v.status == "valid"
            if valid and len(s) > 2 and any(  # positives are MINIMAL valid sets
                    validate_evidence_set(q, list(sub), store).status == "valid"
                    for sub in itertools.combinations(s, len(s) - 1)):
                valid, kind = False, "non_minimal"
            out.append({"question_id": q.question_id, "charts": sorted(s), "label": int(valid),
                        "size": len(s), "kind": kind, "reasons": v.reason_codes,
                        "is_gold": sorted(s) == sorted(q.gold_chart_ids),
                        "gold_size": len(q.gold_chart_ids), "lineage_group": q.lineage_group})
    return out


def _label_row(q, s: list[str], kind: str, store, status_cache: dict) -> dict | None:
    """Oracle label for one candidate set; positives are MINIMAL valid sets."""
    key = tuple(sorted(s))
    if key not in status_cache:
        status_cache[key] = validate_evidence_set(q, list(key), store)
    v = status_cache[key]
    if v.status == "ambiguous":
        return None
    valid = v.status == "valid"
    if valid and len(s) > 2 and any(
            validate_evidence_set(q, list(sub), store).status == "valid"
            for sub in itertools.combinations(key, len(key) - 1)):
        valid, kind = False, "non_minimal"
    return {"question_id": q.question_id, "charts": list(key), "label": int(valid), "size": len(s),
            "kind": kind, "reasons": v.reason_codes, "is_gold": list(key) == sorted(q.gold_chart_ids),
            "gold_size": len(q.gold_chart_ids), "lineage_group": q.lineage_group}


def label_pool_sets(ds, split: str, pools: dict[str, list[str]], n_sets: int, seed: int) -> list[dict]:
    """Retrieval-pool negatives (and the occasional positive): per question, half gold-with-one-swap sets
    (the swapped-in chart drawn from the question's retrieved pool) and half random 2-/3-subsets of
    the pool, all labelled by the set oracle. Pools come from a public retriever over question text;
    ``split`` must be a training/validation split. Pool charts from any other split are dropped, so
    test-lineage images never enter training sets, not even as negatives."""
    store, out = ds.store, []
    for q in (q for q in ds.questions if q.split == split):
        pool = [c for c in pools.get(q.question_id, [])
                if c not in q.gold_chart_ids and store.chart(c).split == split]
        if len(pool) < 3:
            continue
        rng = np.random.default_rng(int(stable_hash([seed, q.question_id, "poolsets"], 8), 16))
        cache, seen = {}, set()
        for i in range(n_sets):
            if i % 2 == 0:
                g = list(q.gold_chart_ids)
                g[int(rng.integers(len(g)))] = pool[int(rng.integers(len(pool)))]
                s, kind = g, "pool_swap"
            else:
                size = 2 + int(rng.integers(2))
                s, kind = [pool[j] for j in rng.choice(len(pool), size, replace=False)], "pool_random"
            key = tuple(sorted(s))
            if len(set(s)) != len(s) or key in seen:
                continue
            seen.add(key)
            row = _label_row(q, s, kind, store, cache)
            if row is not None:
                out.append(row)
    return out


def label_topk_sets(ds, split: str, pools: dict[str, list[str]]) -> list[dict]:
    """Relevance-only sets: each question's top-2 and top-3 retrieved charts, i.e. what a relevance ranker returns,
    oracle-labelled (mostly negatives: twins and same-measure distractors rank high). ``pools`` are ranked and may
    contain gold charts; charts from another split are dropped, as in ``label_pool_sets``."""
    store, out = ds.store, []
    for q in (q for q in ds.questions if q.split == split):
        pool = [c for c in pools.get(q.question_id, []) if store.chart(c).split == split]
        cache = {}
        for size in (2, 3):
            if len(pool) >= size:
                row = _label_row(q, pool[:size], "relevance_topk", store, cache)
                if row is not None:
                    out.append(row)
    return out


def cached_labels(data_root, ds, split: str, seed: int, extra_negatives: int) -> list[dict]:
    path = data_root.path(f"runs/setlabels/{ds.dataset_hash[:16]}_{split}_s{seed}_n{extra_negatives}.jsonl")
    if path.exists():
        return read_jsonl(path)
    rows = label_sets(ds, split, seed, extra_negatives)
    write_jsonl(path, rows)
    return rows


class SetFeaturizer:
    """Public inputs only: cached pixel / OCR-text embeddings and question-text embeddings."""

    def __init__(self, index: CachedEmbeddingRetriever, text_vecs: np.ndarray | None,
                 coverage: EntityCoverage | None = None):
        self.emb = dict(zip(index.ids, index.emb))
        self.text = dict(zip(index.ids, text_vecs)) if text_vecs is not None else None
        self.coverage = coverage
        self.queries = index.queries
        self.dim = index.emb.shape[1]
        self.text_dim = text_vecs.shape[1] if text_vecs is not None else 0
        self.cov_dim = EntityCoverage.DIM if coverage is not None else 0

    def batch(self, question_texts: list[str], sets: list[list[str]], ops: list[str]):
        n = len(sets)
        x = np.zeros((n, MAX_SET, self.dim), np.float32)
        t = np.zeros((n, MAX_SET, self.text_dim + self.cov_dim), np.float32)
        pad = np.ones((n, MAX_SET), bool)
        for i, s in enumerate(sets):
            for j, c in enumerate(s):
                x[i, j] = self.emb[c]
                if self.text is not None:
                    t[i, j, :self.text_dim] = self.text[c]
                if self.coverage is not None:
                    t[i, j, self.text_dim:] = self.coverage.vector(question_texts[i], c)
                pad[i, j] = False
        q = np.stack([self.queries[text_key(qt)] for qt in question_texts]).astype(np.float32)
        op = np.array([OPS.get(o, OPS["unknown"]) for o in ops], np.int64)
        return q, x, t, pad, op

    def batch_one_question(self, question_text: str, sets: list[tuple[str, ...]], op_name: str):
        """``batch`` for many sets of one question, vectorised: per-chart features are built once
        and gathered. Returns the same arrays as ``batch([question_text] * n, sets, [op_name] * n)``."""
        charts = sorted({c for st in sets for c in st})
        col = {c: i + 1 for i, c in enumerate(charts)}  # row 0 is the all-zero pad row
        e = np.zeros((len(charts) + 1, self.dim), np.float32)
        t = np.zeros((len(charts) + 1, self.text_dim + self.cov_dim), np.float32)
        for c, i in col.items():
            e[i] = self.emb[c]
            if self.text is not None:
                t[i, :self.text_dim] = self.text[c]
            if self.coverage is not None:
                t[i, self.text_dim:] = self.coverage.vector(question_text, c)
        idx = np.zeros((len(sets), MAX_SET), np.int64)
        for i, st in enumerate(sets):
            idx[i, :len(st)] = [col[c] for c in st]
        q = np.repeat(self.queries[text_key(question_text)][None].astype(np.float32), len(sets), axis=0)
        op = np.full(len(sets), OPS.get(op_name, OPS["unknown"]), np.int64)
        return q, e[idx], t[idx], idx == 0, op


def _tensors(feat: SetFeaturizer, rows, qtext: dict, device):
    texts = [qtext[r["question_id"]] for r in rows]
    q, x, t, pad, op = feat.batch(texts, [r["charts"] for r in rows], [parse_operation(s) for s in texts])
    y = np.array([r["label"] for r in rows], np.float32)
    return [torch.from_numpy(a).to(device) for a in (q, x, t, pad, op, y)]


@torch.no_grad()
def _logits(model, tens, batch=4096):
    model.eval()
    q, x, t, pad, op, _ = tens
    return torch.cat([model(q[i:i + batch], x[i:i + batch], t[i:i + batch], pad[i:i + batch],
                            op[i:i + batch]).float().cpu() for i in range(0, len(q), batch)]).numpy()


def _segment_logsumexp(v, g, n: int):
    """logsumexp of ``v`` within each of ``n`` segments ``g``; -inf for a segment whose values are all -inf."""
    m = torch.full((n,), float("-inf"), device=v.device, dtype=v.dtype).scatter_reduce(0, g, v, "amax")
    m = torch.where(torch.isfinite(m), m, torch.zeros_like(m)).detach()
    return m + torch.log(torch.zeros(n, device=v.device, dtype=v.dtype).index_add(0, g, torch.exp(v - m[g])))


def listwise_loss(logit, y, g):
    """Mean over questions (segments ``g``) with both a positive and a negative candidate of
    -log(sum_valid e^s / sum_all e^s): the valid minimal sets ranked above every other candidate set."""
    n = int(g.max()) + 1
    npos = torch.zeros(n, device=y.device).index_add(0, g, y)
    cnt = torch.zeros(n, device=y.device).index_add(0, g, torch.ones_like(y))
    ok = (npos > 0) & (npos < cnt)
    if not bool(ok.any()):
        return logit.sum() * 0.0
    lse_all = _segment_logsumexp(logit, g, n)
    lse_pos = _segment_logsumexp(logit.masked_fill(y < 0.5, float("-inf")), g, n)
    return (lse_all - lse_pos)[ok].mean()


def _question_batches(groups: list[torch.Tensor], bs: int, gen: torch.Generator) -> list[tuple]:
    """Batches of whole questions (shuffled), about ``bs`` rows each: [(row idx, local question id)]."""
    out, cur, cur_g, size = [], [], [], 0
    for qi in torch.randperm(len(groups), generator=gen).tolist():
        cur.append(groups[qi])
        cur_g.append(torch.full((len(groups[qi]),), len(cur) - 1, dtype=torch.long))
        size += len(groups[qi])
        if size >= bs:
            out.append((torch.cat(cur), torch.cat(cur_g)))
            cur, cur_g, size = [], [], 0
    if cur:
        out.append((torch.cat(cur), torch.cat(cur_g)))
    return out


def train_set_model(feat: SetFeaturizer, rows: dict, qtext: dict, cfg: SetTrainConfig, ckpt: Path,
                    device, log=print):
    """rows: {"train": [...], "dev": [...]}. Per-epoch atomic checkpoints; resumes from ``ckpt``."""
    seed_everything(cfg.seed)
    model = SetTransformer(feat.dim, feat.text_dim, cfg.d_model, layers=cfg.layers,
                           dropout=cfg.dropout, cov_dim=feat.cov_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    state = {"epoch": 0, "best": -1.0, "best_epoch": None, "best_model": None, "bad": 0, "history": []}
    if ckpt.exists():
        ck = torch.load(ckpt, map_location=device, weights_only=False)
        if ck["config"] != asdict(cfg):
            raise RuntimeError(f"{ckpt} was written with a different SetTrainConfig")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        state = ck["state"]
        torch.set_rng_state(ck["rng_cpu"].cpu())  # map_location may have moved it
        if ck["rng_cuda"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([s.cpu() for s in ck["rng_cuda"]])
    tr, dv = _tensors(feat, rows["train"], qtext, device), _tensors(feat, rows["dev"], qtext, device)
    y = tr[5]
    cells = {}
    keys = [(r["size"], r["label"], parse_operation(qtext[r["question_id"]])) for r in rows["train"]]
    for k in keys:
        cells[k] = cells.get(k, 0) + 1
    w = torch.tensor([len(keys) / (len(cells) * cells[k]) for k in keys], device=device)
    n, bs = len(y), cfg.batch_size
    if cfg.listwise_weight:
        by_q: dict[str, list[int]] = {}
        for i, r in enumerate(rows["train"]):
            by_q.setdefault(r["question_id"], []).append(i)
        groups = [torch.tensor(v) for _, v in sorted(by_q.items())]
    while state["epoch"] < cfg.max_epochs and state["bad"] < cfg.patience:
        model.train()
        gen = torch.Generator().manual_seed(cfg.seed * 7919 + state["epoch"])
        if cfg.listwise_weight:
            batches = [(i.to(device), g.to(device)) for i, g in _question_batches(groups, bs, gen)]
        else:
            perm = torch.randperm(n, generator=gen).to(device)
            batches = [(perm[b * bs:(b + 1) * bs], None) for b in range(math.ceil(n / bs))]
        total = 0.0
        for idx, g in batches:
            t = tr[2][idx]
            if cfg.text_dropout and feat.text_dim:  # caption dropout on the OCR-text part (coverage features stay)
                keep = (torch.rand(t.shape[:2], device=t.device) >= cfg.text_dropout).to(t.dtype).unsqueeze(-1)
                t = torch.cat([t[..., :feat.text_dim] * keep, t[..., feat.text_dim:]], dim=-1)
            logit = model(tr[0][idx], tr[1][idx], t, tr[3][idx], tr[4][idx])
            loss = (F.binary_cross_entropy_with_logits(logit, y[idx], reduction="none") * w[idx]).sum() / w[idx].sum()
            if g is not None:
                loss = loss + cfg.listwise_weight * listwise_loss(logit, y[idx], g)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if cfg.grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            total += float(loss.detach())
        m = pair_metrics(dv[5].cpu().numpy(), sigmoid(_logits(model, dv)), 0.5)
        state["history"].append({"epoch": state["epoch"], "loss": total / len(batches),
                                 "dev_auprc": m["auprc"], "dev_auroc": m["auroc"]})
        log(f"epoch {state['epoch']:3d} loss {total / len(batches):.4f} dev AUPRC {m['auprc']:.4f} "
            f"AUROC {m['auroc']:.4f}")
        if (m["auprc"] or 0) > state["best"] + 1e-4:
            state.update(best=m["auprc"], best_epoch=state["epoch"], bad=0,
                         best_model={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        else:
            state["bad"] += 1
        state["epoch"] += 1
        buf = io.BytesIO()
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "state": state,
                    "config": asdict(cfg), "rng_cpu": torch.get_rng_state(),
                    "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}, buf)
        atomic_write_bytes(ckpt, buf.getvalue())
    model.load_state_dict(state["best_model"])
    dev_logits = _logits(model, dv)
    temperature = fit_temperature(dev_logits, dv[5].cpu().numpy())
    threshold = best_threshold(dv[5].cpu().numpy(), sigmoid(dev_logits / temperature))
    return model, state, temperature, threshold


class LearnedSetScorer:
    uses_private_provenance = False

    def __init__(self, data_root, model_rel: str, index: CachedEmbeddingRetriever, text_vecs,
                 device: str = "auto", name: str | None = None,
                 coverage: EntityCoverage | None = None):
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        ck = torch.load(data_root.path(f"{model_rel}/set_model.pt"), map_location=self.device, weights_only=False)
        if ck["index_charts"] != index.manifest["charts"] or ck["revision"] != index.manifest["revision"]:
            raise RuntimeError(f"{model_rel} was trained on a different embedding index")
        self.model = SetTransformer(**ck["model_config"]).to(self.device).eval()
        self.model.load_state_dict(ck["model"])
        self.temperature = float(ck["temperature"])
        if ck["model_config"].get("cov_dim") and coverage is None:
            raise RuntimeError(f"{model_rel} needs EntityCoverage (OCR run {ck.get('coverage_ocr_rel')})")
        self.feat = SetFeaturizer(index, text_vecs if ck["model_config"]["text_dim"] else None,
                                  coverage if ck["model_config"].get("cov_dim") else None)
        self.name = name or f"learned_{Path(model_rel).name}"
        self._memo: dict = {}  # (question, op, sets) -> probs; the beta sweep re-scores identical pools

    @torch.no_grad()
    def score_sets(self, question: PublicQuestion, operation: str, sets) -> list[float]:
        if type(question) is not PublicQuestion:
            raise TypeError("LearnedSetScorer accepts only PublicQuestion")
        key = (question.question, operation, tuple(tuple(s) for s in sets))
        if key not in self._memo:
            arrays = self.feat.batch_one_question(question.question, sets, operation)
            args = [torch.from_numpy(a).to(self.device) for a in arrays]
            self._memo[key] = torch.sigmoid(self.model(*args) / self.temperature).cpu().tolist()
        return list(self._memo[key])

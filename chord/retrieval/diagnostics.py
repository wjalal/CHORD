"""Encoder diagnostics: is a retriever broken, or blind to the facets the task needs?

Analysis-only (reads private provenance to score probes); never part of a retrieval method.
Each probe compares against an explicit chance rate:

* chart_type: zero-shot "a line chart" vs "a bar chart" accuracy (should work if encoding is sane)
* image_nn_same_lineage: nearest other chart is from the same lineage (twins share data)
* measure_text: top-10 for a measure-only query contains that measure's concept
* country_text: top-10 for a single country name contains a chart showing that country
* question_gold_recall: the real metric, gold chart recall@10 for full question text
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from chord.data.units import get_measure
from chord.retrieval.embed import CachedEmbeddingRetriever, text_key


def _topk(emb: np.ndarray, qv: np.ndarray, k: int) -> np.ndarray:
    return np.argsort(-(emb @ qv), kind="stable")[:k]


def run_diagnostics(data_root, ds, index_rel: str, encoder, k: int = 10) -> dict:
    store = ds.store
    r = CachedEmbeddingRetriever(data_root, index_rel).fit_or_load(store.public_corpus())
    ids, emb = r.ids, r.emb
    prov = [store.chart(c) for c in ids]
    n = len(ids)
    out = {"n_charts": n, "k": k, "encoder": encoder.info()}

    labels = ["a line chart", "a bar chart"]
    tv = encoder.encode_texts(labels).astype(np.float32)
    pred = np.argmax(emb @ tv.T, axis=1)
    truth = np.array([0 if p.chart_type == "line" else 1 for p in prov])
    out["chart_type"] = {"accuracy": float((pred == truth).mean()),
                         "chance_majority": float(max(truth.mean(), 1 - truth.mean())),
                         "n_bar": int(truth.sum())}

    sims = emb @ emb.T
    np.fill_diagonal(sims, -np.inf)
    nn = np.argmax(sims, axis=1)
    same = np.array([prov[i].lineage_group == prov[j].lineage_group for i, j in enumerate(nn)])
    per_lineage = defaultdict(int)
    for p in prov:
        per_lineage[p.lineage_group] += 1
    chance = float(np.mean([(per_lineage[p.lineage_group] - 1) / (n - 1) for p in prov]))
    out["image_nn_same_lineage"] = {"rate": float(same.mean()), "chance": chance}

    measures = sorted({p.measure_id for p in prov})
    texts = [get_measure(m).label for m in measures]
    mv = encoder.encode_texts(texts).astype(np.float32)
    rows = {}
    for m, v in zip(measures, mv):
        top = _topk(emb, v, k)
        concept = get_measure(m).concept_id
        rows[m] = {"precision@k": float(np.mean([prov[i].concept_id == concept for i in top])),
                   "chance": float(np.mean([p.concept_id == concept for p in prov]))}
    out["measure_text"] = rows

    labels_by_entity = {}
    for c in ids:
        t = store.table(c)
        labels_by_entity.update(dict(zip(t["entity_id"], t["entity_label"])))
    ents = sorted(labels_by_entity)[:60]
    ev = encoder.encode_texts([labels_by_entity[e] for e in ents]).astype(np.float32)
    hits, chance_e = [], []
    for e, v in zip(ents, ev):
        has = np.array([e in p.entity_keys for p in prov])
        hits.append(float(has[_topk(emb, v, k)].any()))
        chance_e.append(1 - np.prod([(n - has.sum() - j) / (n - j) for j in range(k)]))
    out["country_text"] = {"hit@k": float(np.mean(hits)), "chance_hit@k": float(np.mean(chance_e)),
                           "n_countries": len(ents)}

    recall = []
    for q in ds.questions:
        top = {ids[i] for i in _topk(emb, r.queries[text_key(q.question)], k)}
        recall.append(len(top & set(q.gold_chart_ids)) / len(q.gold_chart_ids))
    out["question_gold_recall@k"] = {"mean": float(np.mean(recall)), "chance": k / n}
    return out

"""Non-learned diversity baseline: maximal marginal relevance (MMR) over visible text.

Each next chart maximizes ``lam * relevance - (1 - lam) * max_similarity_to_selected``, with
similarity = token Jaccard of visible title + caption (1.0 for identical images). It uses only
public inputs. ``lam`` must be tuned on dev only; 0.5 is an untuned default.
"""

from __future__ import annotations

import time

from chord.programs.taxonomy import parse_operation
from chord.provenance import PublicCorpus
from chord.retrieval.bm25 import tokenize
from chord.schemas import PublicQuestion, SelectionRecord
from chord.selection.pair_search import _normalize


def _similarity(a, b, tokens: dict) -> float:
    if a.image_sha256 == b.image_sha256:
        return 1.0
    ta, tb = tokens[a.chart_id], tokens[b.chart_id]
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def select_mmr(question: PublicQuestion, candidates: list[tuple[str, float]], corpus: PublicCorpus,
               budget: int = 2, lam: float = 0.5, method: str = "mmr_visible_text") -> SelectionRecord:
    if type(question) is not PublicQuestion:
        raise TypeError("select_mmr accepts only PublicQuestion")
    t0 = time.perf_counter()
    cand_ids = [c for c, _ in candidates]
    rel = _normalize(candidates) if candidates else {}
    rank_of = {c: k for k, c in enumerate(cand_ids)}
    tokens = {c: set(tokenize(" ".join(t for t in (corpus[c].visible_title, corpus[c].caption) if t)))
              for c in cand_ids}
    selected = cand_ids[:1]
    while len(selected) < min(budget, len(cand_ids)):
        def mmr(c):
            sim = max(_similarity(corpus[c], corpus[s], tokens) for s in selected)
            return (lam * rel[c] - (1 - lam) * sim, -rank_of[c])
        selected.append(max((c for c in cand_ids if c not in selected), key=mmr))
    return SelectionRecord(question.question_id, method, cand_ids, selected,
                           {c: rel[c] for c in selected}, None, None, {"lambda": lam},
                           parse_operation(question.question), None, False,
                           (time.perf_counter() - t0) * 1000)

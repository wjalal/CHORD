"""main.tex's structural measures, Composable Recall@k and Alignment-F1 (definitions fixed on sg035; the team may
revise them). Both are computed post hoc from an ``evaluate`` / ``evaluate-sets`` run: its selections, and each
method's own scorer rebuilt from the run's parameters.

Composable Recall@k (per question, then averaged). A *reference set* is the gold set or one of the question's
oracle-verified alternate evidence sets. The question counts when some reference set S
  (i)   lies entirely in the method's first k candidates (retrieval order),
  (ii)  is accepted by the method's own compatibility scorer ("the predicted edges connect them"), and
  (iii) every twin-corrupted copy of S that also lies in the first k is rejected: S with one member swapped for one of
        the question's planted twins (``adversarial_chart_ids``) that the oracle calls invalid ("through the required
        alignments").
Without (iii) a selector that accepts every set (relevance-only top-k) would score whenever the charts are retrieved;
``accept_only`` reports (i)-(ii), and ``perfect_recall`` reports (i) alone. Acceptance: a join scores the set > 0; a
learned set or pair model gives P(valid) >= the dev threshold stored with it (a pair model must accept every pair of a
larger set); relevance-only selectors accept every set; the oracle accepts exactly the valid sets. A fallback or
cascade is judged by the stage it ran on that question. Other selectors (random edges, pair-as-set hybrids) are n/a.

Alignment-F1 (per question, then averaged). Only the derender-then-join outputs an alignment plan: each required
(role, entity, year) cell and the member chart whose pixel-derived table supplies it
(``DerenderJoinScorer.alignment_plan``). The reference cells are each requested measure (role a / b) at every
required entity and year (``QuestionRecord.alignment``). A predicted cell is correct when its entity and year are
required, its chart's provenance table holds that entity-year for a requested measure, and the chart is a valid
supplier for this question: not one of its planted invalid twins, and either in a reference set, one of its
oracle-verified valid lookalikes (an index or log twin is valid for a scale-invariant trend question), or equal to a
gold chart holding that cell on the alignment facets (measure, unit, normalization, display transform). Each reference
cell is matched at most once. Entity labels match case-insensitively, else to the closest required entity name
(``difflib`` ratio >= 0.75: the chart may spell a country differently from the provenance). Precision is over
predicted cells, recall over reference cells. A question on which the method used no join stage (or the join covered
nothing) has F1 0; ``alignment_f1_planned`` averages over planned questions.
Edge-only models have no plan (n/a).
"""

from __future__ import annotations

import difflib

from chord.programs.oracle import validate_evidence_set
from chord.schemas import PublicQuestion

RELEVANCE_ONLY = ("top2", "top3", "mmr")


def facets(prov) -> tuple:
    return (prov.measure_id, prov.unit, prov.normalization, prov.transform)


class Acceptor:
    """Does a method's own scorer accept a candidate set? ``kind``: all | oracle | join | set | pair."""

    def __init__(self, kind: str, scorer=None, threshold: float | None = None, store=None):
        self.kind, self.scorer, self.threshold, self.store = kind, scorer, threshold, store

    def accepts(self, q, pq: PublicQuestion, op: str, sets: list[list[str]]) -> list[bool]:
        if not sets:
            return []
        if self.kind == "all":
            return [True] * len(sets)
        if self.kind == "oracle":
            return [validate_evidence_set(q, list(s), self.store).status == "valid" for s in sets]
        if self.kind == "join":
            return [p > 0 for p in self.scorer.score_sets(pq, op, [tuple(s) for s in sets])]
        if self.kind == "set":
            return [p >= self.threshold for p in self.scorer.score_sets(pq, op, [tuple(s) for s in sets])]
        if self.kind == "pair":
            out = []
            for s in sets:
                pairs = [(a, b) for i, a in enumerate(s) for b in s[i + 1:]]
                out.append(all(p >= self.threshold for p in self.scorer.score_pairs(pq, op, pairs)))
            return out
        raise ValueError(self.kind)


def twin_corruptions(q, ref: list[str], top: set[str], store) -> list[list[str]]:
    """``ref`` with one member swapped for a planted twin in ``top``, kept when the oracle calls it invalid. A twin
    replaces the member it is a counterfactual of; a twin of no member may replace any member."""
    out, seen = [], set()
    for t in q.adversarial_chart_ids:
        if t not in top or t in ref:
            continue
        src = store.chart(t).counterfactual_of
        for g in ([src] if src in ref else ref):
            s = sorted([c for c in ref if c != g] + [t])
            if tuple(s) not in seen and validate_evidence_set(q, s, store).status == "invalid":
                seen.add(tuple(s))
                out.append(s)
    return out


def composable_at_k(q, pq, op: str, candidates: list[str], acceptor: Acceptor, k: int, store) -> dict:
    top = set(candidates[:k])
    refs = [list(q.gold_chart_ids)] + [list(s) for s in q.alternate_evidence_sets]
    retrieved = [r for r in refs if set(r) <= top]
    res = {"perfect_recall": bool(retrieved), "accept_only": False, "composable": False,
           "recall": sum(c in top for c in q.gold_chart_ids) / len(q.gold_chart_ids)}
    if not retrieved:
        return res
    acc = acceptor.accepts(q, pq, op, retrieved)
    for r, ok in zip(retrieved, acc):
        if not ok:
            continue
        res["accept_only"] = True
        twins = twin_corruptions(q, r, top, store)
        if not any(acceptor.accepts(q, pq, op, twins)):
            res["composable"] = True
            break
    return res


def reference_cells(q, store) -> dict:
    """(role, entity id, year) -> facets of the gold charts that hold the cell for that role's measure."""
    al = q.alignment
    out = {}
    for r, m in zip(("a", "b"), q.requested_measures):
        for e in al["required_entities"]:
            for y in al["required_years"]:
                out[(r, e, int(y))] = set()
    for g in q.gold_chart_ids:
        t = store.table(g)
        for r, m in zip(("a", "b"), q.requested_measures):
            rows = t[t["measure_id"] == m]
            for e, y in zip(rows["entity_id"], rows["year"].astype(int)):
                if (r, e, y) in out:
                    out[(r, e, y)].add(facets(store.chart(g)))
    return out


def alignment_f1(q, plan: dict | None, store, labels: dict) -> dict:
    """``plan``: ``DerenderJoinScorer.alignment_plan`` output (cells [role word, entity label, year, chart]).
    ``labels``: entity id -> label (provenance), matched case-insensitively."""
    ref = reference_cells(q, store)
    if not plan or not plan.get("cells"):
        return {"planned": False, "precision": 0.0, "recall": 0.0, "f1": 0.0}
    by_label = {}
    for e in {e for _, e, _ in ref}:
        by_label.setdefault(str(labels.get(e, e)).lower(), e)
    cells = {(w, str(lab).lower(), int(y), c) for w, lab, y, c in plan["cells"]}
    valid_charts = set(q.gold_chart_ids) | set(q.valid_lookalike_chart_ids) | {
        c for s in q.alternate_evidence_sets for c in s}

    def supplier_ok(c: str, gold_facets: set) -> bool:  # the question's own oracle verdicts first
        if c in q.adversarial_chart_ids:
            return False
        return c in valid_charts or facets(store.chart(c)) in gold_facets
    matched, correct = set(), 0
    tables = {}
    for _, lab, y, c in sorted(cells):
        e = by_label.get(lab)
        if e is None:  # names differ between the chart and the provenance ("Cape Verde" / "Cabo Verde")
            close = difflib.get_close_matches(lab, list(by_label), n=1, cutoff=0.75)
            if not close:
                continue
            e = by_label[close[0]]
        if c not in tables:
            tables[c] = store.table(c)
        t = tables[c]
        held = {m for m in t[(t["entity_id"] == e) & (t["year"].astype(int) == y)]["measure_id"]}
        for r, m in zip(("a", "b"), q.requested_measures):
            key = (r, e, y)
            if key in ref and key not in matched and m in held and supplier_ok(c, ref[key]):
                matched.add(key)
                correct += 1
                break
    p, rec = correct / len(cells), len(matched) / max(1, len(ref))
    return {"planned": True, "precision": p, "recall": rec, "f1": 2 * p * rec / (p + rec) if p + rec else 0.0}

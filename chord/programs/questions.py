"""Executable two-chart question factory.

Program first, answer computed by the executor from the gold charts' rows, text realized from
fixed templates last. A candidate is rejected (and logged) when its answer is tied or
rounding-sensitive, the gold pair fails the oracle, a single chart would suffice, the text is a
duplicate, or the serialized record fails to round-trip.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

from chord.data.fixture import SourceFamily
from chord.data.units import CANONICAL_UNIT, get_measure
from chord.hashing import stable_hash
from chord.programs.execute import ExecutionError, answers_match, execute
from chord.programs.oracle import (candidate_chart_ids, classify_pool, validate_alignment,
                                   validate_evidence_set)
from chord.provenance import ProvenanceStore
from chord.schemas import PairLabel, QuestionRecord, from_dict, to_dict
from chord.seed import rng

ANSWER_UNIT_TEXT = {"duration": "years", "ratio": "percentage points",
                    "currency_per_capita": "US$ per person",
                    "mortality_rate": "deaths per 100,000 people"}


@dataclass(frozen=True)
class FactoryConfig:
    min_level_margin: dict = None   # canonical units, by dimension
    min_ratio_margin: float = 0.002
    min_trend_margin: float = 0.002
    min_rounding_margin: float = 1e-6
    answer_decimals: int = 2
    trend_min_observations: int = 3
    max_topical_negatives: int = 6  # sampled same-split, same-concept, wrong-entity pairs per question

    def level_margin(self, dimension: str) -> float:
        defaults = {"duration": 0.05, "ratio": 0.1, "currency_per_capita": 1.0,
                    "mortality_rate": 1.0}
        return (self.min_level_margin or defaults)[dimension]


TEMPLATES = {
    "argmax_difference": [
        "Which country among {ents} had the largest {a}-minus-{b} gap in {topic} in {year}?",
        "In {year}, which of {ents} showed the biggest difference between {a} and {b} {topic} "
        "({a} minus {b})?",
    ],
    "argmin_difference": [
        "Which country among {ents} had the smallest {a}-minus-{b} gap in {topic} in {year}?",
        "In {year}, which of {ents} showed the smallest difference between {a} and {b} {topic} "
        "({a} minus {b})?",
    ],
    "argmax_ratio": [
        "In {year}, which of {ents} had the highest ratio of {a} to {b} {topic}?",
        "Which country among {ents} had the largest {a}-to-{b} ratio of {topic} in {year}?",
    ],
    "scalar_difference": [
        "What was the difference between {a} and {b} {topic} in {ent} in {year} ({a} minus {b}), "
        "in {unit}?",
        "In {year}, how large was the {a}-minus-{b} gap in {topic} for {ent}, in {unit}?",
    ],
    "compare_greater": [
        "In {year}, was {a} or {b} {topic} higher in {ent}?",
        "Which was greater in {ent} in {year}: {a} {topic} or {b} {topic}?",
    ],
    "relative_change_compare": [
        "Between {start} and {end}, did {a} or {b} {topic} in {ent} grow by a larger percentage?",
        "Which had the larger percentage change from {start} to {end} in {ent}: {a} or {b} {topic}?",
    ],
}


def _join(names: list[str]) -> str:
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def candidate_programs(family: SourceFamily, cfg: FactoryConfig) -> list[tuple[str, str, dict, str]]:
    """(template_id, operation, program, answer_type) candidates for one family."""
    ents = [e for e, _ in family.entities]
    y0, y1 = family.years[0], family.years[-1]
    out = [
        ("argmax_difference", "difference_ratio",
         {"op": "argmax_entity", "inner_op": "difference", "year": y1, "entities": ents}, "entity"),
        ("argmin_difference", "difference_ratio",
         {"op": "argmin_entity", "inner_op": "difference", "year": y1 - 1, "entities": ents}, "entity"),
        ("argmax_ratio", "difference_ratio",
         {"op": "argmax_entity", "inner_op": "ratio", "year": y1, "entities": ents}, "entity"),
    ]
    for e in ents:
        out += [
            ("scalar_difference", "difference_ratio",
             {"op": "scalar", "inner_op": "difference", "year": y1, "entity": e,
              "decimals": cfg.answer_decimals}, "number"),
            ("compare_greater", "aligned_comparison",
             {"op": "compare_greater", "year": y1, "entity": e}, "measure"),
            ("relative_change_compare", "trend_alignment",
             {"op": "relative_change_compare", "entity": e, "start": y0, "end": y1,
              "min_observations": cfg.trend_min_observations}, "measure"),
        ]
    return out


def verbalize(template_id: str, program: dict, family: SourceFamily, paraphrase: int) -> str:
    tpl = family.template
    labels = dict(family.entities)
    ma, mb = get_measure(tpl.measure_a), get_measure(tpl.measure_b)
    fields = {"a": ma.short, "b": mb.short, "topic": tpl.topic,
              "unit": ANSWER_UNIT_TEXT[ma.dimension]}
    if "entities" in program:
        fields["ents"] = _join([labels[e] for e in program["entities"]])
    if "entity" in program:
        fields["ent"] = labels[program["entity"]]
    for k in ("year", "start", "end"):
        if k in program:
            fields[k] = program[k]
    options = TEMPLATES[template_id]
    return options[paraphrase % len(options)].format(**fields)


def _margin_ok(op: str, program: dict, margin: float, dimension: str, cfg: FactoryConfig) -> bool:
    if op == "scalar":
        return margin >= cfg.min_rounding_margin
    if op == "relative_change_compare":
        return margin >= cfg.min_trend_margin
    if program.get("inner_op") == "ratio":
        return margin >= cfg.min_ratio_margin
    return margin >= cfg.level_margin(dimension)


def _alignment(program: dict, operation: str, measures: list[str]) -> dict:
    dims = [get_measure(m).dimension for m in measures]
    if program["op"] in ("argmax_entity", "argmin_entity"):
        ents, years = program["entities"], [program["year"]]
    elif program["op"] == "relative_change_compare":
        ents, years = [program["entity"]], list(range(program["start"], program["end"] + 1))
    else:
        ents, years = [program["entity"]], [program["year"]]
    expression = {"difference": "a - b", "ratio": "a / b"}.get(program.get("inner_op"),
                  "max(a, b)" if operation == "aligned_comparison" else "argmax(rel_change)")
    return {"entity_key": "entity_id", "time_key": "year", "required_entities": list(ents),
            "required_years": list(years),
            "units": {"a": CANONICAL_UNIT[dims[0]], "b": CANONICAL_UNIT[dims[1]]},
            "expression": expression}


def _bridge_gold(q: QuestionRecord, store: ProvenanceStore, pool: list[str], verdicts: dict):
    """Minimal valid corpus evidence: valid pairs if any exist, else valid triples. Preference:
    fewest charts, then fewest lookalike variants (originals and entity-split parts first)."""
    valid = [list(p) for p, v in verdicts.items() if v.status == "valid"]
    if not valid:
        valid = [list(t) for t in itertools.combinations(pool, 3)
                 if validate_evidence_set(q, list(t), store).status == "valid"]
    if not valid:
        return None, []

    def pref(ids):
        lookalikes = sum(store.chart(c).mutation not in (None, "entity_split") for c in ids)
        return (len(ids), lookalikes, sorted(ids))

    best = min(valid, key=pref)
    role_a = q.requested_measures[0]
    best = sorted(best, key=lambda c: (store.chart(c).measure_id != role_a, c))  # role a first
    return best, valid


def generate_family_questions(family: SourceFamily, split: str, originals: dict[str, str],
                              store: ProvenanceStore, seed: int,
                              cfg: FactoryConfig = FactoryConfig()):
    """Returns (accepted QuestionRecords, rejected dicts, PairLabels)."""
    tpl = family.template
    measures = [tpl.measure_a, tpl.measure_b]
    gold = [originals["a"], originals["b"]]
    role_tables = {"a": store.table(gold[0]), "b": store.table(gold[1])}
    dimension = get_measure(tpl.measure_a).dimension
    accepted, rejected, labels, texts = [], [], [], set()

    for template_id, operation, program, answer_type in candidate_programs(family, cfg):
        key = {"lineage": family.family_id, "program": program, "measures": measures, "gold": gold}
        qid = "q_" + stable_hash(key, length=16)

        def reject(reason: str, **extra):
            rejected.append({"question_id": qid, "template_id": template_id, "program": program,
                             "reason": reason, **extra})

        try:
            result = execute(program, measures, role_tables, operation)
        except ExecutionError as exc:
            reject("gold_not_executable", error=str(exc))
            continue
        if not _margin_ok(program["op"], program, result.margin, dimension, cfg):
            reject("tie_or_rounding_sensitive", margin=result.margin)
            continue
        paraphrase = int(rng(seed, qid, "paraphrase").integers(len(TEMPLATES[template_id])))
        text = verbalize(template_id, program, family, paraphrase)
        if text in texts:
            reject("duplicate_text")
            continue

        q = QuestionRecord(
            question_id=qid, question=text, operation=operation, requested_measures=measures,
            gold_chart_ids=gold, alignment=_alignment(program, operation, measures),
            program=program, gold_answer=result.answer, answer_type=answer_type,
            answer_tolerance=0.5 * 10 ** -cfg.answer_decimals if answer_type == "number" else 0.0,
            adversarial_chart_ids=[], valid_lookalike_chart_ids=[], alternate_evidence_sets=[],
            ambiguous_chart_ids=[], lineage_group=family.family_id, split=split,
            template_id=f"{template_id}/p{paraphrase}",
        )
        q.validate()

        # exact: excluded charts cannot form a valid pair; withheld charts are never evidence
        pool = [c for c in candidate_chart_ids(q, store) if store.chart(c).in_corpus]
        single = [c for c in pool if set(measures) <= set(store.table(c)["measure_id"])]
        if single:
            reject("single_chart_sufficient", charts=single)
            continue
        verdicts = classify_pool(q, store, pool)
        bucket_of = {"valid": q.valid_lookalike_chart_ids, "invalid": q.adversarial_chart_ids,
                     "ambiguous": q.ambiguous_chart_ids}
        qgold = gold
        if all(store.chart(c).in_corpus for c in gold):
            gold_key = tuple(sorted(gold))
            if verdicts[gold_key].status != "valid":
                reject("gold_pair_not_valid", reasons=verdicts[gold_key].reason_codes)
                continue
            for (i, j), v in verdicts.items():
                if (i, j) == gold_key:
                    continue
                if v.status == "valid":
                    q.alternate_evidence_sets.append([i, j])
                # Twin classification: a chart derived from one gold chart, paired with the other.
                for twin, other in ((i, j), (j, i)):
                    parent = store.chart(twin).counterfactual_of
                    if other in gold and parent in gold and parent != other:
                        bucket_of[v.status].append(twin)
        else:  # Stage B bridge: gold evidence = preferred minimal valid corpus set (2 or 3)
            qgold, valid_sets = _bridge_gold(q, store, pool, verdicts)
            if qgold is None:
                reject("no_valid_corpus_evidence")
                continue
            q.gold_chart_ids = qgold
            q.validate()
            gold_key = tuple(sorted(qgold))
            q.alternate_evidence_sets = [s for s in valid_sets if tuple(sorted(s)) != gold_key]
            for c in pool:
                parent = store.chart(c).counterfactual_of
                if c in qgold or parent is None:
                    continue
                replaced = [g for g in qgold if g == parent or store.chart(g).counterfactual_of == parent]
                substitute = [g for g in qgold if g not in replaced] + [c]
                if replaced and len(substitute) >= 2:
                    bucket_of[validate_evidence_set(q, substitute, store).status].append(c)
        for bucket in (q.adversarial_chart_ids, q.valid_lookalike_chart_ids, q.ambiguous_chart_ids):
            bucket.sort()

        again = from_dict(QuestionRecord, to_dict(q))
        rerun = execute(again.program, again.requested_measures, role_tables, again.operation)
        if not answers_match(rerun.answer, q.gold_answer, q.answer_type, q.answer_tolerance):
            reject("round_trip_mismatch")
            continue

        texts.add(text)
        accepted.append(q)
        for (i, j), v in verdicts.items():
            ci, cj = store.chart(i), store.chart(j)
            if ci.split != split or cj.split != split:
                continue  # training labels never reference charts from another split
            if (i, j) == gold_key:
                kind = "gold"
            elif {i, j} & set(qgold) and ({ci.counterfactual_of, cj.counterfactual_of} & set(qgold)):
                kind = "twin"
            elif ci.lineage_group == cj.lineage_group == family.family_id:
                kind = "within_lineage"
            else:
                kind = "cross_lineage_topical"  # same concepts, other entities: wrong-entity negatives
            axes = ["entity", "year"] + (["unit"] if any(c["kind"] == "unit" for c in v.conversions) else [])
            labels.append(PairLabel(qid, i, j, operation, v.status, axes, v.reason_codes, kind,
                                    family.family_id, split))

        # Wrong-entity topical negatives: a bounded, deterministic sample instead of all of them.
        role_of = {get_measure(m).concept_id: role for role, m in zip(("a", "b"), measures)}
        others = sorted((cid for cid, c in store.charts.items()
                         if c.split == split and c.in_corpus and c.lineage_group != family.family_id
                         and c.concept_id in role_of and cid not in pool),
                        key=lambda cid: stable_hash([seed, qid, cid]))
        for cid in others[:cfg.max_topical_negatives]:
            want = measures[1] if role_of[store.chart(cid).concept_id] == "a" else measures[0]
            partner = next((g for g in qgold if store.chart(g).measure_id == want), None)
            if partner is None:
                continue
            v = validate_alignment(q, store.chart(cid), store.chart(partner), store)
            i, j = sorted([cid, partner])
            labels.append(PairLabel(qid, i, j, operation, v.status, ["entity", "year"],
                                    v.reason_codes, "cross_lineage_topical", family.family_id, split))
    return accepted, rejected, labels

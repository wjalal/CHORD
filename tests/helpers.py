"""Test helpers: in-memory stores built from fixture families without rendering."""

from __future__ import annotations

from chord.data.twins import family_plans
from chord.programs.execute import execute
from chord.provenance import ProvenanceStore
from chord.schemas import ChartProvenance, QuestionRecord


def store_from_family(family, split: str = "train", seed: int = 42):
    """In-memory provenance store plus {role: original_id} and {(role, mutation): twin_id}."""
    provs, tables, key_to_id, originals, by_mutation = [], {}, {}, {}, {}
    for k, p in enumerate(family_plans(family, split, seed)):
        cid = f"c_{family.family_id}_{k:02d}"
        parent = key_to_id.get(p.parent_key)
        first = p.rows.iloc[0].to_dict()
        provs.append(ChartProvenance(
            chart_id=cid, image_path=f"x/{cid}.png", image_sha256=f"sha_{cid}",
            visible_title=None, caption=None, split=split, lineage_group=family.family_id,
            source_id="fixture", source_table_id=family.family_id,
            measure_id=first["measure_id"], concept_id=first["concept_id"],
            entity_keys=sorted(p.rows["entity_id"].unique()),
            time_start=int(p.rows["year"].min()), time_end=int(p.rows["year"].max()),
            time_granularity="year", unit=first["unit"], unit_dimension=first["unit_dimension"],
            normalization=first["normalization"],
            transform="log_display" if p.y_scale == "log" else "none", chart_type=p.chart_type,
            style_theme="plain", render_seed=0, render_version="test",
            render_spec_path=f"x/{cid}.json", table_ref=f"x/{cid}.parquet",
            parents=[parent] if parent else [], counterfactual_of=parent, mutation=p.mutation,
            in_corpus=not p.withheld))
        tables[cid] = p.rows
        key_to_id[p.key] = cid
        if p.mutation is None:
            originals[p.role] = cid
        else:
            by_mutation[(p.role, p.mutation)] = cid
    return ProvenanceStore(provs, tables=tables), originals, by_mutation


def make_question(family, store, originals, program: dict, operation: str, answer_type: str,
                  split: str = "train") -> QuestionRecord:
    tpl = family.template
    measures = [tpl.measure_a, tpl.measure_b]
    gold = [originals["a"], originals["b"]]
    res = execute(program, measures, {"a": store.table(gold[0]), "b": store.table(gold[1])},
                  operation)
    return QuestionRecord(
        question_id=f"q_test_{program['op']}", question="test question", operation=operation,
        requested_measures=measures, gold_chart_ids=gold, alignment={}, program=program,
        gold_answer=res.answer, answer_type=answer_type,
        answer_tolerance=0.005 if answer_type == "number" else 0.0, adversarial_chart_ids=[],
        valid_lookalike_chart_ids=[], alternate_evidence_sets=[], ambiguous_chart_ids=[],
        lineage_group=family.family_id, split=split, template_id="test")

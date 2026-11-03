"""Stage B: bridge families whose all-entity questions need three charts."""

import itertools
from dataclasses import replace

from chord.data.twins import bridge_template
from chord.programs.oracle import judge_evidence_set, validate_alignment, validate_evidence_set
from chord.programs.questions import generate_family_questions
from tests.helpers import store_from_family


def _bridge(families, idx=0):
    fam = replace(families[idx], template=bridge_template(families[idx].template))
    store, orig, twins = store_from_family(fam)
    return fam, store, orig, twins


def test_full_role_b_chart_is_withheld_and_parts_are_complementary(families):
    _, store, orig, _ = _bridge(families)
    assert not store.chart(orig["b"]).in_corpus
    assert orig["b"] not in store.public_corpus()
    parts = [c for c, ch in store.charts.items() if ch.mutation == "entity_split"]
    assert len(parts) == 2
    e0, e1 = (set(store.table(c)["entity_id"]) for c in parts)
    assert not e0 & e1 and e0 | e1 == set(store.table(orig["b"])["entity_id"])


def test_three_chart_gold_needs_every_member(families):
    fam, store, orig, _ = _bridge(families)
    qs, rejected, _ = generate_family_questions(fam, "train", orig, store, seed=42)
    triples = [q for q in qs if len(q.gold_chart_ids) == 3]
    pairs = [q for q in qs if len(q.gold_chart_ids) == 2]
    assert triples and pairs, "all-entity questions need 3 charts; single-entity ones need 2"
    for q in qs:
        assert orig["b"] not in q.gold_chart_ids
        assert all(orig["b"] not in s for s in q.alternate_evidence_sets)
        assert store.chart(q.gold_chart_ids[0]).measure_id == q.requested_measures[0]
    for q in triples:
        g = q.gold_chart_ids
        assert validate_evidence_set(q, g, store).status == "valid"
        for i, j in itertools.combinations(g, 2):  # no 2-chart shortcut inside the gold set
            assert validate_alignment(q, store.chart(i), store.chart(j), store).status != "valid"
        assert judge_evidence_set(q, g, store)["strict_success"]
        assert not judge_evidence_set(q, g[:2], store)["strict_success"]
        assert q.adversarial_chart_ids  # e.g. the full-entity time-slice twin


def test_oracle_set_selection_finds_triples_and_pairs_cannot(families):
    from chord.selection.oracle_selector import OracleCompatibilityScorer
    from chord.selection.pair_search import select_evidence
    from chord.selection.set_search import OracleSetScorer, select_set

    fam, store, orig, _ = _bridge(families)
    qs, _, _ = generate_family_questions(fam, "train", orig, store, seed=42)
    qmap = {q.question_id: q for q in qs}
    oracle_set = OracleSetScorer(store, qmap, i_understand_this_is_an_upper_bound=True)
    oracle_pair = OracleCompatibilityScorer(store, qmap, i_understand_this_is_an_upper_bound=True)
    pool = [(c, 1.0 - 0.01 * k) for k, c in enumerate(sorted(store.public_corpus().ids()))]
    for q in qs:
        sel = select_set(q.to_public(), pool, oracle_set, k=len(pool))
        assert judge_evidence_set(q, sel.selected_chart_ids, store)["strict_success"]
        assert len(sel.selected_chart_ids) == len(q.gold_chart_ids)
        if len(q.gold_chart_ids) == 3:
            pair = select_evidence(q.to_public(), pool, oracle_pair)
            assert not judge_evidence_set(q, pair.selected_chart_ids, store)["strict_success"]


def test_parallel_oracle_selections_match_serial(families):
    from chord.selection.set_search import OracleSetScorer, select_sets_parallel

    fam, store, orig, _ = _bridge(families)
    qs, _, _ = generate_family_questions(fam, "train", orig, store, seed=42)
    oracle = OracleSetScorer(store, {q.question_id: q for q in qs}, i_understand_this_is_an_upper_bound=True)
    ids = sorted(store.public_corpus().ids())
    pools = {q.question_id: [(c, 1.0 - 0.01 * ((k * 7 + n) % len(ids))) for k, c in enumerate(ids)]
             for n, q in enumerate(qs)}
    pub = [q.to_public() for q in qs]
    serial = select_sets_parallel(pub, pools, oracle, k=len(ids), method="oracle_set", workers=1)
    forked = select_sets_parallel(pub, pools, oracle, k=len(ids), method="oracle_set", workers=3)
    assert list(forked) == list(serial)
    for qid, s in serial.items():
        f = forked[qid]
        assert (f.selected_chart_ids, f.pair_compatibility, f.score) == (s.selected_chart_ids, s.pair_compatibility, s.score)


def test_withheld_charts_never_reach_training_labels():
    from chord.data.fixture import make_fixture_families
    from chord.provenance import ProvenanceStore

    fams = make_fixture_families(n_families=4, seed=42)  # families 0 and 3: same template
    built = [_bridge(fams, k) for k in (0, 3)]
    charts = [c for _, s, _, _ in built for c in s.charts.values()]
    tables = {k: s.table(k) for _, s, _, _ in built for k in s.charts}
    store = ProvenanceStore(charts, tables=tables)
    fam, _, orig, _ = built[0]
    _, _, labels = generate_family_questions(fam, "train", orig, store, seed=42)
    assert any(lab.pair_kind == "cross_lineage_topical" for lab in labels)
    assert all(store.chart(c).in_corpus for lab in labels for c in (lab.chart_i, lab.chart_j))


def test_union_with_conflicting_values_is_invalid(families):
    fam, store, orig, twins = _bridge(families)
    qs, _, _ = generate_family_questions(fam, "train", orig, store, seed=42)
    q = next(q for q in qs if len(q.gold_chart_ids) == 3)
    a, p0, p1 = q.gold_chart_ids
    bad = store.table(p1).copy()
    bad["entity_id"] = store.table(p0)["entity_id"].iloc[0]  # overlap p0's entity...
    bad["value"] = bad["value"] + 5.0                       # ...with different values
    store._tables[p1] = bad
    assert "conflicting_values" in validate_evidence_set(q, [a, p0, p1], store).reason_codes


def test_pool_sets_are_oracle_labelled_and_deterministic(families):
    from types import SimpleNamespace

    from chord.compatibility.set_model import label_pool_sets

    fam, store, orig, _ = _bridge(families)
    qs, _, _ = generate_family_questions(fam, "train", orig, store, seed=42)
    ds = SimpleNamespace(store=store, questions=qs)
    corpus = [c for c, ch in store.charts.items() if ch.in_corpus]
    pools = {q.question_id: corpus for q in qs}
    rows = label_pool_sets(ds, "train", pools, 8, seed=7)
    assert rows == label_pool_sets(ds, "train", pools, 8, seed=7)
    assert {r["kind"] for r in rows} <= {"pool_swap", "pool_random", "non_minimal"}
    qmap = {q.question_id: q for q in qs}
    for r in rows:
        assert orig["b"] not in r["charts"] and len(set(r["charts"])) == len(r["charts"])
        v = validate_evidence_set(qmap[r["question_id"]], r["charts"], store).status
        assert r["label"] == 0 or v == "valid"
    assert any(r["label"] == 0 for r in rows)


def test_pool_sets_never_use_charts_from_another_split(families):
    from types import SimpleNamespace

    from chord.compatibility.set_model import label_pool_sets

    fam, store, orig, _ = _bridge(families)
    qs, _, _ = generate_family_questions(fam, "train", orig, store, seed=42)
    corpus = sorted(c for c, ch in store.charts.items() if ch.in_corpus)
    gold = {c for q in qs for c in q.gold_chart_ids}
    moved = [c for c in corpus if c not in gold][:3]  # pretend these belong to a test lineage
    for c in moved:
        store.charts[c] = replace(store.charts[c], split="test")
    rows = label_pool_sets(SimpleNamespace(store=store, questions=qs), "train",
                           {q.question_id: corpus for q in qs}, 8, seed=7)
    assert rows and not any(c in moved for r in rows for c in r["charts"])


def test_topk_sets_are_the_pool_prefixes_oracle_labelled_in_split(families):
    from types import SimpleNamespace

    from chord.compatibility.set_model import label_topk_sets

    fam, store, orig, _ = _bridge(families)
    qs, _, _ = generate_family_questions(fam, "train", orig, store, seed=42)
    corpus = sorted(c for c, ch in store.charts.items() if ch.in_corpus)
    moved = corpus[0]  # first in every pool; pretend it belongs to a test lineage
    store.charts[moved] = replace(store.charts[moved], split="test")
    gold_first = {q.question_id: list(q.gold_chart_ids) + [c for c in corpus if c not in q.gold_chart_ids] for q in qs}
    rows = label_topk_sets(SimpleNamespace(store=store, questions=qs), "train", gold_first)
    qmap = {q.question_id: q for q in qs}
    assert rows and {r["kind"] for r in rows} <= {"relevance_topk", "non_minimal"}
    for r in rows:
        q = qmap[r["question_id"]]
        assert moved not in r["charts"] and r["size"] in (2, 3)
        pool = [c for c in gold_first[q.question_id] if c != moved]
        assert r["charts"] == sorted(pool[:r["size"]])
        assert r["label"] == int(validate_evidence_set(q, r["charts"], store).status == "valid"
                                 and r["kind"] != "non_minimal")

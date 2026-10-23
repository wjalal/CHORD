"""test_public_feature_policy: inference-side code cannot reach private provenance or gold data."""

import pytest

from chord.io import read_jsonl
from chord.provenance import PublicCorpus
from chord.retrieval.bm25 import BM25Retriever
from chord.schemas import (PRIVATE_CHART_FIELDS, PUBLIC_CHART_FIELDS, HiddenProvenanceError,
                           PublicQuestion)
from chord.selection.oracle_selector import OracleCompatibilityScorer
from chord.selection.pair_search import select_evidence


def test_public_chart_has_no_private_fields():
    assert PUBLIC_CHART_FIELDS == {"chart_id", "image_path", "image_sha256", "visible_title", "caption"}
    for banned in ("unit", "source_id", "lineage_group", "entity_keys", "time_start", "time_end",
                   "table_ref", "mutation", "counterfactual_of", "split", "measure_id"):
        assert banned in PRIVATE_CHART_FIELDS


def test_accessing_hidden_provenance_fails_explicitly(built_fixture):
    _, _, ds = built_fixture
    chart = next(iter(ds.store.public_corpus()))
    for name in ("unit", "lineage_group", "table_ref", "mutation", "split"):
        with pytest.raises(HiddenProvenanceError):
            getattr(chart, name)
    q = ds.questions[0].to_public()
    for name in ("gold_chart_ids", "program", "gold_answer", "operation", "adversarial_chart_ids"):
        with pytest.raises(HiddenProvenanceError):
            getattr(q, name)


def test_corpus_and_retriever_reject_private_records(built_fixture):
    _, _, ds = built_fixture
    with pytest.raises(TypeError):
        PublicCorpus(ds.store.charts.values())
    with pytest.raises(TypeError):
        BM25Retriever().fit_or_load(list(ds.store.charts.values()))


def test_selector_rejects_private_question(built_fixture):
    _, _, ds = built_fixture
    with pytest.raises(TypeError):
        select_evidence(ds.questions[0], [("c_a", 1.0), ("c_b", 0.5)])


def test_public_manifests_contain_only_public_keys(built_fixture):
    dr, summary, _ = built_fixture
    base = summary["dataset_rel"]
    for row in read_jsonl(dr.path(f"{base}/manifests/public_charts.jsonl")):
        assert set(row) == PUBLIC_CHART_FIELDS
    for row in read_jsonl(dr.path(f"{base}/questions/public_questions.jsonl")):
        assert set(row) == {"question_id", "question"}


def test_public_paths_do_not_encode_provenance(built_fixture):
    _, _, ds = built_fixture
    for c in ds.store.public_corpus():
        priv = ds.store.chart(c.chart_id)
        assert c.chart_id in c.image_path
        assert priv.lineage_group not in c.image_path
        assert (priv.mutation or "original") not in c.image_path


def test_oracle_scorer_requires_explicit_upper_bound_flag(built_fixture):
    _, _, ds = built_fixture
    with pytest.raises(PermissionError):
        OracleCompatibilityScorer(ds.store, ds.questions_by_id())
    PublicQuestion("q", "text")  # public construction is unrestricted

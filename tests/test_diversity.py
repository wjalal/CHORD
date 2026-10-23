from chord.provenance import PublicCorpus
from chord.schemas import PublicQuestion, RetrievalChart
from chord.selection.diversity import select_mmr


def _c(cid, title, sha=None):
    return RetrievalChart(cid, f"x/{cid}.png", sha or f"sha_{cid}", title, None)


def test_mmr_skips_near_duplicate_text_and_identical_images():
    corpus = PublicCorpus([
        _c("a", "Female life expectancy at birth, 2016-2020"),
        _c("a_log", "Female life expectancy at birth, 2016-2020"),
        _c("a_copy", None, sha="sha_a"),
        _c("b", "Male life expectancy at birth, 2016-2020"),
        _c("f", "GDP per capita"),
    ])
    q = PublicQuestion("q", "female minus male life expectancy gap in 2020?")
    # The filler keeps min-max normalization from pinning b's relevance at 0.
    cands = [("a", 1.0), ("a_log", 0.99), ("a_copy", 0.98), ("b", 0.9), ("f", 0.0)]
    sel = select_mmr(q, cands, corpus, lam=0.5)
    assert sel.selected_chart_ids == ["a", "b"]
    assert set(sel.selected_chart_ids) <= {c for c, _ in cands}

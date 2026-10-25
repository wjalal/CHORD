"""Stage B coverage features: question-entity coverage from chart OCR text (public inputs only)."""

import numpy as np
import torch

from chord.compatibility.set_model import EntityCoverage, SetTransformer

OCR = {
    "fem": "Female unemployment rate (%)\nYear\nGuinea\nEquatorial Guinea\nChad",
    "male_a": "Male unemployment rate (%)\nYear\nEquatorial Guinea",
    "male_b": "Male unemployment rate (%)\nYear\nGuinea\nChad",
    "other": "Unemployment rate, total (%)\nYear\nNiger\nNigeria\n'16\n'20",
}
Q = "In 2020, which of Guinea, Equatorial Guinea and Chad had the highest female-to-male ratio?"


def test_gazetteer_excludes_measure_lines_and_slots_use_longest_match():
    cov = EntityCoverage(OCR)
    assert cov.lines["fem"] == {"Guinea", "Equatorial Guinea", "Chad"}
    assert cov.lines["other"] == {"Niger", "Nigeria"}
    assert cov.slots(Q) == ["Guinea", "Equatorial Guinea", "Chad"]
    assert cov.slots("Was Nigeria higher than Niger?") == ["Nigeria", "Niger"]


def test_complementary_parts_jointly_cover_the_question():
    cov = EntityCoverage(OCR)
    va, vb, vf = (cov.vector(Q, c) for c in ("male_a", "male_b", "fem"))
    s = EntityCoverage.SLOTS
    assert vf[:3].tolist() == [1, 1, 1]
    assert va[:3].tolist() == [0, 1, 0] and vb[:3].tolist() == [1, 0, 1]
    assert np.maximum(va[:s], vb[:s]).tolist() == vf[:s].tolist()
    assert va[s] == vf[s] == 3 / s
    assert vf[s + 2:].tolist() == [1, 0, 0] and va[s + 2:].tolist() == [0, 1, 0]
    assert cov.vector(Q, "other")[s + 4] == 1.0 and cov.vector(Q, "other")[:s].sum() == 0


def test_set_transformer_accepts_coverage_and_old_configs_still_load():
    m = SetTransformer(8, text_dim=4, d_model=16, cov_dim=EntityCoverage.DIM).eval()
    b, n = 2, 3
    out = m(torch.zeros(b, 8), torch.zeros(b, n, 8), torch.zeros(b, n, 4 + EntityCoverage.DIM),
            torch.zeros(b, n, dtype=torch.bool), torch.zeros(b, dtype=torch.long))
    assert out.shape == (b,)
    old = dict(m.config)
    del old["cov_dim"]
    assert SetTransformer(**old).config["cov_dim"] == 0


def test_vectorised_featurizer_matches_per_set_batch():
    from types import SimpleNamespace

    from chord.compatibility.set_model import SetFeaturizer, text_key

    rng = np.random.default_rng(0)
    ids = sorted(OCR)
    index = SimpleNamespace(ids=ids, emb=rng.normal(size=(len(ids), 8)).astype(np.float32),
                            queries={text_key(Q): rng.normal(size=8).astype(np.float32)})
    feat = SetFeaturizer(index, rng.normal(size=(len(ids), 4)).astype(np.float32), EntityCoverage(OCR))
    sets = [("fem", "male_a"), ("male_a", "male_b", "fem"), ("other", "fem", "male_b"), ("male_b", "other")]
    slow = feat.batch([Q] * len(sets), [list(s) for s in sets], ["argmax_entity"] * len(sets))
    fast = feat.batch_one_question(Q, sets, "argmax_entity")
    for a, b in zip(slow, fast):
        assert a.dtype == b.dtype and np.array_equal(a, b)


def test_role_flags_cover_owid_women_men_titles():
    from chord.compatibility.set_model import EntityCoverage

    cov = EntityCoverage({"w": "Average years of schooling, women\nHungary", "m": "Average years of schooling, men\nIraq",
                          "f": "Female unemployment rate (%)\nIsle of Man", "t": "Total population\nOman"})
    assert cov.roles == {"w": [1.0, 0.0, 0.0], "m": [0.0, 1.0, 0.0], "f": [1.0, 0.0, 0.0], "t": [0.0, 0.0, 1.0]}
    assert "Isle of Man" in cov.lines["f"]  # "Man" is a place name, not a role word

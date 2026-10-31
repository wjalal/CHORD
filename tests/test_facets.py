from types import SimpleNamespace

import torch

from chord.compatibility.finetune import FACETS, FacetHeads, FinetuneConfig, facet_labels


def test_facet_labels_from_provenance():
    p = SimpleNamespace(normalization="index_base_year", transform="none", measure_id="male_unemployment")
    assert facet_labels(p) == {"transform": FACETS["transform"].index("relative"), "role": FACETS["role"].index("male")}
    q = SimpleNamespace(normalization="none", transform="log_display", measure_id="total_life_expectancy")
    assert facet_labels(q) == {"transform": FACETS["transform"].index("log"), "role": FACETS["role"].index("total")}
    r = SimpleNamespace(normalization="none", transform="none", measure_id="private_health_exp_pc")
    assert facet_labels(r) == {"transform": 0, "role": FACETS["role"].index("other")}


def test_facet_heads_shapes_and_default_off():
    out = FacetHeads(8)(torch.zeros(5, 8))
    assert {f: tuple(v.shape) for f, v in out.items()} == {"transform": (5, 3), "role": (5, 4)}
    cfg = FinetuneConfig()
    assert cfg.facet_weight == 0.0 and cfg.exclude_lineage_prefix == "" and cfg.keep_lineages == 0

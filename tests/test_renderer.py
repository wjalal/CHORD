import io

from PIL import Image

from chord.data.renderer import check_legibility, render_png, render_with_rejection, sample_spec
from chord.data.twins import family_plans
from chord.hashing import sha256_bytes

THEMES = ["plain", "grid", "dark", "mono"]


def test_deterministic_render(families):
    rows = family_plans(families[0], "train", 42)[0].rows
    png1, spec1, _ = render_with_rejection(rows, 123, "line", "linear", THEMES)
    png2, spec2, _ = render_with_rejection(rows, 123, "line", "linear", THEMES)
    assert spec1.to_dict() == spec2.to_dict()
    assert sha256_bytes(png1) == sha256_bytes(png2)


def test_different_seed_changes_style(families):
    rows = family_plans(families[0], "train", 42)[0].rows
    specs = {str(sample_spec(rows, s, "line", "linear", THEMES).to_dict()) for s in range(8)}
    assert len(specs) > 1


def test_known_two_chart_pair_renders_legibly(families):
    plans = family_plans(families[0], "train", 42)
    originals = [p for p in plans if p.mutation is None]
    assert len(originals) == 2
    for p in originals:
        png, spec, _ = render_with_rejection(p.rows, 7, p.chart_type, p.y_scale, THEMES)
        im = Image.open(io.BytesIO(png))
        assert im.size == (spec.width_px, spec.height_px)
        assert spec.ylabel  # measure + unit always visible on the axis


def test_log_and_bar_variants_render(families):
    plans = family_plans(families[0], "train", 42)
    for p in plans:
        if p.mutation in ("log_display", "chart_type_variant"):
            png, spec, _ = render_with_rejection(p.rows, 11, p.chart_type, p.y_scale, THEMES)
            assert spec.y_scale == p.y_scale and spec.chart_type == p.chart_type


def test_accepted_render_has_no_legibility_problems(families):
    rows = family_plans(families[1], "train", 42)[0].rows
    _, spec, _ = render_with_rejection(rows, 5, "line", "linear", THEMES)
    _, problems = render_png(rows, spec)
    assert problems == []

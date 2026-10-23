from types import SimpleNamespace

from chord.evaluation.reader import answer_format, build_prompt, grade
from chord.programs.questions import TEMPLATES


def _q(answer_type, gold):
    return SimpleNamespace(answer_type=answer_type, gold_answer=gold)


def test_answer_format_from_text_matches_template_answer_types():
    expected = {"argmax_difference": "entity", "argmin_difference": "entity", "argmax_ratio": "entity",
                "scalar_difference": "number", "compare_greater": "measure",
                "relative_change_compare": "measure"}
    fields = {"a": "female", "b": "male", "topic": "unemployment rate", "unit": "percentage points",
              "ents": "A, B and C", "ent": "A", "year": 2020, "start": 2016, "end": 2020}
    for tid, kind in expected.items():
        for text in TEMPLATES[tid]:
            q = text.format(**fields)
            assert answer_format(q) == kind, q
            assert "Use only the charts shown." in build_prompt(q)


def test_grading():
    labels = {"ESP": "Spain"}
    assert grade("Spain", _q("entity", "ESP"), labels)["correct"]
    assert not grade("France", _q("entity", "ESP"), labels)["correct"]
    # "female" contains "male": parsing must use the leading word, not substring search
    assert grade("Female", _q("measure", "female_unemployment"), labels)["correct"]
    assert not grade("female", _q("measure", "male_unemployment"), labels)["correct"]
    assert grade("male.", _q("measure", "male_unemployment"), labels)["correct"]
    g = grade("about 2.0", _q("number", 2.11), labels)
    assert not g["correct"] and g["correct_lenient"]
    assert grade("2.11", _q("number", 2.11), labels)["correct"]
    assert not grade("no idea", _q("number", 2.11), labels)["correct_lenient"]

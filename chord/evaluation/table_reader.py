"""Derender-then-execute reader: answers from tables DePlot extracted from the selected charts.

Everything it uses is public: the question text, and per selected chart its DePlot table and OCR
transcript (both read from that chart's pixels). It never sees provenance or the gold program:

* the program is parsed from question text (operation words, years, the two measure words);
* entities are the derendered series names that the question text mentions;
* each chart's role (female/male) and unit (months, fraction, per 1,000) come from its visible text.

Failure is an empty answer, graded wrong.
"""

from __future__ import annotations

import re

from chord.retrieval.derender import parse_deplot

ROLE_WORDS = [("female", re.compile(r"\b(female|women|woman)\b")),
              ("male", re.compile(r"\b(male|men|man)\b"))]
UNIT_RULES = [(re.compile(r"\bmonths\b"), 1 / 12), (re.compile(r"\bfraction\b"), 100.0),
              (re.compile(r"per 1,?000 people"), 100.0)]
# OWID's relative charts ("Change in ...") plot the percent change since the first year shown (0 there); + 100 turns
# them into an index with that base, from which relative change is read like any level series. Post hoc (sg027):
# found on T4a test answers, opt-in so that the frozen reader stays the default.
CHANGE_CHART = re.compile(r"\bchange in\b")


def chart_role(text: str) -> str | None:
    t = text.lower()
    for role, rx in ROLE_WORDS:  # "female" is tested first: "female" also contains "male"
        if rx.search(t):
            return role
    return None


def unit_factor(text: str) -> float:
    t = text.lower()
    return next((f for rx, f in UNIT_RULES if rx.search(t)), 1.0)


def parse_question(q: str) -> dict:
    t = q.lower()
    roles = sorted((m.start(), r) for r in ("female", "male")
                   for m in re.finditer(rf"\b{r}\b", t))
    first = roles[0][1] if roles else "female"
    a, b = first, ("male" if first == "female" else "female")
    years = [int(y) for y in re.findall(r"\b(19\d{2}|20\d{2})\b", q)]
    if re.search(r"percentage change|grow by a larger", t):
        return {"op": "relative_change_compare", "start": min(years), "end": max(years), "a": a, "b": b}
    if re.search(r"\b(which country|which of)\b", t):
        inner = "ratio" if "ratio" in t else "difference"
        op = "argmin_entity" if "smallest" in t else "argmax_entity"
        return {"op": op, "inner_op": inner, "year": years[-1], "a": a, "b": b}
    if re.search(r"what was the difference|how large", t):
        return {"op": "scalar", "inner_op": "difference", "year": years[-1], "a": a, "b": b}
    return {"op": "compare_greater", "year": years[-1], "a": a, "b": b}


def _mentioned(question: str, labels) -> list[str]:
    t = question.lower()
    return [lab for lab in labels if lab and lab.lower() in t]


def answer(question: str, derendered: list[str], ocr: list[str], change_charts: bool = False,
           program: dict | None = None) -> dict:
    """``derendered``/``ocr``: transcripts of the selected charts, in selection order. ``change_charts``: read
    OWID "Change in" charts as an index (see :data:`CHANGE_CHART`). ``program``: an already parsed question
    (``chord/evaluation/answer_parse.py``) instead of the wording patterns of :func:`parse_question`."""
    prog = program or parse_question(question)
    values = {"female": {}, "male": {}}
    roles = []
    for dt, ot in zip(derendered, ocr):
        table = parse_deplot(dt)
        role = chart_role(ot + " " + table["title"])
        roles.append(role)
        if role is None:
            continue
        f = unit_factor(ot)
        shift = 100.0 if change_charts and CHANGE_CHART.search((ot + " " + table["title"]).lower()) else 0.0
        for label, ys in table["series"].items():
            values[role].setdefault(label.lower(), {}).update({y: v * f + shift for y, v in ys.items()})
    out = {"program": prog, "roles": roles, "answer": ""}
    va, vb = values[prog["a"]], values[prog["b"]]
    labels = sorted(set(va) & set(vb))
    try:
        if prog["op"] in ("argmax_entity", "argmin_entity"):
            y = prog["year"]
            scores = {}
            for lab in _mentioned(question, labels):
                x, z = va[lab].get(y), vb[lab].get(y)
                if x is not None and z is not None:
                    scores[lab] = x - z if prog["inner_op"] == "difference" else (x / z if z else None)
            scores = {k: v for k, v in scores.items() if v is not None}
            if scores:
                pick = (max if prog["op"] == "argmax_entity" else min)(scores, key=scores.get)
                out["answer"] = pick
        else:
            ents = sorted(_mentioned(question, labels), key=len, reverse=True)
            if not ents:
                return out
            e = ents[0]
            if prog["op"] == "scalar":
                out["answer"] = f"{va[e][prog['year']] - vb[e][prog['year']]:.2f}"
            elif prog["op"] == "compare_greater":
                out["answer"] = prog["a"] if va[e][prog["year"]] > vb[e][prog["year"]] else prog["b"]
            else:
                s, t_ = prog["start"], prog["end"]
                ra = (va[e][t_] - va[e][s]) / va[e][s]
                rb = (vb[e][t_] - vb[e][s]) / vb[e][s]
                out["answer"] = prog["a"] if ra > rb else prog["b"]
    except (KeyError, ZeroDivisionError):
        pass
    return out

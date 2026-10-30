"""Chart-to-table derendering from PIXELS with frozen DePlot (google/deplot, Pix2Struct), or with a
frozen Qwen2.5-VL prompted for the same linearized table (``VLMTableTranscriber``).

Outputs are cached with the same resumable transcript machinery as OCR
(``ocr_optional.transcribe_corpus`` / ``load_ocr``). ``parse_deplot`` turns DePlot's linearized
table into ``{series_label: {year: value}}``. Rows may be years ("2016", "16", "'16") with series
as columns, or transposed.
"""

from __future__ import annotations

import re
from pathlib import Path

from chord.hashing import stable_hash
from chord.retrieval.ocr_optional import VLMTranscriber

MODEL_ID = "google/deplot"
LICENSE = "apache-2.0"
PROMPT = "Generate underlying data table of the figure below:"
_YEAR = re.compile(r"^'?(\d{2}|\d{4})$")
_NUM = re.compile(r"-?\d+(?:[.,]\d+)?")


class DeplotTranscriber:
    name = "deplot"

    def __init__(self, model_id: str = MODEL_ID, revision: str = "main", offline: bool = False,
                 max_new_tokens: int = 512):
        import torch
        from huggingface_hub import snapshot_download
        from transformers import Pix2StructForConditionalGeneration, Pix2StructProcessor

        self.torch = torch
        local = snapshot_download(model_id, revision=revision, local_files_only=offline)
        self.model_id, self.revision = model_id, Path(local).name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self.processor = Pix2StructProcessor.from_pretrained(local)
        self.model = Pix2StructForConditionalGeneration.from_pretrained(local, dtype=self.dtype).to(self.device).eval()
        self.max_new_tokens = max_new_tokens

    def info(self) -> dict:
        return {"transcriber": self.name, "model_id": self.model_id, "revision": self.revision,
                "license": LICENSE, "prompt_hash": stable_hash(PROMPT, 16),
                "max_new_tokens": self.max_new_tokens, "decoding": "greedy", "device": self.device}

    def transcribe(self, images) -> list[str]:
        with self.torch.inference_mode():
            inp = self.processor(images=images, text=[PROMPT] * len(images), return_tensors="pt").to(self.device)
            inp["flattened_patches"] = inp["flattened_patches"].to(self.dtype)
            out = self.model.generate(**inp, max_new_tokens=self.max_new_tokens, do_sample=False)
        return self.processor.batch_decode(out, skip_special_tokens=True)


TABLE_PROMPT = ("Extract the data table underlying this chart. Output only the table, one row per line, cells "
                "separated by ' | '. The first line is 'TITLE | ' followed by the chart title (empty if none). "
                "The second line is 'Year | ' followed by every legend entry, spelled exactly as in the legend. "
                "Then write one line per year on the x-axis: the year, then each series' value read from the "
                "chart as a plain number without units.")


TABLE_PROMPT_PRECISE = TABLE_PROMPT + (
    " Read every value carefully against the y-axis tick labels and gridlines, interpolating between ticks; if "
    "the y-axis is logarithmic, interpolate on the logarithmic scale. For grouped bars, match each bar to its "
    "legend entry by color and read the top edge of the bar. Give 3 significant digits.")
TABLE_PROMPTS = {"base": TABLE_PROMPT, "precise": TABLE_PROMPT_PRECISE}


class VLMTableTranscriber(VLMTranscriber):
    """Qwen2.5-VL chart-to-table in DePlot's linearized format, so ``parse_deplot`` reads it unchanged.
    ``image_scale`` != 1 resizes each chart (bicubic) before the processor, giving the VLM more visual tokens."""
    name = "qwen2.5vl_table"
    prompt = TABLE_PROMPT

    def __init__(self, model_id: str = "Qwen/Qwen2.5-VL-7B-Instruct", revision: str = "main",
                 offline: bool = False, max_new_tokens: int = 384, prompt_variant: str = "base",
                 image_scale: float = 1.0):
        super().__init__(model_id, revision=revision, offline=offline, max_new_tokens=max_new_tokens)
        self.prompt, self.image_scale = TABLE_PROMPTS[prompt_variant], image_scale

    def info(self) -> dict:
        return {**super().info(), "image_scale": self.image_scale}

    def transcribe(self, images):
        if self.image_scale != 1.0:
            from PIL import Image

            images = [im.resize((round(im.width * self.image_scale), round(im.height * self.image_scale)),
                                Image.BICUBIC) for im in images]
        return super().transcribe(images)


# v1 (superseded on sg031): Qwen2.5-VL-7B answered "relative" for 304 / 304 absolute OWID charts; the
# "change since a starting year" wording reads as any time series. Kept for the record (run *_v1prompt).
SCHEMA_PROMPT_V1 = (
    "Look at this chart and answer with exactly four lines and nothing else:\n"
    "group: female, male, total or none (the population group the values are for)\n"
    "values: absolute or relative (relative if the chart shows an index or the change since a starting year "
    "instead of the actual values)\n"
    "measure: a short name for what is measured, without the group and without words about change or index\n"
    "years: the first and last year shown"
)
# v2: anchored on the y-axis tick labels. Chosen on train-split charts only (77 OWID, 80 WDI): absolute vs relative
# 77 / 77 and 71 / 80 (9 WDI index charts read as levels), group 157 / 157. No test chart was read.
SCHEMA_PROMPT = (
    "Answer four questions about this chart, one answer per line, in this form:\n"
    "group: female, male, total or none (the population group the values are for)\n"
    "y-axis: levels or changes (read the y-axis tick labels: 'levels' if they are ordinary values of the measure "
    "such as 45%, 60% or 72 years; 'changes' if they are changes or an index relative to the first year, such as "
    "+5%, -10%, or an index where the first year equals 100)\n"
    "measure: a short name for what is measured, without the group\n"
    "years: the first and last year shown"
)


class VLMSchemaTranscriber(VLMTranscriber):
    """Chart schema read from pixels by a VLM (group, absolute / relative, measure, years): the automatic
    alternative to the derender-then-join's hand-written OCR rules (track T4a). Parsed by ``parse_schema``."""
    name = "qwen2.5vl_schema"
    prompt = SCHEMA_PROMPT

    def __init__(self, model_id: str = "Qwen/Qwen2.5-VL-7B-Instruct", revision: str = "main",
                 offline: bool = False, max_new_tokens: int = 64):
        super().__init__(model_id, revision=revision, offline=offline, max_new_tokens=max_new_tokens)


def parse_schema(text: str) -> dict:
    """-> {"role": "female" | "male" | None, "relative": bool | None, "measure": str, "years": [int]}.
    Accepts "group: ..." lines, also as markdown ("- **Group**: ...", "2. **Y-axis**: ...", as Qwen2.5-VL-32B
    replies), or the four answers as bare lines in prompt order (as Qwen2.5-VL-7B replies)."""
    out = {"role": None, "relative": None, "measure": "", "years": []}
    lines = [ln.strip() for ln in text.lower().splitlines() if ln.strip()]
    keys = ("group", "values", "measure", "years")

    def key_of(line: str) -> str:  # strip bullets, numbering and bold; prompt v2 names the second answer "y-axis"
        k = re.sub(r"^[\s\-*\d.)]*|[\s*]*$", "", line.partition(":")[0])
        return "values" if k == "y-axis" else k

    if not any(key_of(ln) in keys for ln in lines):
        lines = [f"{k}: {v}" for k, v in zip(keys, lines)]
    for line in lines:
        key, val = key_of(line), line.partition(":")[2].strip(" *")
        if key == "group":
            out["role"] = ("female" if re.match(r"(female|wom[ae]n|girls?)\b", val) else
                           "male" if re.match(r"(male|m[ae]n|boys?)\b", val) else None)
        elif key == "values":
            out["relative"] = (True if val.startswith(("relative", "change")) else
                               False if val.startswith(("absolute", "level")) else None)
        elif key == "measure":
            out["measure"] = val.strip(" .")
        elif key == "years":
            out["years"] = sorted({int(y) for y in re.findall(r"\b(?:19|20)\d{2}\b", val)})
    return out


def _year(cell: str) -> int | None:
    m = _YEAR.match(cell.strip())
    if not m:
        return None
    y = int(m.group(1))
    return 2000 + y if y < 100 else y


def _number(cell: str) -> float | None:
    m = _NUM.search(cell.replace(" ", ""))
    return float(m.group().replace(",", "")) if m else None


def parse_deplot(text: str) -> dict:
    """-> {"title": str, "series": {label: {year: value}}}. Unparseable cells are skipped."""
    # outer pipes ("| Year | A |", common in VLM output) carry no cells
    lines = [ln.strip().strip("|").strip() for ln in text.replace("<0x0A>", "\n").split("\n")]
    lines = [ln for ln in lines if ln]
    title = ""
    if lines and lines[0].upper().startswith("TITLE"):
        title = lines[0].split("|", 1)[1].strip() if "|" in lines[0] else ""
        lines = lines[1:]
    rows = [[c.strip() for c in ln.split("|")] for ln in lines]
    while rows and len(rows[0]) < 2:  # DePlot sometimes emits a lone axis label ("Year") before the header
        rows = rows[1:]
    series: dict[str, dict[int, float]] = {}
    if not rows:
        return {"title": title, "series": series}
    title_years = {int(y) for y in re.findall(r"\b(?:19|20)\d{2}\b", title)}
    if len(title_years) == 1 and all(len(r) == 2 and _year(r[0]) is None and _number(r[1]) is not None for r in rows):
        # single-year layout ("Peru | 74.9" rows under an empty "Year |" header, as Qwen2.5-VL-32B writes a bar
        # chart of one year): the year is the one the title names
        y = title_years.pop()
        return {"title": title, "series": {r[0]: {y: _number(r[1])} for r in rows}}
    header, body = rows[0], rows[1:]
    header_years = [_year(c) for c in header[1:]]
    if header_years and all(y is not None for y in header_years):
        # transposed: each body row is a series, columns are years
        for r in body:
            if len(r) < 2:
                continue
            vals = {y: _number(c) for y, c in zip(header_years, r[1:])}
            series[r[0]] = {y: v for y, v in vals.items() if v is not None}
    else:
        names = header[1:]
        for r in body:
            y = _year(r[0]) if r else None
            if y is None:
                continue
            for name, c in zip(names, r[1:]):
                v = _number(c)
                if v is not None and name:
                    series.setdefault(name, {})[y] = v
    return {"title": title, "series": series}


def match_series(label: str, series: dict) -> str | None:
    """The key of ``series`` naming the same series as ``label``: exact (case-insensitive), else
    the unique key contained in / containing it."""
    key = label.lower().strip()
    low = {k.lower().strip(): k for k in series}
    if key in low:
        return low[key]
    hits = [k for lk, k in low.items() if lk and (lk in key or key in lk)]
    return hits[0] if len(hits) == 1 else None


def merge_tables(primary: str, secondary: str) -> str:
    """Cell-wise mean of two extractions of one chart, in DePlot's linearized format. A cell read by
    only one extractor keeps that value; series only ``secondary`` found are appended. Uses only the
    two transcripts (public, from pixels)."""
    a, b = parse_deplot(primary), parse_deplot(secondary)
    out: dict[str, dict[int, float]] = {}
    used = set()
    for lab, ys in a["series"].items():
        m = match_series(lab, b["series"])
        other = b["series"].get(m, {}) if m is not None and m not in used else {}
        if m is not None:
            used.add(m)
        out[lab] = {y: (v + other[y]) / 2 if y in other else v for y, v in ys.items()}
        out[lab].update({y: v for y, v in other.items() if y not in ys})
    for lab, ys in b["series"].items():
        if lab not in used and match_series(lab, out) is None:
            out[lab] = dict(ys)
    years = sorted({y for ys in out.values() for y in ys})
    rows = [f"TITLE | {a['title'] or b['title']}", "Year | " + " | ".join(out)]
    rows += [f"{y} | " + " | ".join(f"{ys[y]:g}" if y in ys else "" for ys in out.values()) for y in years]
    return "\n".join(rows)

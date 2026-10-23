"""Chart-to-table derendering from PIXELS with frozen DePlot (google/deplot, Pix2Struct).

Outputs are cached with the same resumable transcript machinery as OCR
(``ocr_optional.transcribe_corpus`` / ``load_ocr``). ``parse_deplot`` turns DePlot's linearized
table into ``{series_label: {year: value}}``. Rows may be years ("2016", "16", "'16") with series
as columns, or transposed.
"""

from __future__ import annotations

import re
from pathlib import Path

from chord.hashing import stable_hash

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
    lines = [ln.strip() for ln in text.replace("<0x0A>", "\n").split("\n") if ln.strip()]
    title = ""
    if lines and lines[0].upper().startswith("TITLE"):
        title = lines[0].split("|", 1)[1].strip() if "|" in lines[0] else ""
        lines = lines[1:]
    rows = [[c.strip() for c in ln.split("|")] for ln in lines]
    series: dict[str, dict[int, float]] = {}
    if not rows:
        return {"title": title, "series": series}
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

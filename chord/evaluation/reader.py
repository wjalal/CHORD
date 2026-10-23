"""Frozen-reader QA (experiment G): can a fixed VLM answer from the selected evidence?

The reader sees only the question text and the selected chart images, never provenance, tables
or the gold program. The answer format is inferred from question text alone. Grading uses the
executable gold answer.
"""

from __future__ import annotations

import re

from PIL import Image

from chord.data.units import get_measure

FORMATS = {
    "entity": "Answer with only the country name.",
    "measure": "Answer with only one word: female or male.",
    "number": "Answer with only the number (no units).",
}
_NUM = re.compile(r"-?\d+(?:\.\d+)?")


def answer_format(question: str) -> str:
    t = question.lower()
    if re.search(r"\b(which country|which of)\b", t):
        return "entity"
    if re.search(r"\b(what was the difference|how large)\b", t):
        return "number"
    return "measure"


def build_prompt(question: str) -> str:
    return (f"Use only the charts shown. {question}\n{FORMATS[answer_format(question)]}")


def grade(raw: str, q, entity_labels: dict[str, str]) -> dict:
    text = raw.strip().lower()
    out = {"raw": raw, "parsed": None, "correct": False, "correct_lenient": False}
    if q.answer_type == "entity":
        label = entity_labels[q.gold_answer].lower()
        out["parsed"] = text
        out["correct"] = out["correct_lenient"] = label in text or (text and text in label and len(text) > 3)
    elif q.answer_type == "measure":
        word = "female" if text.startswith("female") else "male" if text.startswith("male") else None
        out["parsed"] = word
        gold = get_measure(q.gold_answer).short
        out["correct"] = out["correct_lenient"] = word == gold
    else:
        m = _NUM.search(text.replace(",", ""))
        if m:
            x, g = float(m.group()), float(q.gold_answer)
            out["parsed"] = x
            out["correct"] = abs(x - g) <= max(0.1, 0.02 * abs(g))
            out["correct_lenient"] = abs(x - g) <= max(0.5, 0.10 * abs(g))
    return out


class VLMReader:
    def __init__(self, transcriber):
        """Reuses a loaded ``VLMTranscriber`` (same frozen model/processor)."""
        self.t = transcriber

    def answer(self, prompts: list[str], image_lists: list[list[Image.Image]], max_new_tokens: int = 24):
        p = self.t.processor
        texts = []
        for prompt, imgs in zip(prompts, image_lists):
            content = [{"type": "image"} for _ in imgs] + [{"type": "text", "text": prompt}]
            texts.append(p.apply_chat_template([{"role": "user", "content": content}],
                                               add_generation_prompt=True, tokenize=False))
        flat = [im for imgs in image_lists for im in imgs]
        torch = self.t.torch
        with torch.inference_mode():
            inputs = p(text=texts, images=flat or None, padding=True, return_tensors="pt").to(self.t.device)
            out = self.t.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        new = out[:, inputs["input_ids"].shape[1]:]
        return [s.strip() for s in p.batch_decode(new, skip_special_tokens=True)]

"""LLM listwise reranker baseline: a frozen instruction-tuned LLM reads the question and the visible
text of every candidate chart, and names the evidence set.

This is the "frontier-LLM listwise reranking over the top-K candidates" baseline of ``main.tex``
§Baselines, run with a local open model. Its inputs are public: the question text and each
candidate's OCR transcript (read from that chart's pixels), in BM25+OCR rank order. The prompt states
the task definition of composability (requested measures, entities, years and alignable values),
which is what the learned and schema-matching selectors are judged on; it gives no examples.

Prompt versions: ``v1`` asks for the candidate numbers only (24 new tokens); ``v2`` lets the model
think briefly and reads the numbers from its last ``Answer:`` line (1024 new tokens; at 384, a quarter of 7B replies
were cut off mid-way through the candidate list). Larger chat
models ignore v1's "numbers only" and start reasoning, so v1 truncates them; v2 is the default.
``v3`` (sg035, 2026-11-24) is v2 with a size-neutral set-size rule for ``max_size`` 3: v2's "use 3 only when no 2
charts are enough" made the 32B model answer with 2 charts on 41 / 53 three-chart questions of the v1 bridge test
(when it did name 3 it was right 11 / 12 times). v3 asks for every chart the answer needs and none it does not.
Written after seeing those v2 test replies, so v3 results are labelled as a post-hoc prompt change.
``v4`` (sg035, after v3 failed its dev gate) also drops "the smallest set" from the template and states entity coverage:
a chart covers only the countries its text names, and when one measure's countries are split across charts, each is
needed. v3's dev replies assumed one chart per measure covers every requested country. Also post hoc.

The reply is parsed into candidate numbers. A reply naming fewer valid candidates than the minimum
set size (or, for v2, with no ``Answer:`` line) is padded in rank order and flagged ``fallback``;
extra numbers beyond the maximum size are dropped.
"""

from __future__ import annotations

import re
import time

from chord.hashing import stable_hash
from chord.programs.taxonomy import parse_operation
from chord.schemas import PublicQuestion, SelectionRecord

TEMPLATE = (
    "You are choosing evidence charts for a question. Each candidate chart is described by the text "
    "visible in its image (title, axis labels, legend), transcribed automatically.\n\n"
    "Question: {question}\n\n"
    "Candidate charts:\n{candidates}\n\n"
    "Choose the smallest set of {size_rule} charts whose data, taken together, are enough to answer the "
    "question. Charts can be combined only if they show the measures the question asks about (not an "
    "overall total or a different measure), cover the countries and years it asks about, and give values "
    "that can be aligned: a series indexed to a base year cannot be compared with actual values, except "
    "when only the relative change matters.\n"
    "{reply_rule}"
)
REPLY_RULES = {
    "v1": "Reply with the candidate numbers only, separated by commas, for example: 3, 7",
    "v2": ("Think it through briefly, then give your final choice on the last line in the form "
           "'Answer: 3, 7' (candidate numbers only)."),
}
REPLY_RULES["v3"] = REPLY_RULES["v4"] = REPLY_RULES["v2"]
TEMPLATE_V4 = TEMPLATE.replace(
    "Choose the smallest set of {size_rule} charts whose data, taken together, are enough to answer the question. ",
    "Choose {size_rule} charts whose data, taken together, are enough to answer the question. A chart covers only "
    "the countries named in its text (title, legend, labels); if the countries the question asks about are split "
    "across several charts of the same measure, each of those charts is needed. ")
assert TEMPLATE_V4 != TEMPLATE
MAX_NEW_TOKENS = {"v1": 24, "v2": 1024, "v3": 1024, "v4": 1024}  # v2 replies often walk through every candidate first
_ANSWER = re.compile(r"answer\s*[:：]", re.IGNORECASE)
SIZE_RULES = {2: "exactly 2", 3: "2 or 3 (use 3 only when no 2 charts are enough)"}
SIZE_RULES_V3 = {2: SIZE_RULES[2],
                 3: ("2 or 3 (some questions need three charts, for example one per group or per period; name every "
                     "chart the answer needs and no chart it does not)")}
_INT = re.compile(r"\d+")


def describe(ocr_text: str, max_chars: int = 300) -> str:
    text = " / ".join(ln.strip() for ln in ocr_text.split("\n") if ln.strip())
    return text if len(text) <= max_chars else text[:max_chars].rstrip() + " ..."


def build_prompt(question: PublicQuestion, candidate_ids: list[str], ocr: dict[str, str],
                 max_size: int, max_chars: int = 300, version: str = "v1") -> str:
    if type(question) is not PublicQuestion:
        raise TypeError("build_prompt accepts only PublicQuestion")
    lines = [f"[{n}] {describe(ocr[c], max_chars)}" for n, c in enumerate(candidate_ids, 1)]
    return (TEMPLATE_V4 if version == "v4" else TEMPLATE).format(
        question=question.question, candidates="\n".join(lines),
        size_rule=(SIZE_RULES_V3 if version in ("v3", "v4") else SIZE_RULES)[max_size], reply_rule=REPLY_RULES[version])


def parse_reply(reply: str, candidate_ids: list[str], max_size: int, min_size: int = 2,
                version: str = "v1") -> tuple[list[str], bool]:
    """-> (selected ids in reply order, fallback flag). Numbers are 1-based candidate indices; for
    ``v2`` only the text after the last ``Answer:`` counts (none -> fallback)."""
    if version in ("v2", "v3", "v4"):
        marks = list(_ANSWER.finditer(reply))
        reply = reply[marks[-1].end():] if marks else ""
    picked = []
    for m in _INT.finditer(reply):
        n = int(m.group())
        if 1 <= n <= len(candidate_ids) and candidate_ids[n - 1] not in picked:
            picked.append(candidate_ids[n - 1])
    picked = picked[:max_size]
    fallback = len(picked) < min_size
    for c in candidate_ids:  # pad in rank order
        if len(picked) >= min_size:
            break
        if c not in picked:
            picked.append(c)
    return picked, fallback


class LLMListwiseSelector:
    """Batched greedy generation with a frozen chat model (Qwen2.5-VL used as a text-only LLM)."""

    def __init__(self, model_id: str = "Qwen/Qwen2.5-VL-7B-Instruct", offline: bool = False,
                 version: str = "v2"):
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.torch = torch
        local = snapshot_download(model_id, local_files_only=offline)
        self.model_id, self.revision = model_id, local.rstrip("/").split("/")[-1]
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self.text_only = "-VL-" not in model_id  # e.g. microsoft/phi-4 (sg032): a text chat LLM, same prompt and parsing
        if self.text_only:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self.model = AutoModelForCausalLM.from_pretrained(local, dtype=dtype).to(self.device).eval()
            self.tok = AutoTokenizer.from_pretrained(local)
            self.tok.padding_side = "left"
            if self.tok.pad_token is None:
                self.tok.pad_token = self.tok.eos_token
        else:
            self.model = AutoModelForImageTextToText.from_pretrained(local, dtype=dtype).to(self.device).eval()
            self.processor = AutoProcessor.from_pretrained(local)
            self.processor.tokenizer.padding_side = "left"
            self.tok = self.processor.tokenizer
        self.version, self.max_new_tokens = version, MAX_NEW_TOKENS[version]
        self.name = f"llm_listwise_{model_id.split('/')[-1]}"

    def info(self) -> dict:
        return {"model_id": self.model_id, "revision": self.revision, "prompt_version": self.version,
                "prompt_hash": stable_hash([TEMPLATE_V4 if self.version == "v4" else TEMPLATE, REPLY_RULES[self.version]]
                                           + ([SIZE_RULES_V3[3]] if self.version in ("v3", "v4") else []), 16),
                "max_new_tokens": self.max_new_tokens,
                "decoding": "greedy"}

    def _chat(self, prompt: str) -> str:
        if self.text_only:
            return self.tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                                tokenize=False)
        messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
        return self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)

    def generate(self, prompts: list[str], batch_tokens: int = 32768) -> list[str]:
        """Greedy replies, batched by prompt length (longest first) under a token budget."""
        tok = self.tok
        chats = [self._chat(p) for p in prompts]
        lens = [len(tok(c).input_ids) for c in chats]
        order = sorted(range(len(chats)), key=lambda i: -lens[i])
        out: list[str] = [""] * len(chats)
        i = 0
        while i < len(order):
            bs = max(1, batch_tokens // max(1, lens[order[i]]))
            idx = order[i:i + bs]
            with self.torch.inference_mode():
                if self.text_only:
                    enc = tok([chats[j] for j in idx], padding=True, return_tensors="pt",
                              add_special_tokens=False).to(self.device)
                    gen = self.model.generate(**enc, max_new_tokens=self.max_new_tokens, do_sample=False,
                                              pad_token_id=tok.pad_token_id)
                    texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
                else:
                    enc = self.processor(text=[chats[j] for j in idx], padding=True, return_tensors="pt").to(self.device)
                    gen = self.model.generate(**enc, max_new_tokens=self.max_new_tokens, do_sample=False)
                    texts = self.processor.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for j, t in zip(idx, texts):
                out[j] = t.strip()
            i += bs
        return out


def selection_record(question: PublicQuestion, method: str, candidate_ids: list[str], reply: str,
                     max_size: int, latency_ms: float, version: str = "v1") -> SelectionRecord:
    selected, fallback = parse_reply(reply, candidate_ids, max_size, version=version)
    rank = {c: n for n, c in enumerate(candidate_ids)}
    selected = sorted(selected, key=lambda c: rank[c])
    return SelectionRecord(question.question_id, method, candidate_ids, selected, {}, None, None,
                           {"reply": reply, "fallback": fallback, "set_size": len(selected)},
                           parse_operation(question.question), None, False, latency_ms)


def now_ms() -> float:
    return time.perf_counter() * 1000

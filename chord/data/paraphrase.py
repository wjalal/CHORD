"""Track T1 (paraphrased questions): the same charts, gold sets and programs, with dev / test question text
rewritten by an LLM from a different model family than the Qwen reranker baseline.

The templates name each measure with the same words as the chart titles, which is what lets the
derender-then-join baseline match concepts by token overlap. A paraphrase keeps every country and year and
the asked computation, but words the measure and the groups differently ("share of women without a job"
for "female unemployment rate").

Each paraphrase is checked mechanically (same set of years, every entity name of the original kept
verbatim, one question, different from the original, not much longer) and then by the same model as a
yes / no equivalence judge (same computation, direction and groups; this catches "female minus male"
turned around and "percentage change" turned into "change"). A failed check is retried with
sampling (seeded) up to ``max_attempts``; a question that never passes keeps its original text and is
counted in ``derivation.json``. The paraphraser sees only the public question text.

The derived dataset links every file of the source (charts, provenance, tables, labels) and rewrites only
``questions/``, so encode, OCR and derender runs of the source corpus stay valid (they check the corpus,
not the questions). Question ids are unchanged, so results pair with the clean track question by question.
"""

from __future__ import annotations

import os
import re
from datetime import datetime, timezone

from chord.hashing import sha256_file, stable_hash
from chord.io import read_json, write_json, write_jsonl
from chord.schemas import QuestionRecord, to_dict
from chord.storage import DataRoot

PROMPT = (
    "Rewrite the question below the way a different person might ask it.\n"
    "Rules:\n"
    "- Keep every country name and every year exactly as written.\n"
    "- Keep exactly what is asked: the same computation (difference, ratio, percentage change between years, "
    "which value is larger, which country is largest or smallest) and the same groups. If the question "
    "subtracts one group from the other (\"female minus male\"), keep that order (\"women minus men\"); a "
    "percentage change stays a percentage change.\n"
    "- Describe the measure in your own words instead of reusing its name from the question (for example, "
    "\"the share of the labour force without a job\" instead of \"unemployment rate\"), and use other words "
    "for female / male (for example women / men) where natural.\n"
    "- Do not add or remove information. Write a single question and nothing else.\n\n"
    "Question: {question}\n"
    "Rewritten question:"
)
JUDGE = (
    "Do these two questions ask for exactly the same thing: the same measure, groups, countries and years, "
    "the same computation and the same direction? For example, \"female minus male\" is not \"male minus "
    "female\", and a percentage change is not an absolute change. Answer yes or no.\n\n"
    "Question A: {a}\nQuestion B: {b}\nAnswer:"
)
PROMPT_HASH = stable_hash([PROMPT, JUDGE], 16)
_YEAR = re.compile(r"\b(?:19|20)\d{2}\b")


def clean_reply(reply: str) -> str:
    line = next((ln.strip() for ln in reply.strip().splitlines() if ln.strip()), "")
    line = re.sub(r"^(?:rewritten question|question)\s*:\s*", "", line, flags=re.IGNORECASE)
    return line.strip().strip('"“”').strip()


def check(original: str, para: str, entity_labels: list[str]) -> list[str]:
    """Reasons the paraphrase is rejected (empty = accepted)."""
    bad = []
    if not para:
        return ["empty"]
    if para.count("?") != 1 or not para.endswith("?"):
        bad.append("not_one_question")
    if set(_YEAR.findall(para)) != set(_YEAR.findall(original)):
        bad.append("years_changed")
    low = para.lower()
    if any(e.lower() in original.lower() and e.lower() not in low for e in entity_labels):
        bad.append("entity_dropped")
    if low.rstrip("?").strip() == original.lower().rstrip("?").strip():
        bad.append("unchanged")
    if len(para) > 2.5 * len(original) + 40:
        bad.append("too_long")
    return bad


def entity_labels(store, q: QuestionRecord) -> list[str]:
    """Display names of the question's required entities (builder-side; never shown to a selector)."""
    want = set(q.alignment.get("required_entities") or [])
    labels = {}
    for cid in q.gold_chart_ids:
        t = store.table(cid)
        labels.update({e: lab for e, lab in zip(t["entity_id"], t["entity_label"]) if e in want})
    return sorted(labels.values())


class Paraphraser:
    """Batched generation with a frozen text chat model (default: microsoft/phi-4)."""

    def __init__(self, model_id: str = "microsoft/phi-4", offline: bool = False):
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        local = snapshot_download(model_id, local_files_only=offline)
        self.model_id, self.revision = model_id, local.rstrip("/").split("/")[-1]
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(local, dtype=dtype).to(self.device).eval()
        self.tok = AutoTokenizer.from_pretrained(local)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token

    def info(self) -> dict:
        return {"model_id": self.model_id, "revision": self.revision, "prompt_hash": PROMPT_HASH,
                "max_new_tokens": 96}

    def _chats(self, prompts: list[str]) -> list[str]:
        return [self.tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True,
                                             tokenize=False) for p in prompts]

    def judge(self, pairs: list[tuple[str, str]], batch_size: int = 64) -> list[bool]:
        """Greedy yes / no: does the paraphrase ask exactly what the original asks?"""
        replies = self._run(self._chats([JUDGE.format(a=a, b=b) for a, b in pairs]), 0, batch_size, 3)
        return [r.strip().lower().startswith("yes") for r in replies]

    def generate(self, questions: list[str], attempt: int, batch_size: int = 64) -> list[str]:
        """Attempt 0 is greedy; later attempts sample (T = 0.8, top-p 0.95) with a seed per attempt."""
        return self._run(self._chats([PROMPT.format(question=q) for q in questions]), attempt, batch_size, 96)

    def _run(self, chats: list[str], attempt: int, batch_size: int, max_new_tokens: int) -> list[str]:
        out = []
        for b in range(0, len(chats), batch_size):
            if attempt:
                self.torch.manual_seed(1000 * attempt + b)
            enc = self.tok(chats[b:b + batch_size], return_tensors="pt", padding=True,
                           add_special_tokens=False).to(self.device)
            kw = {"do_sample": True, "temperature": 0.8, "top_p": 0.95} if attempt else {"do_sample": False}
            with self.torch.inference_mode():
                gen = self.model.generate(**enc, max_new_tokens=max_new_tokens, pad_token_id=self.tok.pad_token_id,
                                          **kw)
            out += self.tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        return out


def write_derived_dataset(data_root: DataRoot, src_rel: str, dst_rel: str, questions: list[QuestionRecord],
                          derivation: dict) -> dict:
    """Link everything of ``src_rel`` except ``questions/`` and the manifest; write the new questions."""
    src, dst = data_root.path(src_rel), data_root.path(dst_rel)
    if dst.exists():
        raise FileExistsError(f"{dst_rel} exists; derived datasets are never overwritten")
    dst.mkdir(parents=True)
    for entry in sorted(os.listdir(src)):
        if entry not in ("questions", "dataset_manifest.json"):
            os.symlink(src / entry, dst / entry)
    (dst / "questions").mkdir()
    os.symlink(src / "questions" / "rejected.jsonl", dst / "questions" / "rejected.jsonl")
    write_jsonl(dst / "questions" / "questions.jsonl", [to_dict(q) for q in questions])
    write_jsonl(dst / "questions" / "public_questions.jsonl", [to_dict(q.to_public()) for q in questions])
    manifest = read_json(src / "dataset_manifest.json")
    files = dict(manifest["files"])
    for name in ("questions.jsonl", "public_questions.jsonl"):
        files[f"questions/{name}"] = sha256_file(dst / "questions" / name)
    write_json(dst / "derivation.json", derivation)
    files["derivation.json"] = sha256_file(dst / "derivation.json")
    manifest.update({"files": files, "dataset_hash": stable_hash(files), "dataset_rel": dst_rel,
                     "created_utc": datetime.now(timezone.utc).isoformat(),
                     "derived_from": {"dataset_rel": src_rel, "dataset_hash": manifest["dataset_hash"]}})
    write_json(dst / "dataset_manifest.json", manifest)
    return manifest

"""Visible-text transcription from chart PIXELS with a frozen VLM (an OCR substitute).

The transcriber sees only the image and a fixed prompt, never provenance. Output is cached per
chart in resumable shard files keyed by image hash, model revision and prompt hash, and must be
reported as its own input modality ("visible_text+ocr"), never mixed silently with image-only
results.

Qwen2.5-VL-3B-Instruct is distributed under the Qwen Research License (non-commercial research
use); 7B is Apache-2.0. The license id is recorded in every run.
"""

from __future__ import annotations

import time
from pathlib import Path

from PIL import Image

from chord.hashing import sha256_file, stable_hash
from chord.io import read_json, write_json
from chord.provenance import PublicCorpus
from chord.storage import DataRoot

MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
LICENSES = {"Qwen/Qwen2.5-VL-3B-Instruct": "qwen-research (Qwen Research License Agreement)",
            "Qwen/Qwen2.5-VL-7B-Instruct": "apache-2.0",
            "Qwen/Qwen2.5-VL-32B-Instruct": "apache-2.0"}
PROMPT = ("Transcribe every piece of text that is visible in this chart image: the title, axis "
          "labels, tick labels, legend entries and any notes. Output only the transcribed text, "
          "one item per line, with no commentary.")


class VLMTranscriber:
    name = "qwen2.5vl3b_transcribe"
    prompt = PROMPT

    def __init__(self, model_id: str = MODEL_ID, revision: str = "main", offline: bool = False,
                 max_new_tokens: int = 256):
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.torch = torch
        local = snapshot_download(model_id, revision=revision, local_files_only=offline)
        self.model_id, self.revision = model_id, Path(local).name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self.model = AutoModelForImageTextToText.from_pretrained(local, dtype=dtype).to(self.device).eval()
        self.processor = AutoProcessor.from_pretrained(local)
        self.processor.tokenizer.padding_side = "left"
        self.max_new_tokens = max_new_tokens

    def info(self) -> dict:
        return {"transcriber": self.name, "model_id": self.model_id, "revision": self.revision,
                "license": LICENSES.get(self.model_id, "unknown: check the model card"),
                "prompt_hash": stable_hash(self.prompt, 16),
                "max_new_tokens": self.max_new_tokens, "decoding": "greedy",
                "device": self.device}

    def transcribe(self, images: list[Image.Image]) -> list[str]:
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": self.prompt}]}]
        prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        with self.torch.inference_mode():
            inputs = self.processor(text=[prompt] * len(images), images=images, padding=True,
                                    return_tensors="pt").to(self.device)
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        new = out[:, inputs["input_ids"].shape[1]:]
        return [t.strip() for t in self.processor.batch_decode(new, skip_special_tokens=True)]


def cache_key(info: dict) -> str:
    fields = {k: info[k] for k in ("model_id", "revision", "prompt_hash", "max_new_tokens")}
    if info.get("image_scale", 1.0) != 1.0:  # only when set, so existing caches keep their keys
        fields["image_scale"] = info["image_scale"]
    return stable_hash(fields, 16)


def transcribe_corpus(data_root: DataRoot, corpus: PublicCorpus, run_rel: str, transcriber,
                      shard_size: int = 32, batch_size: int = 8, sampler=None,
                      max_shards: int | None = None) -> dict:
    """Resumable: each completed shard is one atomic JSON file; existing shards are verified."""
    charts = list(corpus)
    info = transcriber.info()
    key = cache_key(info)
    run_dir = data_root.path(run_rel)
    n_shards = (len(charts) + shard_size - 1) // shard_size
    ran = []
    for s in range(n_shards):
        path = run_dir / "shards" / f"shard_{s:05d}.json"
        part = charts[s * shard_size:(s + 1) * shard_size]
        if path.exists():
            prev = read_json(path)
            if prev["key"] == key and [r["chart_id"] for r in prev["rows"]] == [c.chart_id for c in part]:
                continue
        if max_shards is not None and len(ran) >= max_shards:
            break
        t0 = time.perf_counter()
        rows = []
        for b in range(0, len(part), batch_size):
            batch = part[b:b + batch_size]
            imgs = []
            for c in batch:
                with Image.open(data_root.path(c.image_path)) as im:
                    imgs.append(im.convert("RGB"))
            for c, text in zip(batch, transcriber.transcribe(imgs)):
                rows.append({"chart_id": c.chart_id, "image_sha256": c.image_sha256, "text": text})
        write_json(path, {"key": key, "rows": rows})
        ran.append(s)
        if sampler:
            dt = time.perf_counter() - t0
            sampler.sample(event="ocr_shard", shard=s, n_images=len(part), seconds=round(dt, 2),
                           images_per_s=round(len(part) / dt, 3))
    done = sum(1 for s in range(n_shards) if (run_dir / "shards" / f"shard_{s:05d}.json").exists())
    status = {"ran": ran, "done": done, "pending": n_shards - done, "complete": done == n_shards}
    if status["complete"]:
        texts = {}
        for s in range(n_shards):
            for r in read_json(run_dir / "shards" / f"shard_{s:05d}.json")["rows"]:
                texts[r["chart_id"]] = r
        write_json(run_dir / "ocr.json", {"info": info, "key": key, "texts": texts})
        write_json(run_dir / "ocr_manifest.json", {
            **info, "key": key, "n": len(texts), "ocr_sha256": sha256_file(run_dir / "ocr.json"),
            "charts": stable_hash([(c.chart_id, c.image_sha256) for c in charts])})
    return status


def load_ocr(data_root: DataRoot, run_rel: str, corpus: PublicCorpus) -> dict[str, str]:
    run_dir = data_root.path(run_rel)
    manifest = read_json(run_dir / "ocr_manifest.json")
    if sha256_file(run_dir / "ocr.json") != manifest["ocr_sha256"]:
        raise RuntimeError(f"{run_rel}/ocr.json does not match its manifest")
    if manifest["charts"] != stable_hash([(c.chart_id, c.image_sha256) for c in corpus]):
        raise RuntimeError(f"{run_rel} was transcribed for a different corpus")
    return {cid: r["text"] for cid, r in read_json(run_dir / "ocr.json")["texts"].items()}

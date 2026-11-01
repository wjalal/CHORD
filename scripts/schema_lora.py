"""A provenance-trained VLM schema reader: LoRA on Qwen2.5-VL-7B for the y-axis (levels / changes) answer.

    python scripts/schema_lora.py --data-root /scratch/<user>/chord train --dataset <ds> --schema runs/vlmschema7b_<tag> \\
        --exclude-lineage-prefix owidg_ --output-dir runs/lora_schema7b_<name>
    python scripts/schema_lora.py --data-root ... apply --adapter runs/lora_schema7b_<name> --dataset <ds> \\
        --schema runs/vlmschema7b_<tag> --output-dir runs/loraschema_<name>_<tag>

Roadmap item 1 (sg020): main.tex's learned virtual schema with a VLM backbone. The frozen 7B / 32B readers miss our
renderer's index axes; linear facet heads on frozen SigLIP learn them but do not transfer to OWID; fine-tuning the
SigLIP encoder destroys transfer. Here the VLM keeps its general chart reading and LoRA teaches only the y-axis
convention: each training target is the *base VLM's own reply* to the frozen schema prompt with its y-axis line set
from provenance (relative = index / change since a base year). Provenance is a training target only.

``apply`` reads every chart of a dataset with the adapter and writes a derived schema run: the base VLM's group,
measure and years with the adapter's y-axis answer (``derived_from`` = the base run, so its question parse applies).
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path


def _target(base_text: str, relative: bool) -> str:
    from chord.retrieval.derender import parse_schema

    s = parse_schema(base_text)
    return (f"group: {s['role'] or 'total'}\ny-axis: {'changes' if relative else 'levels'}\n"
            f"measure: {s['measure']}\nyears: {', '.join(map(str, s['years']))}")


def _load(model_id: str, adapter: str | None = None):
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForImageTextToText, AutoProcessor

    local = snapshot_download(model_id, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(local, dtype=torch.bfloat16).to("cuda")
    proc = AutoProcessor.from_pretrained(local)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    return model, proc


def train(args, dr, ds) -> None:
    import torch
    from peft import LoraConfig, get_peft_model
    from PIL import Image

    from chord.compatibility.labels import dropped_train_lineages
    from chord.io import read_json, write_json
    from chord.retrieval.derender import SCHEMA_PROMPT

    out = dr.path(args.output_dir)
    if (out / "adapter_config.json").exists():
        raise SystemExit(f"{args.output_dir} exists")
    base = read_json(dr.path(args.schema) / "ocr.json")["texts"]
    drop = dropped_train_lineages(ds, args.exclude_lineage_prefix, args.keep_lineages)
    charts = [p for p in ds.store.charts.values() if p.split == "train" and p.lineage_group not in drop
              and p.chart_id in base]
    items = [(p, _target(base[p.chart_id]["text"], p.normalization == "index_base_year")) for p in charts]
    model, proc = _load(args.model_id)
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05,
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                                             task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    user = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": SCHEMA_PROMPT}]}]
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    model.train()
    log, t0, step = [], time.perf_counter(), 0
    for epoch in range(args.epochs):
        order = items[:]
        rng.shuffle(order)
        for p, target in order:
            with Image.open(dr.path(p.image_path)) as im:
                img = im.convert("RGB")
            prompt = proc.apply_chat_template(user, add_generation_prompt=True, tokenize=False)
            enc_p = proc(text=[prompt], images=[img], return_tensors="pt")
            enc = proc(text=[prompt + target + "<|im_end|>"], images=[img], return_tensors="pt").to("cuda")
            labels = enc["input_ids"].clone()
            labels[:, :enc_p["input_ids"].shape[1]] = -100  # loss on the answer only
            loss = model(**enc, labels=labels).loss / args.accum
            loss.backward()
            step += 1
            if step % args.accum == 0:
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
            if step % 100 == 0:
                log.append({"step": step, "epoch": epoch, "loss": float(loss) * args.accum,
                            "seconds": round(time.perf_counter() - t0, 1)})
                print(log[-1], flush=True)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    for f in out.iterdir():  # safetensors writes the weights owner-only (0600); other team accounts must read them
        f.chmod(0o660)
    write_json(out / "train_manifest.json", {
        "dataset": args.dataset, "schema": args.schema, "model_id": args.model_id, "train_charts": len(items),
        "relative": sum("changes" in t for _, t in items), "exclude_lineage_prefix": args.exclude_lineage_prefix,
        "keep_lineages": args.keep_lineages, "epochs": args.epochs, "lr": args.lr, "rank": args.rank,
        "accum": args.accum, "seed": args.seed, "log": log, "seconds": round(time.perf_counter() - t0, 1)})


def apply(args, dr, ds) -> None:
    import torch
    from PIL import Image

    from chord.hashing import sha256_file
    from chord.io import read_json, write_json
    from chord.retrieval.derender import SCHEMA_PROMPT, parse_schema

    out = dr.path(args.output_dir)
    if (out / "ocr.json").exists():
        raise SystemExit(f"{args.output_dir} exists")
    src = dr.path(args.schema)
    texts = read_json(src / "ocr.json")
    ids = sorted(texts["texts"])
    replies, changed = {}, 0
    if args.replies_from:
        replies = read_json(dr.path(args.replies_from) / "lora_replies.json")
        ids = []  # nothing to generate
    else:
        tm = read_json(dr.path(args.adapter) / "train_manifest.json")
        model, proc = _load(tm["model_id"], dr.path(args.adapter))
        model.eval()
        proc.tokenizer.padding_side = "left"
        prompt = proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text",
                                           "text": SCHEMA_PROMPT}]}], add_generation_prompt=True, tokenize=False)
    for b in range(0, len(ids), args.batch_size):
        part = ids[b:b + args.batch_size]
        imgs = []
        for c in part:
            with Image.open(dr.path(ds.store.chart(c).image_path)) as im:
                imgs.append(im.convert("RGB"))
        with torch.inference_mode():
            enc = proc(text=[prompt] * len(imgs), images=imgs, padding=True, return_tensors="pt").to("cuda")
            gen = model.generate(**enc, max_new_tokens=64, do_sample=False)
        for c, t in zip(part, proc.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)):
            replies[c] = t.strip()
    for c, rec in texts["texts"].items():
        s, rel = parse_schema(rec["text"]), bool(parse_schema(replies[c])["relative"])
        changed += rel != bool(s["relative"])
        rec["text"] = (f"group: {s['role'] or 'total'}\ny-axis: {'changes' if rel else 'levels'}\n"
                       f"measure: {s['measure']}\nyears: {', '.join(map(str, s['years']))}")
    out.mkdir(parents=True)
    write_json(out / "lora_replies.json", replies)
    write_json(out / "ocr.json", texts)
    manifest = read_json(src / "ocr_manifest.json")
    manifest["ocr_sha256"] = sha256_file(out / "ocr.json")
    manifest["derived_from"] = args.schema
    manifest["facet_head"] = {"lora_adapter": args.adapter, "replies_from": args.replies_from,
                              "replaced": "y-axis (relative / level) only"}
    write_json(out / "ocr_manifest.json", manifest)
    print(json.dumps({"charts": len(texts["texts"]), "relative_answer_changed": changed}), flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    a = sub.add_parser("apply")
    for s in (t, a):
        s.add_argument("--dataset", required=True)
        s.add_argument("--schema", required=True, help="base derender --kind vlm_schema run")
        s.add_argument("--output-dir", required=True)
    t.add_argument("--model-id", default="Qwen/Qwen2.5-VL-7B-Instruct")
    t.add_argument("--exclude-lineage-prefix", default=None)
    t.add_argument("--keep-lineages", type=int, default=0)
    t.add_argument("--epochs", type=int, default=2)
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--rank", type=int, default=16)
    t.add_argument("--accum", type=int, default=8)
    t.add_argument("--seed", type=int, default=42)
    a.add_argument("--adapter", required=True)
    a.add_argument("--replies-from", default=None,
                   help="reuse an earlier apply run's lora_replies.json (no model load), e.g. onto another base schema")
    a.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    from chord.data.build import load_dataset
    from chord.storage import DataRoot

    dr = DataRoot(Path(args.data_root))
    ds = load_dataset(dr, args.dataset)
    (train if args.cmd == "train" else apply)(args, dr, ds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

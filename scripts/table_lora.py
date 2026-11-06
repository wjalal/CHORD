"""A provenance-trained chart-to-table reader: LoRA on Qwen2.5-VL-7B with the frozen table prompt.

    python scripts/table_lora.py --data-root /scratch/<user>/chord train --dataset <ds> --tables runs/vlmtable7b_<tag> \\
        --exclude-lineage-prefix owidg_ --output-dir runs/lora_table7b_<name>
    python scripts/table_lora.py --data-root ... apply --adapter runs/lora_table7b_<name> --dataset <ds> \\
        --tables runs/vlmtable7b_<tag> --output-dir runs/loratable7b_<name>_<tag>

sg020, after the schema LoRA (scripts/schema_lora.py): answers are reader-bound (T4a gold evidence answers 0.68; 7B
cells within 5% for 78-90% of values). Each training target is the base reader's own reply with its TITLE line and
its header (legend names, spelled as the model reads them) kept, and every value row replaced by the displayed
provenance table: the series the base reply names, matched to provenance entity labels, at every displayed year.
Charts whose legend names cannot all be matched are left out. Provenance is a training target only.

``apply`` writes a regular derender run (``ocr.json`` + manifest over the same corpus) that ``table-qa --derender``
and ``--derender-join`` accept.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path


def _fmt(v: float) -> str:
    return f"{v:.3g}" if abs(v) < 1000 else f"{v:.0f}"


def _target(base_text: str, table) -> str | None:
    """The base reply's TITLE and header with provenance values; None if a series cannot be matched."""
    from chord.retrieval.derender import match_series, parse_deplot

    base = parse_deplot(base_text)
    names = list(base["series"]) or None
    labels = {str(lab): g for lab, g in table.groupby("entity_label")}
    if not names:
        return None
    cols = []
    for name in names:
        key = match_series(name, {lab: None for lab in labels})
        if key is None:
            return None
        cols.append((name, labels[key].set_index("year")["value"]))
    years = sorted({int(y) for _, s in cols for y in s.index})
    rows = [f"TITLE | {base['title']}", "Year | " + " | ".join(n for n, _ in cols)]
    rows += [f"{y} | " + " | ".join(_fmt(float(s[y])) if y in s.index else "" for _, s in cols) for y in years]
    return "\n".join(rows)


def train(args, dr, ds) -> None:
    import torch
    from peft import LoraConfig, get_peft_model
    from PIL import Image

    from chord.compatibility.labels import dropped_train_lineages
    from chord.io import read_json, write_json
    from chord.retrieval.derender import TABLE_PROMPT
    from scripts.schema_lora import _load

    out = dr.path(args.output_dir)
    if (out / "adapter_config.json").exists():
        raise SystemExit(f"{args.output_dir} exists")
    base = read_json(dr.path(args.tables) / "ocr.json")["texts"]
    drop = dropped_train_lineages(ds, args.exclude_lineage_prefix, args.keep_lineages)
    items, skipped = [], 0
    for p in ds.store.charts.values():
        if p.split != "train" or p.lineage_group in drop or p.chart_id not in base:
            continue
        t = _target(base[p.chart_id]["text"], ds.store.table(p.chart_id))
        if t is None:
            skipped += 1
        else:
            items.append((p, t))
    print(f"train charts {len(items)}, skipped (unmatched legend) {skipped}", flush=True)
    model, proc = _load(args.model_id)
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05,
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                                             task_type="CAUSAL_LM"))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    user = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": TABLE_PROMPT}]}]
    prompt = proc.apply_chat_template(user, add_generation_prompt=True, tokenize=False)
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
            enc_p = proc(text=[prompt], images=[img], return_tensors="pt")
            enc = proc(text=[prompt + target + "<|im_end|>"], images=[img], return_tensors="pt").to("cuda")
            labels = enc["input_ids"].clone()
            labels[:, :enc_p["input_ids"].shape[1]] = -100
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
        "dataset": args.dataset, "tables": args.tables, "model_id": args.model_id, "train_charts": len(items),
        "skipped_unmatched": skipped, "exclude_lineage_prefix": args.exclude_lineage_prefix,
        "keep_lineages": args.keep_lineages, "epochs": args.epochs, "lr": args.lr, "rank": args.rank,
        "accum": args.accum, "seed": args.seed, "log": log, "seconds": round(time.perf_counter() - t0, 1)})


def apply(args, dr, ds) -> None:
    import torch
    from PIL import Image

    from chord.hashing import sha256_file
    from chord.io import read_json, write_json
    from chord.retrieval.derender import TABLE_PROMPT
    from scripts.schema_lora import _load

    out = dr.path(args.output_dir)
    if (out / "ocr.json").exists():
        raise SystemExit(f"{args.output_dir} exists")
    src = dr.path(args.tables)
    texts = read_json(src / "ocr.json")
    tm = read_json(dr.path(args.adapter) / "train_manifest.json")
    model, proc = _load(tm["model_id"], dr.path(args.adapter))
    model.eval()
    proc.tokenizer.padding_side = "left"
    prompt = proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text",
                                       "text": TABLE_PROMPT}]}], add_generation_prompt=True, tokenize=False)
    ids = sorted(texts["texts"])
    for b in range(0, len(ids), args.batch_size):
        part = ids[b:b + args.batch_size]
        imgs = []
        for c in part:
            with Image.open(dr.path(ds.store.chart(c).image_path)) as im:
                imgs.append(im.convert("RGB"))
        with torch.inference_mode():
            enc = proc(text=[prompt] * len(imgs), images=imgs, padding=True, return_tensors="pt").to("cuda")
            gen = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False)
        for c, t in zip(part, proc.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)):
            texts["texts"][c]["text"] = t.strip()
    out.mkdir(parents=True)
    write_json(out / "ocr.json", texts)
    manifest = read_json(src / "ocr_manifest.json")
    manifest["ocr_sha256"] = sha256_file(out / "ocr.json")
    manifest["derived_from"] = args.tables
    manifest["lora_adapter"] = args.adapter
    write_json(out / "ocr_manifest.json", manifest)
    print(json.dumps({"charts": len(ids)}), flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    a = sub.add_parser("apply")
    for s in (t, a):
        s.add_argument("--dataset", required=True)
        s.add_argument("--tables", required=True, help="base derender --kind vlm_table run (7B)")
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
    a.add_argument("--batch-size", type=int, default=16)
    a.add_argument("--max-new-tokens", type=int, default=384, help="table budget (larger for charts with more values)")
    args = ap.parse_args()

    from chord.data.build import load_dataset
    from chord.storage import DataRoot

    dr = DataRoot(Path(args.data_root))
    ds = load_dataset(dr, args.dataset)
    (train if args.cmd == "train" else apply)(args, dr, ds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

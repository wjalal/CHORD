"""Job entry points (encode, evaluate) with run records, budget checks, resume and handoff.

Call these through ``python -m chord.cli encode|evaluate ...``. Each job writes
``runs/<run>/{run.json, resources.jsonl, metrics.json, handoff.md}``.
"""

from __future__ import annotations

import io
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from chord.cluster.budget import BudgetLedger
from chord.cluster.handoff import write_handoff
from chord.cluster.manifest import ResourceSampler, RunExistsError, create_run, finalize_run
from chord.data.build import load_dataset
from chord.hashing import stable_hash
from chord.io import atomic_write_bytes, atomic_write_text, read_json, write_json, write_jsonl
from chord.schemas import to_dict
from chord.storage import DataRoot


def _resume_command() -> list[str]:
    return ["python", "-m", "chord.cli"] + sys.argv[1:]


def _peak_gpu_mb() -> float | None:
    try:
        import torch
        return torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else None
    except ImportError:
        return None


def pool_texts(data_root: DataRoot, ds, pool_dataset_rel: str | None):
    """``qs -> PublicQuestions`` used to build candidate pools. By default each question's own text; with
    ``pool_dataset_rel`` (retrieval-controlled diagnostic for a derived track such as T1), the text of the
    same question id in that dataset, which must have the same ids and gold sets. Selectors still read
    ``ds``'s own text."""
    if not pool_dataset_rel:
        return lambda qs: [q.to_public() for q in qs]
    other = load_dataset(data_root, pool_dataset_rel).questions_by_id()
    for q in ds.questions:
        o = other.get(q.question_id)
        if o is None or o.gold_chart_ids != q.gold_chart_ids or o.split != q.split:
            raise ValueError(f"{pool_dataset_rel} does not pair question by question with {ds.dataset_rel}")
    return lambda qs: [other[q.question_id].to_public() for q in qs]


def run_encode(data_root: DataRoot, dataset_rel: str, run_rel: str, owner: str, *, ledger_path: str,
               model_id: str, revision: str = "main", device: str = "auto", dtype: str = "float16",
               batch_size: int = 64, shard_size: int = 512, max_shards: int | None = None,
               offline: bool = False, planned_hours: float = 1.0, dry_run: bool = False) -> int:
    ds = load_dataset(data_root, dataset_rel)  # verifies every dataset file hash
    corpus, public = ds.store.public_corpus(), ds.public_questions()
    ledger = BudgetLedger.load(ledger_path)
    decision = ledger.check(owner, planned_hours)
    plan = {"job": "encode", "owner": owner, "dataset": dataset_rel, "dataset_hash": ds.dataset_hash,
            "n_images": len(corpus), "n_queries": len({q.question for q in public}),
            "shards": math.ceil(len(corpus) / shard_size), "shard_size": shard_size,
            "batch_size": batch_size, "model_id": model_id, "revision": revision,
            "device": device, "dtype": dtype, "planned_hours": planned_hours,
            "budget": {"allowed": decision.allowed, "consumed_h": decision.consumed_hours,
                       "remaining_after_h": decision.remaining_after, "warnings": decision.warnings},
            "outputs": [f"{run_rel}/{n}" for n in ("embeddings.npy", "chart_ids.json", "queries.npy",
                                                   "query_ids.json", "index_manifest.json",
                                                   "run.json", "handoff.md")]}
    print(json.dumps(plan, indent=2))
    if dry_run:
        return 0
    if not decision.allowed:
        print(f"refusing: {decision.reason}", file=sys.stderr)
        return 1

    run_json = data_root.path(run_rel) / "run.json"
    if run_json.exists():
        if read_json(run_json)["status"] == "completed":
            print(f"{run_rel} is already complete; nothing to do")
            return 0
        print(f"resuming {run_rel}")
    else:
        create_run(data_root, run_rel, owner, {k: plan[k] for k in plan if k not in ("budget", "outputs")},
                   ds.dataset_hash, planned_hours=planned_hours)
    sampler = ResourceSampler(data_root, run_rel)

    from chord.retrieval.embed import encode_corpus, encode_queries, write_index_manifest
    from chord.retrieval.siglip2 import SigLIP2Encoder

    t0 = time.perf_counter()
    encoder = SigLIP2Encoder(model_id, revision, device, dtype, offline)
    info = encoder.info()
    sampler.sample(event="model_loaded", seconds=round(time.perf_counter() - t0, 2), **info)
    t1 = time.perf_counter()
    status = encode_corpus(data_root, corpus, ds.dataset_hash, run_rel, encoder,
                           batch_size=batch_size, shard_size=shard_size, max_shards=max_shards,
                           sampler=sampler)
    encode_s = time.perf_counter() - t1
    if not status["complete"]:
        finalize_run(data_root, run_rel, "interrupted", extra={"encoder": info})
        write_handoff(data_root, run_rel, owner, [f"{run_rel}/shards"],
                      last_completed=f"{status['done']}/{status['done'] + status['pending']} shards",
                      resume_command=_resume_command(), remaining_budget_h=None,
                      pending=[f"{status['pending']} shards", "query encoding", "index manifest"])
        print(f"stopped with {status['pending']} shards pending; re-run the same command to resume")
        return 3

    q = encode_queries(data_root, public, run_rel, encoder)
    manifest = write_index_manifest(data_root, run_rel, status["meta"],
                                    {"n": status["n"], "dim": status["dim"], "dataset_rel": dataset_rel,
                                     "encoder_info": info, **q})
    ran = len(status["ran"])
    images_this_session = sum(min(shard_size, len(corpus) - i * shard_size) for i in status["ran"])
    metrics = {"n_images": status["n"], "dim": status["dim"], "n_queries": q["n_queries"],
               "shards_encoded_this_session": ran, "encode_seconds": round(encode_s, 2),
               "images_per_s": round(images_this_session / encode_s, 2) if ran and encode_s else None,
               "peak_gpu_mem_mb": _peak_gpu_mb(), "gpu_name": info.get("gpu_name")}
    sampler.sample(event="done", **metrics)
    record = finalize_run(data_root, run_rel, "completed", metrics=metrics, extra={"encoder": info})
    files = [f"{run_rel}/{n}" for n in list(manifest["files"]) + ["index_manifest.json"]]
    write_handoff(data_root, run_rel, owner, files, last_completed="all shards + queries",
                  resume_command=["python", "-m", "chord.cli", "evaluate", "--dataset", dataset_rel,
                                  "--retriever", "siglip2", "--index", run_rel,
                                  "--data-root", str(data_root.root)],
                  remaining_budget_h=None, pending=["evaluate", "Phase 3 pair-model training"],
                  notes=f"Observed wall time for this run record: {record['observed_hours']:.3f} h. "
                        "Record allocated node-hours from the scheduler with `chord.cli budget record`.")
    print(json.dumps(metrics, indent=2))
    return 0


def run_train_pair(data_root: DataRoot, dataset_rel: str, index_rel: str, run_rel: str, owner: str,
                   cfg, *, ledger_path: str, planned_hours: float = 1.0, device: str = "auto",
                   dry_run: bool = False, max_steps: int | None = None) -> int:
    import torch

    from chord.compatibility.labels import build_pair_data, dropped_train_lineages, load_index
    from chord.compatibility.train import (best_threshold, fit_temperature, grouped, pair_metrics,
                                           predict_logits, sigmoid, train_pair_model)

    from chord.retrieval.embed import load_chart_texts

    ds = load_dataset(data_root, dataset_rel)
    index = load_index(data_root, ds, index_rel)
    text_vecs = load_chart_texts(data_root, index_rel, index.ids) if cfg.use_ocr_text else None
    drop = dropped_train_lineages(ds, cfg.exclude_lineage_prefix, cfg.keep_lineages)
    data = {s: build_pair_data(data_root, ds, index, s,
                               exclude_invalid_twins=cfg.exclude_invalid_twins and s == "train",
                               exclude_twin_negatives=cfg.exclude_twin_negatives and s == "train",
                               text_vecs=text_vecs,
                               drop_lineages=drop if s == "train" else None)
            for s in ("train", "dev", "test")}
    decision = BudgetLedger.load(ledger_path).check(owner, planned_hours)
    plan = {"job": "train-pair", "owner": owner, "dataset": dataset_rel, "dataset_hash": ds.dataset_hash,
            "index": index_rel, "encoder": index.manifest["model_id"], "revision": index.manifest["revision"],
            "config": to_dict(cfg), "examples": {s: d.counts for s, d in data.items()},
            "budget": {"allowed": decision.allowed, "warnings": decision.warnings}}
    print(json.dumps(plan, indent=2, default=str))
    if dry_run:
        return 0
    if not decision.allowed:
        print(f"refusing: {decision.reason}", file=sys.stderr)
        return 1
    run_dir = data_root.path(run_rel)
    if (run_dir / "run.json").exists():
        if read_json(run_dir / "run.json")["status"] == "completed":
            print(f"{run_rel} already complete")
            return 0
    else:
        create_run(data_root, run_rel, owner, {k: plan[k] for k in ("dataset", "index", "encoder",
                                                                     "revision", "config")},
                   ds.dataset_hash, planned_hours=planned_hours)
    dev_ = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    sampler = ResourceSampler(data_root, run_rel)
    log_path = run_dir / "logs" / "train.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(msg: str) -> None:
        print(msg, flush=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    t0 = time.perf_counter()
    model, state, status = train_pair_model(data["train"], data["dev"], cfg, run_dir / "checkpoint.pt",
                                            dev_, log=log, max_steps=max_steps)
    train_s = time.perf_counter() - t0
    sampler.sample(event="train_end", status=status, step=state["step"], seconds=round(train_s, 2))
    if status != "completed":
        finalize_run(data_root, run_rel, "interrupted")
        write_handoff(data_root, run_rel, owner, [f"{run_rel}/checkpoint.pt"],
                      last_completed=f"step {state['step']} (epoch {state['epoch']}, batch {state['batch']})",
                      resume_command=_resume_command(), remaining_budget_h=None,
                      pending=["finish training", "calibration", "metrics"])
        return 3

    logits = {s: predict_logits(model, d, dev_) for s, d in data.items()}
    temperature = fit_temperature(logits["dev"], data["dev"].y)
    threshold = best_threshold(data["dev"].y, sigmoid(logits["dev"] / temperature))
    metrics = {"temperature": temperature, "threshold": threshold, "best_epoch": state["best_epoch"],
               "steps": state["step"], "train_seconds": round(train_s, 2),
               "peak_gpu_mem_mb": _peak_gpu_mb(), "device": dev_, "history": state["history"]}
    for s, d in data.items():
        p = sigmoid(logits[s] / temperature)
        metrics[s] = {"overall": pair_metrics(d.y, p, threshold),
                      "uncalibrated_overall": pair_metrics(d.y, sigmoid(logits[s]), 0.5),
                      "by_operation": grouped(d, p, threshold, "operation"),
                      "by_pair_kind": grouped(d, p, threshold, "pair_kind"),
                      "by_mutation": grouped(d, p, threshold, "mutation", min_n=5)}
        write_jsonl(run_dir / f"predictions_{s}.jsonl",
                    [{**m, "label": int(y), "p_valid": float(pv)} for m, y, pv in zip(d.meta, d.y, p)])
    buf = io.BytesIO()
    torch.save({"model": model.state_dict(), "model_config": model.config, "train_config": to_dict(cfg),
                "temperature": temperature, "threshold": threshold, "index_rel": index_rel,
                "index_charts": index.manifest["charts"], "revision": index.manifest["revision"],
                "encoder": index.manifest["model_id"], "dataset_hash": ds.dataset_hash,
                "ocr_text": cfg.use_ocr_text,
                "ocr_text_manifest": read_json(data_root.path(index_rel) / "ocr_text_manifest.json")
                if cfg.use_ocr_text else None}, buf)
    atomic_write_bytes(run_dir / "model.pt", buf.getvalue())
    finalize_run(data_root, run_rel, "completed", metrics=metrics)
    write_handoff(data_root, run_rel, owner, [f"{run_rel}/model.pt", f"{run_rel}/metrics.json"],
                  last_completed=f"best epoch {state['best_epoch']}, {state['step']} steps",
                  resume_command=["python", "-m", "chord.cli", "evaluate", "--dataset", dataset_rel,
                                  "--retriever", "bm25", "--pair-model", run_rel,
                                  "--data-root", str(data_root.root)],
                  remaining_budget_h=None, pending=["end-to-end selection evaluation"])
    summary = {s: {k: metrics[s]["overall"][k] for k in ("auroc", "auprc", "macro_f1", "ece", "n", "positives")}
               for s in ("train", "dev", "test")}
    print(json.dumps({"temperature": temperature, "threshold": threshold,
                      "best_epoch": state["best_epoch"], "train_seconds": metrics["train_seconds"],
                      **summary}, indent=2))
    return 0


def run_ocr(data_root: DataRoot, dataset_rel: str, run_rel: str, owner: str, *, model_id: str,
            batch_size: int = 8, shard_size: int = 32, max_shards: int | None = None,
            offline: bool = False, kind: str = "vlm", prompt_variant: str = "base",
            image_scale: float = 1.0, max_new_tokens: int | None = None) -> int:
    """``kind="vlm"``: visible-text transcription; ``kind="deplot"`` / ``"vlm_table"``: chart-to-table
    derendering with DePlot or a VLM."""
    from chord.retrieval.ocr_optional import VLMTranscriber, transcribe_corpus

    if kind == "deplot":
        from chord.retrieval.derender import DeplotTranscriber as VLMTranscriber  # noqa: N814
    elif kind == "vlm_table":
        from chord.retrieval.derender import VLMTableTranscriber as VLMTranscriber  # noqa: N814
    elif kind == "vlm_schema":
        from chord.retrieval.derender import VLMSchemaTranscriber as VLMTranscriber  # noqa: N814

    ds = load_dataset(data_root, dataset_rel)
    corpus = ds.store.public_corpus()
    run_json = data_root.path(run_rel) / "run.json"
    if run_json.exists() and read_json(run_json)["status"] == "completed":
        print(f"{run_rel} already complete")
        return 0
    if not run_json.exists():
        create_run(data_root, run_rel, owner, {"dataset": dataset_rel, "model_id": model_id,
                                               "batch_size": batch_size, "shard_size": shard_size,
                                               **({"prompt_variant": prompt_variant, "image_scale": image_scale}
                                                  if kind == "vlm_table" else {})},
                   ds.dataset_hash)
    sampler = ResourceSampler(data_root, run_rel)
    t0 = time.perf_counter()
    tr = (VLMTranscriber(model_id, offline=offline, prompt_variant=prompt_variant, image_scale=image_scale)
          if kind == "vlm_table" else VLMTranscriber(model_id, offline=offline))
    if max_new_tokens:  # larger charts need a larger table budget (recorded in the transcriber info and cache key)
        tr.max_new_tokens = max_new_tokens
    sampler.sample(event="model_loaded", seconds=round(time.perf_counter() - t0, 2), **tr.info())
    t1 = time.perf_counter()
    status = transcribe_corpus(data_root, corpus, run_rel, tr, shard_size=shard_size,
                               batch_size=batch_size, sampler=sampler, max_shards=max_shards)
    seconds = time.perf_counter() - t1
    if not status["complete"]:
        finalize_run(data_root, run_rel, "interrupted", extra={"transcriber": tr.info()})
        print(f"{status['pending']} shards pending; re-run to resume")
        return 3
    metrics = {"n_images": len(corpus), "seconds_this_session": round(seconds, 2),
               "shards_this_session": len(status["ran"]), "peak_gpu_mem_mb": _peak_gpu_mb()}
    finalize_run(data_root, run_rel, "completed", metrics=metrics, extra={"transcriber": tr.info()})
    write_handoff(data_root, run_rel, owner, [f"{run_rel}/ocr.json", f"{run_rel}/ocr_manifest.json"],
                  last_completed="all shards", resume_command=_resume_command(),
                  remaining_budget_h=None, pending=["evaluate --retriever bm25_ocr"])
    print(json.dumps(metrics, indent=2))
    return 0


def run_merge_derender(data_root: DataRoot, dataset_rel: str, primary_rel: str, secondary_rel: str,
                       run_rel: str, owner: str) -> int:
    """Reader ensemble: cell-wise mean of two derender runs (``derender.merge_tables``), written as
    an ordinary transcript run so ``table-qa --derender`` reads it unchanged."""
    from chord.hashing import sha256_file, stable_hash
    from chord.retrieval.derender import merge_tables
    from chord.retrieval.ocr_optional import load_ocr

    ds = load_dataset(data_root, dataset_rel)
    corpus = ds.store.public_corpus()
    run_dir = data_root.path(run_rel)
    if (run_dir / "ocr_manifest.json").exists():
        raise RunExistsError(f"{run_rel} exists")
    create_run(data_root, run_rel, owner, {"dataset": dataset_rel, "primary": primary_rel,
                                           "secondary": secondary_rel}, ds.dataset_hash)
    a, b = load_ocr(data_root, primary_rel, corpus), load_ocr(data_root, secondary_rel, corpus)
    info = {"transcriber": "merge_tables", "model_id": f"merge({primary_rel},{secondary_rel})",
            "primary": primary_rel, "secondary": secondary_rel}
    key = stable_hash(info, 16)
    texts = {c.chart_id: {"chart_id": c.chart_id, "image_sha256": c.image_sha256,
                          "text": merge_tables(a[c.chart_id], b[c.chart_id])} for c in corpus}
    write_json(run_dir / "ocr.json", {"info": info, "key": key, "texts": texts})
    write_json(run_dir / "ocr_manifest.json", {
        **info, "key": key, "n": len(texts), "ocr_sha256": sha256_file(run_dir / "ocr.json"),
        "charts": stable_hash([(c.chart_id, c.image_sha256) for c in corpus])})
    finalize_run(data_root, run_rel, "completed", metrics={"n_charts": len(texts)})
    print(f"{run_rel}: merged {len(texts)} charts")
    return 0


def run_finetune_pair(data_root: DataRoot, dataset_rel: str, index_rel: str, run_rel: str, owner: str,
                      cfg) -> int:
    from chord.compatibility.finetune import run_finetune

    ds = load_dataset(data_root, dataset_rel)
    run_dir = data_root.path(run_rel)
    if (run_dir / "run.json").exists() and read_json(run_dir / "run.json")["status"] == "completed":
        print(f"{run_rel} already complete")
        return 0
    if not (run_dir / "run.json").exists():
        create_run(data_root, run_rel, owner, {"dataset": dataset_rel, "base_index": index_rel,
                                               "config": to_dict(cfg)}, ds.dataset_hash)
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)

    def log(msg):
        print(msg, flush=True)
        with open(run_dir / "logs" / "finetune.log", "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    res = run_finetune(data_root, ds, index_rel, run_rel, cfg, log=log)
    finalize_run(data_root, run_rel, "completed", metrics=res)
    write_handoff(data_root, run_rel, owner, [f"{run_rel}/{n}" for n in
                                              ("model.pt", "embeddings.npy", "index_manifest.json")],
                  last_completed=f"best step {res['best_step']}", resume_command=_resume_command(),
                  remaining_budget_h=None, pending=["evaluate --pair-model " + run_rel])
    print(json.dumps({s: {k: res["metrics"][s][k] for k in ("auroc", "auprc")} for s in res["metrics"]}
                     | {"seconds": res["seconds"], "peak_gpu_mem_mb": round(res["peak_gpu_mem_mb"])}, indent=2))
    return 0


def run_train_retriever(data_root: DataRoot, dataset_rel: str, index_rel: str, run_rel: str, owner: str,
                        cfg) -> int:
    from chord.retrieval.train_dense import run_dense_training

    ds = load_dataset(data_root, dataset_rel)
    run_dir = data_root.path(run_rel)
    if (run_dir / "run.json").exists() and read_json(run_dir / "run.json")["status"] == "completed":
        print(f"{run_rel} already complete")
        return 0
    if not (run_dir / "run.json").exists():
        create_run(data_root, run_rel, owner, {"dataset": dataset_rel, "base_index": index_rel,
                                               "config": to_dict(cfg)}, ds.dataset_hash)
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)

    def log(msg):
        print(msg, flush=True)
        with open(run_dir / "logs" / "train_retriever.log", "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    res = run_dense_training(data_root, ds, index_rel, run_rel, cfg, log=log)
    finalize_run(data_root, run_rel, "completed", metrics=res)
    print(json.dumps(res["metrics"], indent=2))
    return 0


def _set_training_inputs(data_root: DataRoot, dataset_rel: str, index_rel: str, cfg,
                         coverage_ocr_rel: str | None):
    """Dataset, embedding index, OCR-text vectors, coverage, featurizer, labelled candidate sets per split
    (with the pool / top-k sets and the lineage drop that ``cfg`` asks for) and question texts."""
    from chord.compatibility.labels import load_index
    from chord.compatibility.set_model import EntityCoverage, SetFeaturizer, cached_labels
    from chord.retrieval.embed import load_chart_texts

    ds = load_dataset(data_root, dataset_rel)
    index = load_index(data_root, ds, index_rel)
    text_vecs = load_chart_texts(data_root, index_rel, index.ids) if cfg.use_ocr_text else None
    if cfg.coverage != (coverage_ocr_rel is not None):
        raise ValueError("SetTrainConfig.coverage requires coverage_ocr_rel (and vice versa)")
    coverage = None
    if coverage_ocr_rel:
        from chord.retrieval.ocr_optional import load_ocr

        coverage = EntityCoverage(load_ocr(data_root, coverage_ocr_rel, ds.store.public_corpus()))
    feat = SetFeaturizer(index, text_vecs, coverage)
    rows = {s: cached_labels(data_root, ds, s, 42, cfg.extra_negatives) for s in ("train", "dev", "test")}
    qtext = {q.question_id: q.question for q in ds.questions}
    if cfg.pool_sets or cfg.topk_sets:
        if coverage_ocr_rel is None:
            raise ValueError("pool_sets / topk_sets need --coverage-ocr (its OCR run drives the BM25+OCR pools)")
        from chord.compatibility.set_model import label_pool_sets, label_topk_sets
        from chord.io import read_jsonl, write_jsonl
        from chord.retrieval.bm25 import OCRBM25Retriever

        bm = OCRBM25Retriever(load_ocr(data_root, coverage_ocr_rel, ds.store.public_corpus())).fit_or_load(
            ds.store.public_corpus())

        def split_pools(s: str) -> dict[str, list[str]]:
            # "insplit": pools are the top pool_k charts *of this split* in the full-corpus BM25+OCR
            # ranking (earlier caches without the suffix mixed in other splits' charts as negatives).
            in_split = {c for c, ch in ds.store.charts.items() if ch.split == s}
            n_all = len(ds.store.public_corpus().ids())
            return {q.question_id: [c for c, _ in bm.retrieve(q.question, n_all) if c in in_split][:cfg.pool_k]
                    for q in ds.questions if q.split == s}

        for s in ("train", "dev"):  # test rows stay as-is (reported metrics comparable to v3)
            pools = None
            if cfg.pool_sets:
                path = data_root.path(f"runs/setlabels/{ds.dataset_hash[:16]}_{s}_pool{cfg.pool_k}x{cfg.pool_sets}"
                                      "_insplit.jsonl")
                if path.exists():
                    extra = read_jsonl(path)
                else:
                    pools = split_pools(s)
                    extra = label_pool_sets(ds, s, pools, cfg.pool_sets, 42)
                    write_jsonl(path, extra)
                print(f"{s}: +{len(extra)} pool sets ({sum(r['label'] for r in extra)} positive)")
                rows[s] = rows[s] + extra
            if cfg.topk_sets:
                path = data_root.path(f"runs/setlabels/{ds.dataset_hash[:16]}_{s}_pool{cfg.pool_k}_top23_insplit.jsonl")
                if path.exists():
                    extra = read_jsonl(path)
                else:
                    extra = label_topk_sets(ds, s, pools if pools is not None else split_pools(s))
                    write_jsonl(path, extra)
                print(f"{s}: +{len(extra)} relevance top-2/3 sets ({sum(r['label'] for r in extra)} positive)")
                rows[s] = rows[s] + extra
    if cfg.exclude_lineage_prefix:  # zero-shot / few-shot runs: drop (all but keep_lineages of) these lineages
        from chord.compatibility.labels import dropped_train_lineages

        drop = dropped_train_lineages(ds, cfg.exclude_lineage_prefix, cfg.keep_lineages)
        lineage = {q.question_id: q.lineage_group for q in ds.questions}
        before = len(rows["train"])
        rows["train"] = [r for r in rows["train"] if lineage[r["question_id"]] not in drop]
        print(f"train: dropped {before - len(rows['train'])} sets from {len(drop)} lineages "
              f"{cfg.exclude_lineage_prefix}* (kept {cfg.keep_lineages})")
    return ds, index, text_vecs, coverage, feat, rows, qtext


def run_train_set(data_root: DataRoot, dataset_rel: str, index_rel: str, run_rel: str, owner: str,
                  cfg, *, device: str = "auto", coverage_ocr_rel: str | None = None) -> int:
    import torch

    from chord.compatibility.set_model import LearnedSetScorer, _logits, _tensors, train_set_model
    from chord.compatibility.train import pair_metrics, sigmoid

    ds, index, text_vecs, coverage, feat, rows, qtext = _set_training_inputs(
        data_root, dataset_rel, index_rel, cfg, coverage_ocr_rel)
    run_dir = data_root.path(run_rel)
    if (run_dir / "run.json").exists() and read_json(run_dir / "run.json")["status"] == "completed":
        print(f"{run_rel} already complete")
        return 0
    if not (run_dir / "run.json").exists():
        create_run(data_root, run_rel, owner, {"dataset": dataset_rel, "index": index_rel,
                                               "config": to_dict(cfg), "coverage_ocr": coverage_ocr_rel,
                                               "n_sets": {s: len(r) for s, r in rows.items()}},
                   ds.dataset_hash)
    dev_ = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    t0 = time.perf_counter()
    model, state, temperature, threshold = train_set_model(feat, rows, qtext, cfg, run_dir / "checkpoint.pt", dev_)
    metrics = {"temperature": temperature, "threshold": threshold, "best_epoch": state["best_epoch"],
               "train_seconds": round(time.perf_counter() - t0, 1), "peak_gpu_mem_mb": _peak_gpu_mb(),
               "history": state["history"]}
    for s, r in rows.items():
        p = sigmoid(_logits(model, _tensors(feat, r, qtext, dev_)) / temperature)
        y = np.array([x["label"] for x in r], dtype=float)
        metrics[s] = {"overall": pair_metrics(y, p, threshold)}
        for size in (2, 3):
            idx = [i for i, x in enumerate(r) if x["size"] == size]
            if idx:
                metrics[s][f"size{size}"] = pair_metrics(y[idx], p[idx], threshold)
    buf = io.BytesIO()
    torch.save({"model": model.state_dict(), "model_config": model.config, "train_config": to_dict(cfg),
                "temperature": temperature, "threshold": threshold, "index_rel": index_rel,
                "index_charts": index.manifest["charts"], "revision": index.manifest["revision"],
                "dataset_hash": ds.dataset_hash, "coverage_ocr_rel": coverage_ocr_rel}, buf)
    atomic_write_bytes(run_dir / "set_model.pt", buf.getvalue())
    LearnedSetScorer(data_root, run_rel, index, text_vecs, device=dev_, coverage=coverage)  # load check
    finalize_run(data_root, run_rel, "completed", metrics=metrics)
    print(json.dumps({s: {k: metrics[s]["overall"][k] for k in ("auroc", "auprc", "n", "positives")}
                      for s in rows}, indent=2))
    return 0


def run_train_set_rl(data_root: DataRoot, dataset_rel: str, init_rel: str, run_rel: str, owner: str, cfg, *,
                     derender_rel: str, answer_ocr_rel: str | None = None, device: str = "auto") -> int:
    """Stage C: GRPO from a Stage B set model (``init_rel``) with a frozen-reader answer reward
    (``set_rl``). The candidate rows, lineage drop and features are the initial model's own."""
    import copy
    import dataclasses

    import torch

    from chord.compatibility.set_model import (LearnedSetScorer, SetTrainConfig, SetTransformer, _logits,
                                               _tensors)
    from chord.compatibility.set_rl import set_rewards, train_set_rl
    from chord.compatibility.train import best_threshold, fit_temperature, pair_metrics, sigmoid
    from chord.retrieval.ocr_optional import load_ocr

    run_dir = data_root.path(run_rel)
    if (run_dir / "run.json").exists() and read_json(run_dir / "run.json")["status"] == "completed":
        print(f"{run_rel} already complete")
        return 0
    dev_ = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    ck = torch.load(data_root.path(f"{init_rel}/set_model.pt"), map_location=dev_, weights_only=False)
    names = {f.name for f in dataclasses.fields(SetTrainConfig)}
    scfg = SetTrainConfig(**{k: v for k, v in ck["train_config"].items() if k in names})
    index_rel, coverage_ocr_rel = ck["index_rel"], ck["coverage_ocr_rel"]
    ds, index, text_vecs, coverage, feat, rows, qtext = _set_training_inputs(
        data_root, dataset_rel, index_rel, scfg, coverage_ocr_rel)
    if ck["dataset_hash"] != ds.dataset_hash:
        raise ValueError(f"{init_rel} was trained on another dataset")
    corpus = ds.store.public_corpus()
    tables = load_ocr(data_root, derender_rel, corpus)
    texts = load_ocr(data_root, answer_ocr_rel or coverage_ocr_rel, corpus)
    labels = {}  # entity id -> label, for grading answers against the reference (as table-qa does)
    for cid in ds.store.charts:
        t = ds.store.table(cid)
        labels.update(dict(zip(t["entity_id"], t["entity_label"])))
    questions = {q.question_id: q for q in ds.questions}
    t0 = time.perf_counter()
    reward = {s: set_rewards(rows[s], questions, tables, texts, labels, cfg.size_penalty, cfg.change_charts)
              for s in ("train", "dev")}
    diag = {}
    for s in ("train", "dev"):
        y = np.array([r["label"] for r in rows[s]])
        size = np.array([r["size"] for r in rows[s]])
        correct = reward[s] + cfg.size_penalty * (size - 2)
        diag[s] = {"reward_seconds": round(time.perf_counter() - t0, 1),
                   "answer_correct_valid_sets": float(correct[y == 1].mean()),
                   "answer_correct_invalid_sets": float(correct[y == 0].mean())}
    print(json.dumps(diag, indent=2))
    if not (run_dir / "run.json").exists():
        create_run(data_root, run_rel, owner, {"dataset": dataset_rel, "init_model": init_rel, "index": index_rel,
                                               "config": to_dict(cfg), "derender": derender_rel,
                                               "answer_ocr": answer_ocr_rel or coverage_ocr_rel,
                                               "n_sets": {s: len(r) for s, r in rows.items()}}, ds.dataset_hash)
    model = SetTransformer(**ck["model_config"]).to(dev_)
    model.load_state_dict(ck["model"])
    ref = copy.deepcopy(model)
    tens = {s: _tensors(feat, rows[s], qtext, dev_) for s in ("train", "dev")}
    best_state, history = train_set_rl(model, ref, tens, rows, reward, cfg, dev_)
    model.load_state_dict(best_state)
    y_dev = tens["dev"][5].cpu().numpy()
    dev_logits = _logits(model, tens["dev"])
    temperature = fit_temperature(dev_logits, y_dev)
    threshold = best_threshold(y_dev, sigmoid(dev_logits / temperature))
    metrics = {"temperature": temperature, "threshold": threshold, "history": history, "reward_diagnostics": diag,
               "train_seconds": round(time.perf_counter() - t0, 1), "peak_gpu_mem_mb": _peak_gpu_mb()}
    for s, r in rows.items():
        p = sigmoid(_logits(model, _tensors(feat, r, qtext, dev_)) / temperature)
        metrics[s] = {"overall": pair_metrics(np.array([x["label"] for x in r], dtype=float), p, threshold)}
    buf = io.BytesIO()
    torch.save({"model": model.state_dict(), "model_config": model.config, "train_config": ck["train_config"],
                "rl_config": to_dict(cfg), "init_model": init_rel, "temperature": temperature,
                "threshold": threshold, "index_rel": index_rel, "index_charts": index.manifest["charts"],
                "revision": index.manifest["revision"], "dataset_hash": ds.dataset_hash,
                "coverage_ocr_rel": coverage_ocr_rel}, buf)
    atomic_write_bytes(run_dir / "set_model.pt", buf.getvalue())
    LearnedSetScorer(data_root, run_rel, index, text_vecs, device=dev_, coverage=coverage)  # load check
    finalize_run(data_root, run_rel, "completed", metrics=metrics)
    print(json.dumps({s: {k: metrics[s]["overall"][k] for k in ("auroc", "auprc")} for s in rows}, indent=2))
    return 0


def run_evaluate_sets(data_root: DataRoot, dataset_rel: str, out_rel: str, *, ocr_rel: str,
                      set_models: list[str], pair_model: str | None, splits: list[str], k: int,
                      seed: int, owner: str, expand: tuple[int, int] | None = None,
                      expand_index_rel: str | None = None, retriever: str = "bm25_ocr",
                      dense_rel: str | None = None, dense_extra: int = 0, workers: int = 1,
                      derender_join: list[str] | None = None, query_runs: list[str] | None = None,
                      pool_dataset: str | None = None, join_parse: str | None = None,
                      join_posthoc_rel: bool = False, join_vlm: tuple[str, str] | None = None,
                      hybrid_fallback: bool = False, hybrid_cascade: bool = False, ranks_run: str | None = None) -> int:
    """Stage B evaluation on BM25+OCR pools: top-2, top-3, best learned pair, pairwise-mean set
    ablation, learned set model(s), the derender-then-join baseline(s) (one per ``derender_join``
    run) and the oracle set ceiling. Set-model and join beta are tuned on dev.
    ``workers`` > 1 forks the (CPU-only) oracle over questions before any model touches the GPU."""
    import torch

    from chord.compatibility.labels import load_index
    from chord.compatibility.predict import LearnedPairScorer
    from chord.compatibility.set_model import EntityCoverage, LearnedSetScorer
    from chord.evaluation.evaluate import compare_methods, evaluate_method, summarize
    from chord.evaluation.run import BETAS, KS, chain_selections, hybrid_methods, report_markdown
    from chord.retrieval.base import retrieve_all
    from chord.retrieval.bm25 import OCRBM25Retriever
    from chord.retrieval.embed import load_chart_texts
    from chord.retrieval.ocr_optional import load_ocr
    from chord.selection.pair_search import SelectionWeights, select_evidence
    from chord.selection.set_search import (HybridSetScorer, OracleSetScorer, PairAsSetScorer, select_set,
                                            select_sets_parallel)

    out = data_root.path(out_rel)
    if (out / "report.json").exists():
        raise RunExistsError(f"{out_rel}/report.json exists")
    ds = load_dataset(data_root, dataset_rel)
    corpus = ds.store.public_corpus()
    ocr_texts = load_ocr(data_root, ocr_rel, corpus)
    r = OCRBM25Retriever(ocr_texts).fit_or_load(corpus)
    coverage = EntityCoverage(ocr_texts)
    if retriever in ("bm25_decomp", "rrf_decomp"):
        from chord.retrieval.fusion import EntityDecomposedRetriever

        r = EntityDecomposedRetriever(r, coverage).fit_or_load(corpus)
    if retriever in ("dense", "rrf", "rrf_decomp"):
        from chord.retrieval.embed import CachedEmbeddingRetriever
        from chord.retrieval.fusion import RRFRetriever

        dense = CachedEmbeddingRetriever(data_root, dense_rel).fit_or_load(corpus)
        dense.name = f"dense_{Path(dense_rel).name}"
        r = dense if retriever == "dense" else RRFRetriever([r, dense]).fit_or_load(corpus)
    if retriever in ("ranks", "rrf_ranks"):  # precomputed visual rankings (colqwen-rank), alone or fused with BM25
        from chord.retrieval.colqwen import PrecomputedRetriever
        from chord.retrieval.fusion import RRFRetriever

        vis = PrecomputedRetriever(data_root.path(ranks_run) / "ranks.jsonl").fit_or_load(corpus)
        r = vis if retriever == "ranks" else RRFRetriever([r, vis]).fit_or_load(corpus)
    create_run(data_root, out_rel, owner, {"dataset": dataset_rel, "ocr": ocr_rel, "set_models": set_models,
                                           "pair_model": pair_model, "k": k, "retriever": retriever,
                                           "dense_index": dense_rel, "dense_extra": dense_extra, "ranks_run": ranks_run,
                                           "expand": expand, "derender_join": derender_join or [],
                                           "query_runs": query_runs or [], "pool_dataset": pool_dataset,
                                           "join_parse": join_parse, "join_posthoc_rel": join_posthoc_rel,
                                           "join_vlm": list(join_vlm) if join_vlm else None,
                                           "hybrid_fallback": hybrid_fallback, "hybrid_cascade": hybrid_cascade},
               ds.dataset_hash)
    qmap = ds.questions_by_id()
    pool_q = pool_texts(data_root, ds, pool_dataset)
    ranked = {s: retrieve_all(r, pool_q([q for q in ds.questions if q.split == s]), max(max(KS), k))
              for s in set(splits) | {"dev"}}
    # Explicit candidate expansion (restoration): top-k plus image-embedding neighbours of the top
    # `seeds` candidates, appended below them. Public inputs only; reported as a larger pool.
    pools, k_eff = ranked, k
    if expand:
        seeds_n, per_seed = expand
        nn_index = load_index(data_root, ds, expand_index_rel)
        pos = {c: i for i, c in enumerate(nn_index.ids)}
        emb = nn_index.emb
        pools = {}
        for s, per_q in ranked.items():
            pools[s] = {}
            for qid, hits in per_q.items():
                top = hits[:k]
                have = {c for c, _ in top}
                floor = min(sc for _, sc in top) if top else 0.0
                extra = []
                for c, _ in top[:seeds_n]:
                    order = np.argsort(-(emb @ emb[pos[c]]), kind="stable")
                    picked = 0
                    for j in order:
                        cid = nn_index.ids[j]
                        if cid not in have:
                            have.add(cid)
                            extra.append(cid)
                            picked += 1
                            if picked == per_seed:
                                break
                pools[s][qid] = top + [(cid, floor - 1e-6 * (n + 1)) for n, cid in enumerate(extra)]
        k_eff = k + seeds_n * per_seed
    if dense_extra:
        # Union pool: the first `dense_extra` trained-dense candidates not already in the pool are
        # appended below it (public question text only); reported as a larger pool, like expansion.
        from chord.retrieval.embed import CachedEmbeddingRetriever

        dense = CachedEmbeddingRetriever(data_root, dense_rel).fit_or_load(corpus)
        unioned = {}
        for s, per_q in pools.items():
            unioned[s] = {}
            for qid, hits in per_q.items():
                top = hits[:k_eff]
                have = {c for c, _ in top}
                floor = min(sc for _, sc in top) if top else 0.0
                extra = [c for c, _ in dense.retrieve(qmap[qid].question, k_eff + 4 * dense_extra)
                         if c not in have][:dense_extra]
                unioned[s][qid] = top + [(c, floor - 1e-6 * (n + 1)) for n, c in enumerate(extra)]
        pools, k_eff = unioned, k_eff + dense_extra

    oracle = OracleSetScorer(ds.store, qmap, i_understand_this_is_an_upper_bound=True)
    t_or = time.perf_counter()
    oracle_sels = {}
    for split in splits:
        oracle_sels.update(select_sets_parallel([q.to_public() for q in ds.questions if q.split == split],
                                                pools[split], oracle, k=k_eff, method="oracle_set",
                                                workers=workers))
    print(f"oracle selections: {len(oracle_sels)} questions in {time.perf_counter() - t_or:.0f}s "
          f"({workers} workers)", flush=True)
    scorers = {}
    for m in set_models:
        ck = torch.load(data_root.path(f"{m}/set_model.pt"), map_location="cpu", weights_only=False)
        index = load_index(data_root, ds, ck["index_rel"])
        for rel in query_runs or []:
            index.add_queries(data_root, rel)
        tv = load_chart_texts(data_root, ck["index_rel"], index.ids) if ck["model_config"]["text_dim"] else None
        if ck["model_config"].get("cov_dim") and ck.get("coverage_ocr_rel") != ocr_rel:
            raise RuntimeError(f"{m} coverage features came from {ck.get('coverage_ocr_rel')}, not {ocr_rel}")
        scorers[f"learned_{Path(m).name}"] = LearnedSetScorer(data_root, m, index, tv, coverage=coverage)
    pair = LearnedPairScorer.from_run(data_root, pair_model, corpus, query_runs=query_runs) if pair_model else None
    if pair is not None:  # hybrid: pair model for pairs, set model for triples (beta tuned on dev)
        for name, sc in list(scorers.items()):
            scorers[f"hybrid_{name}"] = HybridSetScorer(pair, sc)
    for rel in derender_join or []:  # public schema-matching baseline on pixel-derived tables
        from chord.selection.derender_join import DerenderJoinScorer

        for parse_rel in [None] + ([join_parse] if join_parse else []):
            for rel_markers in [False] + ([True] if join_posthoc_rel else []):
                dj = DerenderJoinScorer.from_runs(data_root, ocr_rel, rel, corpus, parse_rel=parse_rel,
                                                  relative_markers=rel_markers)
                scorers[dj.name] = dj
        if join_vlm:  # chart side read by a VLM, question side linked to the VLM's measure names
            dj = DerenderJoinScorer.from_runs(data_root, ocr_rel, rel, corpus, parse_rel=join_vlm[1],
                                              schema_rel=join_vlm[0])
            scorers[dj.name] = dj

    def run(split, name, fn):
        qs = [q for q in ds.questions if q.split == split]
        sels = {q.question_id: fn(q.to_public(), pools[split][q.question_id]) for q in qs}
        return sels, evaluate_method(qs, ranked[split], sels, ds.store, KS)

    tuning = {}
    for name, sc in scorers.items():
        table = {}
        for beta in BETAS:
            _, rows = run("dev", name, lambda pq, c, sc=sc, beta=beta: select_set(
                pq, c, sc, k=k_eff, weights=SelectionWeights(beta=beta), method=name))
            table[beta] = sum(x["strict_composable_success"] for x in rows) / max(1, len(rows))
        tuning[name] = {"beta_tuned_on_dev": max(BETAS, key=lambda b: (table[b], -b)), "dev_strict_by_beta": table}
        print(f"{name}: {tuning[name]}")
    report, by_split = {"tuning": tuning, "splits": {}}, {}
    for split in splits:
        methods = {
            "top2": lambda pq, c: select_evidence(pq, c[:k_eff], None, budget=2, method="top2"),
            "top3": lambda pq, c: select_evidence(pq, c[:k_eff], None, budget=3, method="top3"),
            "oracle_set_UPPER_BOUND": lambda pq, c: oracle_sels[pq.question_id],
        }
        if pair is not None:
            methods["learned_pair_best_pair"] = lambda pq, c: select_evidence(
                pq, c[:k_eff], pair, budget=2, weights=SelectionWeights(beta=2.0), method="learned_pair")
            pas = PairAsSetScorer(pair)
            methods["pairwise_mean_set"] = lambda pq, c: select_set(pq, c, pas, k=k_eff, method=pas.name)
        for name, sc in scorers.items():
            beta = tuning[name]["beta_tuned_on_dev"]
            methods[name] = lambda pq, c, sc=sc, beta=beta, name=name: select_set(
                pq, c, sc, k=k_eff, weights=SelectionWeights(beta=beta), method=name)
        res, all_sels = {}, {}
        for name, fn in methods.items():
            sels, rows = run(split, name, fn)
            all_sels[name] = sels
            write_jsonl(out / split / "eval" / f"{name}_rows.jsonl", rows)
            write_jsonl(out / split / "selections" / f"{name}.jsonl", [to_dict(s) for _, s in sorted(sels.items())])
            res[name] = {"rows": rows, "summary": summarize(rows, KS, seed=seed)}
        for name, stages in hybrid_methods(list(res), hybrid_fallback, hybrid_cascade):  # extraction, learned fallback
            qs = [q for q in ds.questions if q.split == split]
            sels = chain_selections([all_sels[n] for n in stages], name)
            rows = evaluate_method(qs, ranked[split], sels, ds.store, KS)
            write_jsonl(out / split / "eval" / f"{name}_rows.jsonl", rows)
            write_jsonl(out / split / "selections" / f"{name}.jsonl", [to_dict(s) for _, s in sorted(sels.items())])
            res[name] = {"rows": rows, "summary": summarize(rows, KS, seed=seed)}
        for name, v in res.items():
            if name != "top2":
                v["paired_vs_top2_strict_success"] = compare_methods(v["rows"], res["top2"]["rows"],
                                                                     "strict_composable_success", seed=seed)
        by_split[split] = res
        report["splits"][split] = {n: {"summary": v["summary"],
                                       "paired_vs_top2_strict_success": v.get("paired_vs_top2_strict_success")}
                                   for n, v in res.items()}
    write_json(out / "report.json", report)
    md = report_markdown(f"Stage B set selection: {dataset_rel}", {"candidate_k": k, "max_set": 3}, by_split)
    atomic_write_text(out / "report.md", md)
    finalize_run(data_root, out_rel, "completed")
    for split, res in by_split.items():
        print(f"== {split}")
        for name, v in res.items():
            s = v["summary"]
            g = s.get("by_gold_size", {})
            print(f"  {name:44s} strict {s['metrics']['strict_composable_success']['mean']:.3f} "
                  f"| gold2 {g.get('2', {}).get('strict_composable_success', {}).get('mean', float('nan')):.3f} "
                  f"gold3 {g.get('3', {}).get('strict_composable_success', {}).get('mean', float('nan')):.3f} "
                  f"size_acc {g.get('size_accuracy', float('nan')):.3f}")
    return 0


def run_llm_select(data_root: DataRoot, dataset_rel: str, ocr_rel: str, out_rel: str, owner: str, *,
                   k: int, max_size: int, model_id: str, splits: list[str], seed: int = 42,
                   batch_tokens: int = 32768, chunk: int = 64, offline: bool = False,
                   prompt_version: str = "v2", pool_dataset: str | None = None, ranks_run: str | None = None) -> int:
    """LLM listwise reranker baseline on the same BM25+OCR pools and evaluator as ``evaluate`` /
    ``evaluate-sets``: the model reads the question and each candidate's OCR transcript and names
    ``max_size`` == 2 (exactly 2) or 3 (2-3) charts. Replies are cached per question
    (``<split>/replies.jsonl``), so an interrupted run resumes; a finished run is never overwritten."""
    from chord.evaluation.evaluate import compare_methods, evaluate_method, summarize
    from chord.evaluation.run import KS, report_markdown
    from chord.io import read_jsonl
    from chord.retrieval.base import retrieve_all
    from chord.retrieval.bm25 import OCRBM25Retriever
    from chord.retrieval.ocr_optional import load_ocr
    from chord.selection.llm_rerank import (
        LLMListwiseSelector,
        build_prompt,
        now_ms,
        selection_record,
    )
    from chord.selection.pair_search import select_evidence

    out = data_root.path(out_rel)
    if (out / "report.json").exists():
        raise RunExistsError(f"{out_rel}/report.json exists")
    if max_size not in (2, 3):
        raise ValueError("--max-size must be 2 (exactly two charts) or 3 (two or three)")
    ds = load_dataset(data_root, dataset_rel)
    corpus = ds.store.public_corpus()
    ocr = load_ocr(data_root, ocr_rel, corpus)
    r = OCRBM25Retriever(ocr).fit_or_load(corpus)
    if ranks_run:  # the BM25 + ColQwen2 fused pools of evaluate / evaluate-sets --retriever rrf_ranks
        from chord.retrieval.colqwen import PrecomputedRetriever
        from chord.retrieval.fusion import RRFRetriever

        vis = PrecomputedRetriever(data_root.path(ranks_run) / "ranks.jsonl").fit_or_load(corpus)
        r = RRFRetriever([r, vis]).fit_or_load(corpus)
    sel = LLMListwiseSelector(model_id, offline=offline, version=prompt_version)
    pool_q = pool_texts(data_root, ds, pool_dataset)
    params = {"dataset": dataset_rel, "ocr": ocr_rel, "k": k, "max_size": max_size, "splits": splits,
              "retriever": r.name, "selector": sel.info(), "batch_tokens": batch_tokens,
              "pool_dataset": pool_dataset, "ranks_run": ranks_run}
    resume = (out / "run.json").exists()
    create_run(data_root, out_rel, owner, params, ds.dataset_hash, exist_ok=resume)
    report, by_split = {"params": params, "splits": {}}, {}
    for split in splits:
        qs = sorted((q for q in ds.questions if q.split == split), key=lambda q: q.question_id)
        ranked = retrieve_all(r, pool_q(qs), max(max(KS), k))
        cand = {q.question_id: [c for c, _ in ranked[q.question_id][:k]] for q in qs}
        prompts = {q.question_id: build_prompt(q.to_public(), cand[q.question_id], ocr, max_size,
                                               version=prompt_version) for q in qs}
        cache_path = out / split / "replies.jsonl"
        cached = {}
        if cache_path.exists():
            cached = {x["question_id"]: x for x in read_jsonl(cache_path)
                      if x["prompt_hash"] == stable_hash(prompts[x["question_id"]], 16)}
        todo = [q.question_id for q in qs if q.question_id not in cached]
        print(f"{split}: {len(qs)} questions, {len(cached)} cached, {len(todo)} to generate", flush=True)
        for i in range(0, len(todo), chunk):
            ids = todo[i:i + chunk]
            t0 = now_ms()
            replies = sel.generate([prompts[qid] for qid in ids], batch_tokens=batch_tokens)
            ms = (now_ms() - t0) / max(1, len(ids))
            for qid, rep in zip(ids, replies):
                cached[qid] = {"question_id": qid, "prompt_hash": stable_hash(prompts[qid], 16),
                               "reply": rep, "latency_ms": ms}
            write_jsonl(cache_path, [cached[q.question_id] for q in qs if q.question_id in cached])
            print(f"  {min(i + chunk, len(todo))}/{len(todo)} ({ms:.0f} ms/question)", flush=True)
        name = sel.name
        sels = {q.question_id: selection_record(q.to_public(), name, cand[q.question_id],
                                                cached[q.question_id]["reply"], max_size,
                                                cached[q.question_id]["latency_ms"], version=prompt_version)
                for q in qs}
        top2 = {q.question_id: select_evidence(q.to_public(), ranked[q.question_id][:k], None, budget=2,
                                               method="top2") for q in qs}
        res = {}
        for mname, s_ in (("top2", top2), (name, sels)):
            rows = evaluate_method(qs, ranked, s_, ds.store, KS)
            write_jsonl(out / split / "eval" / f"{mname}_rows.jsonl", rows)
            write_jsonl(out / split / "selections" / f"{mname}.jsonl", [to_dict(x) for _, x in sorted(s_.items())])
            res[mname] = {"rows": rows, "summary": summarize(rows, KS, seed=seed)}
        res[name]["paired_vs_top2_strict_success"] = compare_methods(
            res[name]["rows"], res["top2"]["rows"], "strict_composable_success", seed=seed)
        n_fb = sum(x.score_components["fallback"] for x in sels.values())
        by_split[split] = res
        report["splits"][split] = {m: {"summary": v["summary"],
                                       "paired_vs_top2_strict_success": v.get("paired_vs_top2_strict_success")}
                                   for m, v in res.items()}
        report["splits"][split]["n_fallback_replies"] = n_fb
        g = res[name]["summary"].get("by_gold_size", {})
        print(f"== {split}: {name} strict {res[name]['summary']['metrics']['strict_composable_success']['mean']:.3f}"
              f" | gold2 {g.get('2', {}).get('strict_composable_success', {}).get('mean', float('nan')):.3f}"
              f" gold3 {g.get('3', {}).get('strict_composable_success', {}).get('mean', float('nan')):.3f}"
              f" | top2 {res['top2']['summary']['metrics']['strict_composable_success']['mean']:.3f}"
              f" | fallback replies {n_fb}/{len(qs)}", flush=True)
    write_json(out / "report.json", report)
    atomic_write_text(out / "report.md", report_markdown(f"LLM listwise selection: {dataset_rel}",
                                                         {"candidate_k": k, "max_set": max_size,
                                                          "model": model_id}, by_split))
    finalize_run(data_root, out_rel, "completed")
    return 0


def run_table_qa(data_root: DataRoot, dataset_rel: str, eval_rel: str, out_rel: str, owner: str, *,
                 methods: list[str], derender_rel: str, ocr_rel: str, split: str = "test",
                 seed: int = 42, change_charts: bool = False, answer_parse: str | None = None,
                 targeted: str | None = None) -> int:
    """Derender-then-execute reader over each method's selections (CPU; transcripts cached).
    ``targeted``: a ``targeted-read`` run; its per-(question, chart) transcripts replace the chart's full table.
    ``change_charts``: the post-hoc reading of OWID "Change in" charts (``table_reader.CHANGE_CHART``).
    ``answer_parse``: an ``answer-parse`` run, whose programs replace the reader's wording patterns."""
    from chord.evaluation.reader import grade
    from chord.evaluation.table_reader import answer
    from chord.evaluation.uncertainty import group_bootstrap, paired_group_bootstrap
    from chord.io import read_jsonl
    from chord.retrieval.ocr_optional import load_ocr

    out = data_root.path(out_rel)
    if (out / "report.json").exists():
        raise RunExistsError(f"{out_rel}/report.json exists")
    ds = load_dataset(data_root, dataset_rel)
    corpus = ds.store.public_corpus()
    tables, texts = load_ocr(data_root, derender_rel, corpus), load_ocr(data_root, ocr_rel, corpus)
    qs = sorted((q for q in ds.questions if q.split == split), key=lambda q: q.question_id)
    labels = {}
    for cid in ds.store.charts:
        t = ds.store.table(cid)
        labels.update(dict(zip(t["entity_id"], t["entity_label"])))
    sels = {m: {r["question_id"]: r["selected_chart_ids"]
                for r in read_jsonl(data_root.path(f"{eval_rel}/{split}/selections/{m}.jsonl"))}
            for m in methods}
    sels["gold_evidence"] = {q.question_id: q.gold_chart_ids for q in qs}
    create_run(data_root, out_rel, owner, {"dataset": dataset_rel, "eval": eval_rel, "split": split,
                                           "methods": list(sels), "derender": derender_rel,
                                           "ocr": ocr_rel, "change_charts": change_charts,
                                           "answer_parse": answer_parse, "targeted": targeted}, ds.dataset_hash)
    programs = ({r["question"]: r["program"] for r in read_jsonl(data_root.path(f"{answer_parse}/parses.jsonl"))}
                if answer_parse else {})
    per_q = ({(r["question_id"], r["chart_id"]): r["text"]
              for r in read_jsonl(data_root.path(f"{targeted}/replies.jsonl"))} if targeted else {})
    n_full: dict[str, int] = {}  # per method: selected charts read from the full table (no targeted reply)
    results = {}
    for method, sel in sels.items():
        rows = []
        for q in qs:
            ids = sel.get(q.question_id, [])
            if targeted:
                n_full[method] = n_full.get(method, 0) + sum((q.question_id, c) not in per_q for c in ids)
            res = answer(q.question, [per_q.get((q.question_id, c), tables[c]) for c in ids], [texts[c] for c in ids],
                         change_charts=change_charts, program=programs.get(q.question))
            g = grade(res["answer"], q, labels) if res["answer"] else {
                "raw": "", "parsed": None, "correct": False, "correct_lenient": False}
            rows.append({"question_id": q.question_id, "method": method, "answer_type": q.answer_type,
                         "gold_size": len(q.gold_chart_ids),
                         "lineage_group": q.lineage_group, "roles": res["roles"],
                         "parsed_program": res["program"], "gold": q.gold_answer, **g})
        write_jsonl(out / f"{method}_rows.jsonl", rows)
        results[method] = rows
    groups = [r["lineage_group"] for r in results["gold_evidence"]]
    base_name = next(m for m in methods if m == "top2" or m.endswith("_top2"))  # evaluate-sets: "top2"
    report = {"split": split, "n_questions": len(qs), "methods": {}, "targeted_fallback_charts": n_full}
    for method, rows in results.items():
        e = {k: group_bootstrap([float(r[k]) for r in rows], groups, seed=seed)
             for k in ("correct", "correct_lenient")}
        e["by_answer_type"] = {t: sum(r["correct"] for r in rows if r["answer_type"] == t) /
                               max(1, sum(1 for r in rows if r["answer_type"] == t))
                               for t in ("entity", "measure", "number")}
        sizes = sorted({r["gold_size"] for r in rows})
        if len(sizes) > 1:  # Stage B: 2- vs 3-chart questions
            e["by_gold_size"] = {str(n): sum(r["correct"] for r in rows if r["gold_size"] == n) /
                                 sum(1 for r in rows if r["gold_size"] == n) for n in sizes}
        if method != base_name:
            e["paired_vs_top2_correct"] = paired_group_bootstrap(
                {r["question_id"]: float(r["correct"]) for r in rows},
                {r["question_id"]: float(r["correct"]) for r in results[base_name]},
                {r["question_id"]: r["lineage_group"] for r in rows}, seed=seed)
        report["methods"][method] = e
    write_json(out / "report.json", report)
    finalize_run(data_root, out_rel, "completed", metrics=report)
    for m, e in report["methods"].items():
        d = e.get("paired_vs_top2_correct")
        dd = f" Δ vs top-2 {d['mean']:+.3f} [{d['lo']:+.3f},{d['hi']:+.3f}]" if d else ""
        print(f"{m:66s} acc {e['correct']['mean']:.3f} lenient {e['correct_lenient']['mean']:.3f} "
              f"{ {k: round(v, 2) for k, v in e['by_answer_type'].items()} }{dd}"
              + (f" by gold size { {k: round(v, 3) for k, v in e['by_gold_size'].items()} }" if "by_gold_size" in e else ""))
    return 0


def run_reader_qa(data_root: DataRoot, dataset_rel: str, eval_rel: str, out_rel: str, owner: str, *,
                  methods: list[str], split: str = "test", include_gold: bool = True,
                  batch_size: int = 8, model_id: str = "Qwen/Qwen2.5-VL-3B-Instruct",
                  max_questions: int | None = None, seed: int = 42) -> int:
    from PIL import Image

    from chord.evaluation.reader import VLMReader, build_prompt, grade
    from chord.evaluation.uncertainty import group_bootstrap, paired_group_bootstrap
    from chord.io import read_jsonl
    from chord.retrieval.ocr_optional import VLMTranscriber

    out = data_root.path(out_rel)
    if (out / "report.json").exists():
        raise RunExistsError(f"{out_rel}/report.json exists")
    ds = load_dataset(data_root, dataset_rel)
    qs = sorted((q for q in ds.questions if q.split == split), key=lambda q: q.question_id)
    qs = qs[:max_questions] if max_questions else qs
    labels = {}
    for cid in ds.store.charts:
        t = ds.store.table(cid)
        labels.update(dict(zip(t["entity_id"], t["entity_label"])))
    sels = {}
    for m in methods:
        rows = read_jsonl(data_root.path(f"{eval_rel}/{split}/selections/{m}.jsonl"))
        sels[m] = {r["question_id"]: r["selected_chart_ids"] for r in rows}
    if include_gold:
        sels["gold_evidence"] = {q.question_id: q.gold_chart_ids for q in qs}
    create_run(data_root, out_rel, owner, {"dataset": dataset_rel, "eval": eval_rel, "split": split,
                                           "methods": list(sels), "model_id": model_id}, ds.dataset_hash)
    sampler = ResourceSampler(data_root, out_rel)
    reader = VLMReader(VLMTranscriber(model_id))
    results, t0 = {}, time.perf_counter()
    for method, sel in sels.items():
        rows = []
        for b in range(0, len(qs), batch_size):
            batch = qs[b:b + batch_size]
            imgs = []
            for q in batch:
                ims = []
                for cid in sel.get(q.question_id, []):
                    with Image.open(data_root.path(ds.store.chart(cid).image_path)) as im:
                        ims.append(im.convert("RGB"))
                imgs.append(ims)
            answers = reader.answer([build_prompt(q.question) for q in batch], imgs)
            for q, ims, a in zip(batch, imgs, answers):
                g = grade(a, q, labels) if ims else {"raw": "", "parsed": None, "correct": False,
                                                     "correct_lenient": False}
                rows.append({"question_id": q.question_id, "method": method, "answer_type": q.answer_type,
                             "operation": q.operation, "lineage_group": q.lineage_group,
                             "n_images": len(ims), "gold": q.gold_answer, **g})
        write_jsonl(out / f"{method}_rows.jsonl", rows)
        results[method] = rows
        sampler.sample(event="reader_method_done", method=method, n=len(rows))
    report = {"split": split, "n_questions": len(qs), "methods": {}, "seconds": round(time.perf_counter() - t0, 1)}
    groups = [r["lineage_group"] for r in next(iter(results.values()))]
    base = results.get(next((m for m in sels if m.endswith("_top2")), ""), None)
    for method, rows in results.items():
        entry = {k: group_bootstrap([float(r[k]) for r in rows], groups, seed=seed)
                 for k in ("correct", "correct_lenient")}
        entry["by_answer_type"] = {
            t: sum(r["correct"] for r in rows if r["answer_type"] == t) /
               max(1, sum(1 for r in rows if r["answer_type"] == t))
            for t in ("entity", "measure", "number")}
        if base is not None and rows is not base:
            entry["paired_vs_top2_correct"] = paired_group_bootstrap(
                {r["question_id"]: float(r["correct"]) for r in rows},
                {r["question_id"]: float(r["correct"]) for r in base},
                {r["question_id"]: r["lineage_group"] for r in rows}, seed=seed)
        report["methods"][method] = entry
    write_json(out / "report.json", report)
    finalize_run(data_root, out_rel, "completed", metrics=report)
    for m, e in report["methods"].items():
        print(f"{m:70s} acc {e['correct']['mean']:.3f} [{e['correct']['lo']:.3f},{e['correct']['hi']:.3f}] "
              f"lenient {e['correct_lenient']['mean']:.3f} by_type {e['by_answer_type']}")
    return 0


def run_targeted_read(data_root: DataRoot, dataset_rel: str, eval_rel: str, out_rel: str, owner: str, *,
                      methods: list[str], model_id: str, names_derender: str, names_ocr: str,
                      answer_parse: str | None = None, split: str = "test", batch_size: int = 8,
                      max_new_tokens: int = 160, offline: bool = False, adapter: str | None = None) -> int:
    """Question-conditioned chart reading (``chord/evaluation/targeted_read.py``): one VLM reply per (question,
    selected chart) for the given methods' selections and the reference charts, cached in ``replies.jsonl`` so an
    interrupted run resumes. The countries to read are the chart's labels in ``names_derender`` (a full-table
    transcript) and ``names_ocr`` that the question mentions. ``adapter``: a LoRA run dir (``scripts/table_lora.py``)
    loaded on ``model_id`` and merged. ``table-qa --targeted`` reads it."""
    from PIL import Image

    from chord.evaluation.reader import VLMReader
    from chord.evaluation.targeted_read import PROMPT_HASH, build_prompt, named_series, needed_years, to_table
    from chord.io import read_jsonl
    from chord.retrieval.ocr_optional import VLMTranscriber, load_ocr

    out = data_root.path(out_rel)
    if (out / "run.json").exists() and read_json(out / "run.json")["status"] == "completed":
        print(f"{out_rel} already complete")
        return 0
    ds = load_dataset(data_root, dataset_rel)
    qs = {q.question_id: q for q in ds.questions if q.split == split}
    programs = ({r["question"]: r["program"] for r in read_jsonl(data_root.path(f"{answer_parse}/parses.jsonl"))}
                if answer_parse else {})
    pairs = {(qid, c) for qid, q in qs.items() for c in q.gold_chart_ids}
    for m in methods:
        for r in read_jsonl(data_root.path(f"{eval_rel}/{split}/selections/{m}.jsonl")):
            if r["question_id"] in qs:
                pairs |= {(r["question_id"], c) for c in r["selected_chart_ids"]}
    params = {"dataset": dataset_rel, "eval": eval_rel, "split": split, "methods": methods, "model_id": model_id,
              "names_derender": names_derender, "names_ocr": names_ocr, "answer_parse": answer_parse,
              "prompt_hash": PROMPT_HASH, "max_new_tokens": max_new_tokens, "n_pairs": len(pairs)}
    if adapter:  # only when set, so earlier runs resume with their params
        params["adapter"] = adapter
    corpus = ds.store.public_corpus()
    full, ocr = load_ocr(data_root, names_derender, corpus), load_ocr(data_root, names_ocr, corpus)
    if not (out / "run.json").exists():
        create_run(data_root, out_rel, owner, params, ds.dataset_hash)
    elif read_json(out / "run.json")["params"] != params:
        raise RunExistsError(f"{out_rel} was started with other parameters")
    cache = out / "replies.jsonl"
    done = {(r["question_id"], r["chart_id"]) for r in read_jsonl(cache)} if cache.exists() else set()
    todo = sorted(pairs - done)
    print(f"{len(pairs)} (question, chart) pairs, {len(done)} cached, {len(todo)} to read", flush=True)
    tr = VLMTranscriber(model_id, offline=offline)
    if adapter:
        from peft import PeftModel

        tr.model = PeftModel.from_pretrained(tr.model, data_root.path(adapter)).merge_and_unload().eval()
    reader = VLMReader(tr)
    t0 = time.perf_counter()
    for b in range(0, len(todo), batch_size):
        batch = todo[b:b + batch_size]
        prompts, imgs, names = [], [], []
        for qid, cid in batch:
            q = qs[qid]
            names.append(named_series(q.question, full[cid], ocr[cid]))
            prompts.append(build_prompt(q.to_public(), names[-1], needed_years(q.question, programs.get(q.question))))
            with Image.open(data_root.path(ds.store.chart(cid).image_path)) as im:
                imgs.append([im.convert("RGB")])
        replies = reader.answer(prompts, imgs, max_new_tokens=max_new_tokens)
        with open(cache, "a") as f:
            for (qid, cid), raw, nm in zip(batch, replies, names):
                f.write(json.dumps({"question_id": qid, "chart_id": cid, "names": nm, "raw": raw,
                                    "text": to_table(raw, nm)}) + "\n")
        if (b // batch_size) % 25 == 0:
            print(f"{b + len(batch)}/{len(todo)} read, {time.perf_counter() - t0:.0f}s", flush=True)
    finalize_run(data_root, out_rel, "completed", metrics={"n_pairs": len(pairs),
                                                           "seconds": round(time.perf_counter() - t0, 1)})
    return 0


def run_evaluate(data_root: DataRoot, dataset_rel: str, out_rel: str, retriever: str, *,
                 index_rel: str | None, splits: list[str], k: int, seed: int, owner: str,
                 overwrite: bool = False, pair_models: list[str] | None = None,
                 ocr_rel: str | None = None, twin_density: float = 1.0,
                 derender_join: list[str] | None = None, query_runs: list[str] | None = None,
                 pool_dataset: str | None = None, join_parse: str | None = None,
                 join_posthoc_rel: bool = False, join_vlm: tuple[str, str] | None = None,
                 hybrid_fallback: bool = False, hybrid_cascade: bool = False, ranks_run: str | None = None,
                 fixed_beta: float | None = None) -> int:
    """``fixed_beta`` (diagnostic, sg032): use this compatibility weight for every learned / join scorer instead of tuning
    it on dev (the dev strict-by-beta table is still recorded). Results with it are post hoc unless fixed beforehand."""
    from chord.evaluation.run import KS, report_markdown, run_methods
    from chord.retrieval.base import RandomRetriever, retrieve_all
    from chord.retrieval.bm25 import BM25Retriever

    out = data_root.path(out_rel)
    if (out / "report.json").exists() and not overwrite:
        raise RunExistsError(f"{out_rel}/report.json exists; choose a new --output-dir")
    ds = load_dataset(data_root, dataset_rel)
    full_corpus = ds.store.public_corpus()
    # Adversarial load: keep each counterfactual chart with probability `twin_density`
    # (deterministic by chart id). Originals, and hence every gold chart, are always kept.
    keep = [c for c in full_corpus.ids()
            if ds.store.chart(c).mutation is None
            or int(stable_hash([seed, "twin_density", c], 8), 16) / 16**8 < twin_density]
    corpus = full_corpus.subset(keep)
    if retriever == "bm25":
        r = BM25Retriever()
    elif retriever == "random":
        r = RandomRetriever(seed)
    elif retriever == "bm25_ocr":
        from chord.retrieval.bm25 import OCRBM25Retriever
        from chord.retrieval.ocr_optional import load_ocr
        if not ocr_rel:
            raise ValueError("--retriever bm25_ocr needs --ocr <ocr run dir>")
        r = OCRBM25Retriever(load_ocr(data_root, ocr_rel, full_corpus))  # verify vs full dataset
    elif retriever == "siglip2":
        from chord.retrieval.embed import CachedEmbeddingRetriever
        if not index_rel:
            raise ValueError("--retriever siglip2 needs --index <encode run dir>")
        r = CachedEmbeddingRetriever(data_root, index_rel)
    elif retriever in ("ranks", "rrf_ranks"):  # precomputed visual rankings (colqwen-rank), alone or fused with BM25
        from chord.retrieval.bm25 import OCRBM25Retriever
        from chord.retrieval.colqwen import PrecomputedRetriever
        from chord.retrieval.fusion import RRFRetriever
        from chord.retrieval.ocr_optional import load_ocr

        r = PrecomputedRetriever(data_root.path(ranks_run) / "ranks.jsonl")
        if retriever == "rrf_ranks":
            r = RRFRetriever([OCRBM25Retriever(load_ocr(data_root, ocr_rel, full_corpus)), r])
    else:
        raise ValueError(f"unknown retriever {retriever}")
    r.fit_or_load(corpus)
    params = {"dataset": dataset_rel, "retriever": r.name, "modality": r.modality, "index": index_rel,
              "splits": splits, "k": k, "budget": 2, "seed": seed, "pair_models": pair_models or [],
              "ocr": ocr_rel, "twin_density": twin_density, "corpus_size": len(corpus),
              "derender_join": derender_join or [], "query_runs": query_runs or [], "pool_dataset": pool_dataset,
              "join_parse": join_parse, "join_posthoc_rel": join_posthoc_rel,
              "join_vlm": list(join_vlm) if join_vlm else None, "hybrid_fallback": hybrid_fallback,
              "hybrid_cascade": hybrid_cascade, "ranks_run": ranks_run, "fixed_beta": fixed_beta}
    pool_q = pool_texts(data_root, ds, pool_dataset)
    create_run(data_root, out_rel, owner, params, ds.dataset_hash, exist_ok=overwrite)

    learned, tuning = {}, {}
    if derender_join and not ocr_rel:
        raise ValueError("--derender-join needs --ocr (chart roles and measure words come from OCR)")
    if pair_models or derender_join:
        from chord.compatibility.predict import LearnedPairScorer
        from chord.evaluation.run import tune_beta
        from chord.selection.derender_join import DerenderJoinScorer
        from chord.selection.pair_search import SelectionWeights

        dev_qs = [q for q in ds.questions if q.split == "dev"]
        dev_ranked = retrieve_all(r, pool_q(dev_qs), max(max(KS), k))
        scorers = [(m, LearnedPairScorer.from_run(data_root, m, full_corpus, query_runs=query_runs))
                   for m in pair_models or []]
        scorers += [(d, DerenderJoinScorer.from_runs(data_root, ocr_rel, d, full_corpus, parse_rel=pr,
                                                     relative_markers=rm))
                    for d in derender_join or [] for pr in [None] + ([join_parse] if join_parse else [])
                    for rm in [False] + ([True] if join_posthoc_rel else [])]
        scorers += [(d, DerenderJoinScorer.from_runs(data_root, ocr_rel, d, full_corpus, parse_rel=join_vlm[1],
                                                     schema_rel=join_vlm[0]))
                    for d in (derender_join or []) if join_vlm]
        for model_rel, scorer in scorers:
            beta, table = tune_beta(dev_qs, dev_ranked, corpus, ds.store, scorer, k)
            if fixed_beta is not None:
                beta = fixed_beta
            learned[scorer.name] = (scorer, SelectionWeights(beta=beta))
            tuning[scorer.name] = {"model": model_rel, "beta_tuned_on_dev": beta,
                                   "dev_strict_by_beta": table, "fixed_beta": fixed_beta}
            print(f"{scorer.name}: beta={beta} chosen on dev {table}")

    by_split, report = {}, {"params": params, "dataset_hash": ds.dataset_hash,
                            "index_hash": r.index_hash(), "tuning": tuning, "splits": {}}
    for split in splits:
        qs = [q for q in ds.questions if q.split == split]
        ranked = retrieve_all(r, pool_q(qs), max(max(KS), k))
        write_jsonl(out / split / "topk.jsonl",
                    [{"question_id": qid, "method": r.name, "topk": hits}
                     for qid, hits in sorted(ranked.items())])
        res = run_methods(qs, ranked, corpus, ds.store, r.name, k, seed, learned=learned,
                          hybrid_fallback=hybrid_fallback, hybrid_cascade=hybrid_cascade)
        for name, v in res.items():
            write_jsonl(out / split / "eval" / f"{name}_rows.jsonl", v["rows"])
            write_jsonl(out / split / "selections" / f"{name}.jsonl",
                        [to_dict(s) for _, s in sorted(v["selections"].items())])
        by_split[split] = res
        report["splits"][split] = {name: {"summary": v["summary"],
                                          "paired_vs_top2_strict_success": v.get("paired_vs_top2_strict_success")}
                                   for name, v in res.items()}
    write_json(out / "report.json", report)
    md = report_markdown(f"CHORD evaluation: {dataset_rel} / {r.name}",
                         {"dataset_hash": ds.dataset_hash[:16], "retriever": r.name,
                          "modality": r.modality, "candidate_k": k, "budget": 2,
                          **{f"beta[{n}] (dev-tuned; dev numbers optimistic)": t["beta_tuned_on_dev"]
                             for n, t in tuning.items()}}, by_split)
    atomic_write_text(out / "report.md", md)
    finalize_run(data_root, out_rel, "completed",
                 metrics={s: {n: v["summary"]["metrics"] for n, v in res.items()}
                          for s, res in by_split.items()})
    print(md)
    return 0


def run_paraphrase(data_root: DataRoot, datasets: list[str], suffix: str, out_rel: str, owner: str, *,
                   model_id: str, splits: list[str], max_attempts: int = 4, batch_size: int = 64,
                   offline: bool = False) -> int:
    """Track T1: rewrite the ``splits`` question text of each source dataset with an LLM and write
    ``<dataset><suffix>`` (charts, programs and gold sets unchanged; see ``chord/data/paraphrase.py``).
    Replies are cached in ``<out_rel>/replies.jsonl`` by (prompt, question text, attempt), shared across
    datasets, so a re-run resumes and identical questions are generated once."""
    from collections import Counter
    from dataclasses import replace

    from chord.data.paraphrase import PROMPT_HASH, Paraphraser, check, clean_reply, entity_labels, \
        write_derived_dataset
    from chord.io import read_jsonl

    out = data_root.path(out_rel)
    targets = [f"{d}{suffix}" for d in datasets]
    for t in targets:
        if data_root.path(t).exists():
            raise RunExistsError(f"{t} exists")
    loaded = {d: load_dataset(data_root, d) for d in datasets}
    need: dict[str, list[str]] = {}  # question text -> entity labels the paraphrase must keep
    for ds in loaded.values():
        for q in ds.questions:
            if q.split in splits:
                need.setdefault(q.question, entity_labels(ds.store, q))
    para = Paraphraser(model_id, offline=offline)
    params = {"datasets": datasets, "suffix": suffix, "splits": splits, "max_attempts": max_attempts,
              "paraphraser": para.info()}
    resume = (out / "run.json").exists()
    create_run(data_root, out_rel, owner, params, None, exist_ok=resume)
    cache_path = out / "replies.jsonl"
    key = lambda text, a: stable_hash([PROMPT_HASH, text, a], 16)  # noqa: E731
    cache = {r["key"]: r for r in read_jsonl(cache_path)} if cache_path.exists() else {}
    accepted: dict[str, tuple[str, int]] = {}
    for attempt in range(max_attempts):
        for text in need:
            r = cache.get(key(text, attempt))
            if text not in accepted and r is not None and not r["reasons"]:
                accepted[text] = (r["paraphrase"], attempt)
        todo = [t for t in sorted(need) if t not in accepted and key(t, attempt) not in cache]
        print(f"attempt {attempt}: {len(accepted)}/{len(need)} accepted, {len(todo)} to generate", flush=True)
        for b in range(0, len(todo), 8 * batch_size):
            texts = todo[b:b + 8 * batch_size]
            replies = para.generate(texts, attempt, batch_size)
            cand = {t: clean_reply(r) for t, r in zip(texts, replies)}
            reasons = {t: check(t, cand[t], need[t]) for t in texts}
            ok = [t for t in texts if not reasons[t]]
            for t, same in zip(ok, para.judge([(t, cand[t]) for t in ok], batch_size)):
                if not same:
                    reasons[t].append("judge_not_equivalent")
            for text, reply in zip(texts, replies):
                cache[key(text, attempt)] = {"key": key(text, attempt), "question": text, "attempt": attempt,
                                             "reply": reply, "paraphrase": cand[text], "reasons": reasons[text]}
                if not reasons[text]:
                    accepted[text] = (cand[text], attempt)
            write_jsonl(cache_path, sorted(cache.values(), key=lambda r: r["key"]))
            print(f"  {min(b + 8 * batch_size, len(todo))}/{len(todo)}", flush=True)
    last_reasons = Counter(x for t in need if t not in accepted
                           for x in cache[key(t, max_attempts - 1)]["reasons"])
    summary = {}
    for (src, ds), dst in zip(loaded.items(), targets):
        n = Counter()
        qs = []
        for q in ds.questions:
            if q.split in splits:
                n[f"{q.split}_total"] += 1
                if q.question in accepted:
                    n[f"{q.split}_paraphrased"] += 1
                    q = replace(q, question=accepted[q.question][0])
            qs.append(q)
        derivation = {"track": "T1_paraphrase", "source": src, "splits": splits, "paraphraser": para.info(),
                      "run": out_rel, "counts": dict(n),
                      "accepted_by_attempt": dict(Counter(accepted[t][1] for t in need if t in accepted))}
        m = write_derived_dataset(data_root, src, dst, qs, derivation)
        summary[dst] = {**dict(n), "dataset_hash": m["dataset_hash"]}
        print(f"wrote {dst}: {dict(n)}", flush=True)
    finalize_run(data_root, out_rel, "completed",
                 metrics={"n_questions": len(need), "n_accepted": len(accepted),
                          "unresolved_reasons": dict(last_reasons), "datasets": summary})
    return 0


def run_encode_queries(data_root: DataRoot, dataset_rel: str, index_rel: str, out_rel: str, owner: str, *,
                       offline: bool = False) -> int:
    """Question vectors for ``dataset_rel`` with the encoder of ``index_rel`` (no chart images). Models
    trained on that index score a derived dataset's new question text via ``--query-run``."""
    from chord.retrieval.embed import CachedEmbeddingRetriever, write_query_run
    from chord.retrieval.siglip2 import SigLIP2Encoder

    ds = load_dataset(data_root, dataset_rel)
    index = CachedEmbeddingRetriever(data_root, index_rel).fit_or_load(ds.store.public_corpus())
    enc_info = index.manifest["encoder_info"]
    create_run(data_root, out_rel, owner, {"dataset": dataset_rel, "index": index_rel, "encoder": enc_info},
               ds.dataset_hash)
    encoder = SigLIP2Encoder(enc_info["model_id"], enc_info["revision"], "auto", enc_info["dtype"], offline)
    record = write_query_run(data_root, ds.public_questions(), out_rel, encoder, index_rel)
    finalize_run(data_root, out_rel, "completed", metrics={"n_queries": record["n_queries"]})
    print(json.dumps(record, indent=2))
    return 0


def run_colqwen_rank(data_root: DataRoot, dataset_rel: str, out_rel: str, owner: str, *, model_id: str,
                     image_run: str | None = None, batch_size: int = 8, depth: int = 200, offline: bool = False) -> int:
    """Frozen ColQwen2 rankings for every question of a dataset (``chord/retrieval/colqwen.py``). Chart token vectors are
    stored in the run; ``image_run`` reuses another run's (the paraphrased datasets share their charts)."""
    import torch
    from PIL import Image

    from chord.retrieval.colqwen import ColQwenEncoder, load_tokens, maxsim, pad_tokens, save_tokens

    ds = load_dataset(data_root, dataset_rel)
    corpus = list(ds.store.public_corpus())
    enc = ColQwenEncoder(model_id, offline=offline)
    create_run(data_root, out_rel, owner, {"dataset": dataset_rel, "model_id": model_id, "revision": enc.revision,
                                           "image_run": image_run, "depth": depth}, ds.dataset_hash)
    t0 = time.perf_counter()
    if image_run:
        ids, vectors = load_tokens(data_root.path(image_run) / "image_tokens.npz")
        if set(ids) != {c.chart_id for c in corpus}:
            raise ValueError(f"{image_run} encoded a different corpus")
    else:
        ids, vectors = [], []
        for b in range(0, len(corpus), batch_size):
            part = corpus[b:b + batch_size]
            imgs = []
            for c in part:
                with Image.open(data_root.path(ds.store.chart(c.chart_id).image_path)) as im:
                    imgs.append(im.convert("RGB"))
            vectors += enc.images(imgs)
            ids += [c.chart_id for c in part]
            if b % (20 * batch_size) == 0:
                print(f"images {b + len(part)}/{len(corpus)} ({time.perf_counter() - t0:.0f}s)", flush=True)
        save_tokens(data_root.path(out_rel) / "image_tokens.npz", ids, vectors)
    images, mask = pad_tokens(vectors)
    images, mask = images.to("cuda"), mask.to("cuda")
    t1 = time.perf_counter()
    texts = sorted({q.question for q in ds.questions})
    rows = []
    for b in range(0, len(texts), 32):
        part = texts[b:b + 32]
        for text, qv in zip(part, enc.queries(part)):
            scores = maxsim(qv.to("cuda"), images, mask).float().cpu()
            top = torch.topk(scores, min(depth, len(ids)))
            rows.append({"question": text, "ranking": [[ids[i], round(float(s), 4)] for s, i in zip(top.values, top.indices)]})
    write_jsonl(data_root.path(out_rel) / "ranks.jsonl", rows)
    finalize_run(data_root, out_rel, "completed", metrics={"n_charts": len(ids), "n_questions": len(rows),
                                                           "image_seconds": round(t1 - t0, 1),
                                                           "query_seconds": round(time.perf_counter() - t1, 1)})
    print(f"{len(rows)} questions ranked over {len(ids)} charts", flush=True)
    return 0


def run_answer_parse(data_root: DataRoot, dataset_rel: str, out_rel: str, owner: str, *, model_id: str,
                     splits: list[str], batch_tokens: int = 32768, offline: bool = False) -> int:
    """LLM question parses for the answer reader (``chord/evaluation/answer_parse.py``), per question text."""
    from chord.evaluation.answer_parse import PROMPT_HASH, build_prompt, parse_reply
    from chord.selection.llm_rerank import LLMListwiseSelector

    ds = load_dataset(data_root, dataset_rel)
    qs = sorted({q.question: q for q in ds.questions if q.split in splits}.values(), key=lambda q: q.question_id)
    llm = LLMListwiseSelector(model_id, offline=offline, version="v1")
    llm.max_new_tokens = 48
    create_run(data_root, out_rel, owner, {"dataset": dataset_rel, "splits": splits, "model_id": model_id,
                                           "revision": llm.revision, "prompt_hash": PROMPT_HASH, "max_new_tokens": 48,
                                           "decoding": "greedy"}, ds.dataset_hash)
    replies = llm.generate([build_prompt(q.to_public()) for q in qs], batch_tokens=batch_tokens)
    rows = [{"question_id": q.question_id, "split": q.split, "question": q.question, "reply": r,
             "program": parse_reply(r, q.question)} for q, r in zip(qs, replies)]
    write_jsonl(data_root.path(f"{out_rel}/parses.jsonl"), rows)
    n_ok = sum(r["program"] is not None for r in rows)
    finalize_run(data_root, out_rel, "completed", metrics={"n_questions": len(rows), "n_parsed": n_ok})
    print(f"{n_ok}/{len(rows)} parsed", flush=True)
    return 0


def run_join_parse(data_root: DataRoot, dataset_rel: str, ocr_rel: str, out_rel: str, owner: str, *,
                   model_id: str, splits: list[str], batch_tokens: int = 32768, offline: bool = False,
                   measures_from: str | None = None) -> int:
    """LLM question parses for the derender-then-join baseline (``chord/selection/question_parse.py``):
    measure (from the corpus's OCR'd title names), years and change / no change, per question text.
    ``measures_from``: a ``derender --kind vlm_schema`` run; the measure names are then the VLM's per-chart
    measure names, so the parse links questions to the same vocabulary the VLM-schema join reads."""
    from chord.retrieval.ocr_optional import load_ocr
    from chord.selection.llm_rerank import LLMListwiseSelector
    from chord.selection.question_parse import PROMPT_HASH, build_prompt, measure_names, parse_reply

    ds = load_dataset(data_root, dataset_rel)
    if measures_from:
        from chord.retrieval.derender import parse_schema

        replies = load_ocr(data_root, measures_from, ds.store.public_corpus())
        measures = measure_names({c: parse_schema(t)["measure"] for c, t in replies.items()})
    else:
        measures = measure_names(load_ocr(data_root, ocr_rel, ds.store.public_corpus()))
    qs = sorted({q.question: q for q in ds.questions if q.split in splits}.values(), key=lambda q: q.question_id)
    llm = LLMListwiseSelector(model_id, offline=offline, version="v1")
    llm.max_new_tokens = 48
    params = {"dataset": dataset_rel, "ocr": ocr_rel, "splits": splits, "model_id": model_id,
              "revision": llm.revision, "prompt_hash": PROMPT_HASH, "max_new_tokens": 48, "decoding": "greedy",
              "measures_from": measures_from}
    create_run(data_root, out_rel, owner, params, ds.dataset_hash)
    write_json(data_root.path(f"{out_rel}/parse_manifest.json"),
               {**params, "measures": [(n, sorted(t)) for n, t in measures]})
    print(f"{len(measures)} measures: {[n for n, _ in measures]}; {len(qs)} questions", flush=True)
    replies = llm.generate([build_prompt(q.to_public(), measures) for q in qs], batch_tokens=batch_tokens)
    rows = [{"question_id": q.question_id, "question": q.question, "reply": r, "parsed": parse_reply(r, len(measures))}
            for q, r in zip(qs, replies)]
    write_jsonl(data_root.path(f"{out_rel}/parses.jsonl"), rows)
    n_ok = sum(r["parsed"]["measure"] is not None and bool(r["parsed"]["years"]) for r in rows)
    finalize_run(data_root, out_rel, "completed", metrics={"n_questions": len(rows), "n_complete_parses": n_ok,
                                                           "n_measures": len(measures)})
    print(f"{n_ok}/{len(rows)} complete parses", flush=True)
    return 0


def run_composable_metrics(data_root: DataRoot, eval_rel: str, out_rel: str, owner: str, *, ks: list[int],
                           split: str = "test", seed: int = 42) -> int:
    """Composable Recall@k and Alignment-F1 (``chord.evaluation.composable``) for every method of an ``evaluate`` /
    ``evaluate-sets`` run, post hoc: each method's scorer is rebuilt from the run's parameters (CPU)."""
    import re

    import torch

    from chord.compatibility.labels import load_index
    from chord.compatibility.predict import LearnedPairScorer
    from chord.compatibility.set_model import EntityCoverage, LearnedSetScorer
    from chord.evaluation.composable import RELEVANCE_ONLY, Acceptor, alignment_f1, composable_at_k
    from chord.evaluation.uncertainty import group_bootstrap
    from chord.io import read_jsonl
    from chord.retrieval.embed import load_chart_texts
    from chord.retrieval.ocr_optional import load_ocr
    from chord.selection.derender_join import DerenderJoinScorer

    out = data_root.path(out_rel)
    if (out / "report.json").exists():
        raise RunExistsError(f"{out_rel}/report.json exists")
    p = read_json(data_root.path(eval_rel) / "run.json")["params"]
    ds = load_dataset(data_root, p["dataset"])
    corpus, store, ocr_rel = ds.store.public_corpus(), ds.store, p["ocr"]
    query_runs = p.get("query_runs") or []
    prefix = f"{p['retriever']}_" if "pair_models" in p else ""  # Stage A method names carry the retriever
    acc: dict[str, Acceptor] = {n: Acceptor("all") for n in RELEVANCE_ONLY}
    for n in ("oracle_set_UPPER_BOUND", "oracle_compat_UPPER_BOUND"):
        acc[n] = Acceptor("oracle", store=store)
    for rel in p.get("derender_join") or []:
        for pr in [None] + ([p["join_parse"]] if p.get("join_parse") else []):
            for rm in [False] + ([True] if p.get("join_posthoc_rel") else []):
                dj = DerenderJoinScorer.from_runs(data_root, ocr_rel, rel, corpus, parse_rel=pr, relative_markers=rm)
                acc[dj.name] = Acceptor("join", dj)
        if p.get("join_vlm"):
            dj = DerenderJoinScorer.from_runs(data_root, ocr_rel, rel, corpus, parse_rel=p["join_vlm"][1],
                                              schema_rel=p["join_vlm"][0])
            acc[dj.name] = Acceptor("join", dj)
    coverage = EntityCoverage(load_ocr(data_root, ocr_rel, corpus)) if p.get("set_models") else None
    for m in p.get("set_models") or []:
        ck = torch.load(data_root.path(f"{m}/set_model.pt"), map_location="cpu", weights_only=False)
        index = load_index(data_root, ds, ck["index_rel"])
        for rel in query_runs:
            index.add_queries(data_root, rel)
        tv = load_chart_texts(data_root, ck["index_rel"], index.ids) if ck["model_config"]["text_dim"] else None
        acc[f"learned_{Path(m).name}"] = Acceptor("set", LearnedSetScorer(data_root, m, index, tv, device="cpu",
                                                                          coverage=coverage), float(ck["threshold"]))
    for m in p.get("pair_models") or []:
        sc = LearnedPairScorer.from_run(data_root, m, corpus, device="cpu", query_runs=query_runs)
        acc[f"learned_{Path(m).name}"] = Acceptor("pair", sc, sc.threshold)

    qs = {q.question_id: q for q in ds.questions if q.split == split}
    labels = {}
    for cid in store.charts:
        t = store.table(cid)
        labels.update(dict(zip(t["entity_id"], t["entity_label"])))
    create_run(data_root, out_rel, owner, {"eval": eval_rel, "dataset": p["dataset"], "split": split, "ks": ks},
               ds.dataset_hash, exist_ok=(out / "run.json").exists())
    report = {"eval": eval_rel, "split": split, "ks": ks, "methods": {}, "not_applicable": {}}
    for f in sorted(data_root.path(f"{eval_rel}/{split}/selections").glob("*.jsonl")):
        name = f.stem
        short = name[len(prefix):] if prefix and name.startswith(prefix) else name
        if short.startswith(("cascade__", "fallback__")):
            parts = short.split("__")[1:]
            stages = parts if short.startswith("fallback__") else \
                [parts[0].replace("_llmparse_vlmschema", ""), parts[0], parts[1]]
        else:
            stages = [short]
        missing = [s for s in stages if s not in acc]
        if missing:
            report["not_applicable"][name] = f"no scorer for {missing}"
            continue
        rows = []
        for sel in read_jsonl(f):
            q = qs.get(sel["question_id"])
            if q is None:
                continue
            a = acc[stages[int(sel.get("score_components", {}).get("stage", 0)) if len(stages) > 1 else 0]]
            pq, op, cands = q.to_public(), sel["operation_estimate"], sel["candidate_ids"]
            row = {"question_id": q.question_id, "lineage_group": q.lineage_group, "gold_size": len(q.gold_chart_ids)}
            for tag, k in [(str(k), k) for k in ks] + [("pool", len(cands))]:
                for key, v in composable_at_k(q, pq, op, cands, a, k, store).items():
                    row[f"{key}@{tag}"] = v
            plan = a.scorer.alignment_plan(pq, sel["selected_chart_ids"]) \
                if a.kind == "join" and sel["selected_chart_ids"] else None
            row.update({f"align_{k}": v for k, v in alignment_f1(q, plan, store, labels).items()})
            rows.append(row)
        write_jsonl(out / split / f"{name}_rows.jsonl", rows)
        groups = [r["lineage_group"] for r in rows]
        summ = {key: group_bootstrap([float(r[key]) for r in rows], groups, seed=seed)
                for key in rows[0] if re.match(r"(composable|accept_only|perfect_recall|recall)@", key)}
        planned = [r for r in rows if r["align_planned"]]
        has_plan = any(acc[s].kind == "join" for s in stages)
        summ["alignment_f1"] = group_bootstrap([r["align_f1"] for r in rows], groups, seed=seed) if has_plan else None
        summ["alignment_f1_planned"] = (sum(r["align_f1"] for r in planned) / len(planned)) if planned else None
        summ["n_planned"] = len(planned)
        report["methods"][name] = summ
        print(f"{name}: CR@pool {summ['composable@pool']['mean']:.3f}"
              + (f", Alignment-F1 {summ['alignment_f1']['mean']:.3f}" if has_plan else ""), flush=True)
    write_json(out / "report.json", report)
    atomic_write_text(out / "report.md", composable_markdown(report))
    finalize_run(data_root, out_rel, "completed", metrics={"n_methods": len(report["methods"])})
    return 0


def composable_markdown(report: dict) -> str:
    """Seed means (``_s42`` / ``_s43`` / ``_s44`` merged) of Composable Recall@k, its parts and Alignment-F1."""
    import re

    ks = [str(k) for k in report["ks"]]
    groups: dict[str, list[dict]] = {}
    for name, s in report["methods"].items():
        groups.setdefault(re.sub(r"_s4[234](?=$|__)", "", name), []).append(s)

    def mean(ss, key):
        vals = [s[key]["mean"] for s in ss if s.get(key) and s[key].get("mean") is not None]
        return f"{sum(vals) / len(vals):.3f}" if vals else "n/a"

    head = (["method", "seeds"] + [f"CR@{k}" for k in ks] + ["CR@pool", "accept-only@pool", "perfect recall@pool",
                                                            "Alignment-F1", "F1 (planned)"])
    lines = [f"# Composable Recall@k and Alignment-F1 ({report['eval']}, {report['split']})", "",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for g, ss in sorted(groups.items()):
        planned = [s["alignment_f1_planned"] for s in ss if s.get("alignment_f1_planned") is not None]
        lines.append("| " + " | ".join([g, str(len(ss))] + [mean(ss, f"composable@{k}") for k in ks]
                                       + [mean(ss, "composable@pool"), mean(ss, "accept_only@pool"),
                                          mean(ss, "perfect_recall@pool"), mean(ss, "alignment_f1"),
                                          f"{sum(planned) / len(planned):.3f}" if planned else "n/a"]) + " |")
    if report["not_applicable"]:
        lines += ["", "Not applicable: " + ", ".join(sorted(report["not_applicable"]))]
    return "\n".join(lines) + "\n"

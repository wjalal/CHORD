"""Command-line entry point: ``python -m chord.cli <command> --data-root /node/scratch/path ...``

Every command that touches bulk storage requires ``--data-root`` (or ``CHORD_DATA_ROOT``).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter

from chord.storage import ENV_VAR, REPO_ROOT, StorageError, open_data_root

# Small, shared, git-tracked: every member's jobs in one place.
DEFAULT_LEDGER = str(REPO_ROOT / "ledger" / "allocations.jsonl")


def _add_storage(p: argparse.ArgumentParser) -> None:
    p.add_argument("--data-root", default=None,
                   help=f"absolute bulk-storage root on this node (or set {ENV_VAR})")
    p.add_argument("--no-link", action="store_true",
                   help="do not create/refresh the repo symlinks data/, runs/, cache/")


def _open(args):
    return open_data_root(args.data_root, link=not args.no_link)


def cmd_storage(args) -> int:
    from chord.storage import DataRoot, link_repo, resolve_data_root

    dr = DataRoot(resolve_data_root(args.data_root))
    dr.ensure_layout()
    print(f"data root: {dr.root}")
    if not args.no_link:
        for line in link_repo(dr):
            print(line)
    return 0


def cmd_smoke(args) -> int:
    if not args.offline:
        print("smoke currently supports only --offline (no downloads are attempted)",
              file=sys.stderr)
        return 2
    dr = _open(args)  # before importing matplotlib, so MPLCONFIGDIR points into the data root
    from chord.smoke import run_smoke

    report = run_smoke(dr, args.output_dir, seed=args.seed, n_families=args.n_families, k=args.k,
                       overwrite=args.overwrite, owner=args.owner)
    for c in report["checks"]:
        print(f"[{'PASS' if c['passed'] else 'FAIL'}] {c['name']}")
    for name, s in report["summaries"].items():
        m = s["metrics"]["strict_composable_success"]
        t = s["metrics"]["twin_confusion"]["mean"]
        twin = "n/a" if t is None else f"{t:.3f}"
        print(f"{name:40s} strict_success={m['mean']:.3f} (n={m['n']})  twin_confusion={twin}")
    print(f"report: {dr.path(args.output_dir) / 'report.md'}")
    return 0 if report["all_checks_passed"] else 1


def _charts_in(template, max_twins: int | None) -> int:
    return 2 + sum(len(v) if max_twins is None else min(len(v), max_twins)
                   for v in template.twin_plan.values())


def _families_within(sizes: list[int], limit: int) -> int:
    total, fit = 0, 0
    for s in sizes:
        if total + s > limit:
            break
        total, fit = total + s, fit + 1
    return max(1, fit)


def cmd_render(args) -> int:
    dr = _open(args)
    from chord.config import load_config
    from chord.data.build import BuildConfig, build_or_reuse

    cfg = load_config(args.config)
    source_name = cfg.get("source", "fixture")
    n_ent = int(cfg.get("n_entities", 3))
    n_fam = int(cfg.get("n_families", 3))
    max_twins = cfg.get("max_twins_per_chart")
    years = tuple(cfg.get("years", (2016, 2020)))
    seed = int(cfg.get("seed", args.seed))
    make_families, source, renderer = None, None, None
    if source_name == "fixture":
        from chord.data.fixture import FICTIONAL_ENTITIES, TEMPLATE_ORDER, TEMPLATES

        if args.limit is not None:
            sizes = [_charts_in(TEMPLATES[TEMPLATE_ORDER[k % len(TEMPLATE_ORDER)]], max_twins)
                     for k in range(len(FICTIONAL_ENTITIES) // n_ent)]
            n_fam = _families_within(sizes, args.limit)
    elif source_name == "world_bank":
        from chord.data.worldbank import WDI_LIFE_EXPECTANCY, load_snapshot, wdi_families

        if args.limit is not None:
            n_fam = min(n_fam, max(1, args.limit // _charts_in(WDI_LIFE_EXPECTANCY, max_twins)))
        table, source = load_snapshot(dr.data / "raw" / "world_bank", cfg["snapshot"])
        families = wdi_families(table, n_ent, n_fam, years, seed, cfg.get("indicator_families"))
        per = Counter(f.family_id.rsplit("_g", 1)[0] for f in families)
        n_fam = len(families)
        print(f"world_bank snapshot {cfg['snapshot']}: {n_fam} country groups of {n_ent} {dict(per)}")
        make_families = lambda: families  # noqa: E731
    elif source_name == "multi":
        from chord.data.owid import load_owid_snapshot, owid_families
        from chord.data.worldbank import load_snapshot, wdi_families

        snaps = cfg["snapshots"]
        families, parts, renderers = [], [], []
        if "world_bank" in snaps:
            t, s = load_snapshot(dr.data / "raw" / "world_bank", snaps["world_bank"])
            families += wdi_families(t, n_ent, n_fam, years, seed, cfg.get("indicator_families"))
            parts.append(s)
        if "owid" in snaps:
            t, s = load_owid_snapshot(dr.data / "raw" / "owid", snaps["owid"])
            families += owid_families(t, n_ent, n_fam, years, seed, cfg.get("owid_charts"))
            parts.append(s)
        if "owid_grapher" in snaps:  # track T4a: OWID's own chart images (see chord/data/owid_grapher.py)
            from chord.data.owid_grapher import GrapherRenderer, grapher_families, load_grapher_snapshot

            raw = dr.data / "raw" / "owid_grapher"
            t, s = load_grapher_snapshot(raw, snaps["owid_grapher"])
            families += grapher_families(t, n_ent, int(cfg.get("grapher_max_families", n_fam)), years, seed,
                                         cfg.get("grapher_families"))
            parts.append(s)
            renderers.append(GrapherRenderer(raw, snaps["owid_grapher"]))
        if "fred_graph" in snaps:  # track T4c: FRED's own chart images (see chord/data/fred_graph.py)
            from chord.data.fred_graph import FredRenderer, fred_families, load_fred_snapshot

            raw = dr.data / "raw" / "fred_graph"
            t, s = load_fred_snapshot(raw, snaps["fred_graph"])
            families += fred_families(t, n_ent, int(cfg.get("fred_max_families", n_fam)), years, seed,
                                      cfg.get("fred_families"))
            parts.append(s)
            renderers.append(FredRenderer(raw, snaps["fred_graph"]))
        if cfg.get("house_renderer_prefix"):  # second renderer: its own conventions (see chord/data/house_renderer.py)
            from chord.data.house_renderer import HouseRenderer

            renderers.append(HouseRenderer(cfg["house_renderer_prefix"]))
        if renderers:
            def renderer(plan):  # each external renderer draws only its own lineages and returns None for the rest
                for r in renderers:
                    out = r(plan)
                    if out is not None:
                        return out
                return None
        source = {"source": "multi", "snapshot": "+".join(f"{k}:{v}" for k, v in sorted(snaps.items())),
                  "components": parts}
        n_fam = len(families)
        per = Counter(f.family_id.rsplit("_g", 1)[0] for f in families)
        print(f"multi-source: {n_fam} country groups of {n_ent} {dict(per)}")
        make_families = lambda: families  # noqa: E731
    else:
        print(f"unknown source {source_name!r}", file=sys.stderr)
        return 2
    bc = BuildConfig(n_families=n_fam, n_entities=n_ent, years=years, seed=seed,
                     max_twins_per_chart=max_twins,
                     themes=list(cfg.get("themes", BuildConfig().themes)),
                     holdout_themes=list(cfg.get("holdout_themes", BuildConfig().holdout_themes)),
                     holdout_family=cfg.get("holdout_family"),
                     style_holdout_split=cfg.get("style_holdout_split"),
                     holdout_train_ratio=float(cfg.get("holdout_train_ratio", 0.0)))
    if cfg.get("bridge") and make_families is not None:
        from dataclasses import replace

        from chord.data.twins import bridge_template

        bridged = [replace(f, template=bridge_template(f.template)) for f in make_families()]
        make_families = lambda: bridged  # noqa: E731
    name = args.dataset_name or cfg["dataset_name"]
    summary = build_or_reuse(dr, f"data/datasets/{name}", bc, overwrite=args.overwrite,
                             make_families=make_families, source=source, renderer=renderer)
    if summary.get("reused"):
        print(f"{summary['dataset_rel']} already built with this config and builder; hashes verified")
    print(json.dumps({k: summary[k] for k in ("dataset_rel", "dataset_hash", "n_charts",
                                              "n_questions", "n_rejected", "charts_by_split",
                                              "questions_by_operation",
                                              "pair_labels_by_kind_status")}, indent=2))
    return 0


def cmd_fetch_wdi(args) -> int:
    dr = _open(args)
    from chord.data.worldbank import fetch_snapshot, load_snapshot

    raw = dr.data / "raw" / "world_bank"
    record = fetch_snapshot(raw, args.snapshot, years=(args.start, args.end), offline=args.offline)
    table, source = load_snapshot(raw, args.snapshot)
    print(f"snapshot {raw / args.snapshot}: {len(record['files'])} files, "
          f"completed {record['completed_utc']}")
    print(json.dumps({"rows": len(table), "entity_types_in_metadata": source["entity_types"],
                      "countries_with_rows": int(table.loc[table.entity_type == "country",
                                                           "entity_id"].nunique()),
                      "dropped": source["dropped"], "indicator_names": source["indicator_names"],
                      "source_version": source["source_version"],
                      "license": source["license"]["name"]}, indent=2))
    return 0


def cmd_encode(args) -> int:
    dr = _open(args)  # before importing transformers, so HF_HOME points into the data root
    from chord.jobs import run_encode

    return run_encode(dr, args.dataset, args.output_dir, args.owner, ledger_path=args.ledger,
                      model_id=args.model_id, revision=args.revision, device=args.device,
                      dtype=args.dtype, batch_size=args.batch_size, shard_size=args.shard_size,
                      max_shards=args.max_shards, offline=args.offline,
                      planned_hours=args.planned_hours, dry_run=args.dry_run)


def _join_vlm(args) -> tuple[str, str] | None:
    if bool(args.join_vlm_schema) != bool(args.join_vlm_parse):
        raise SystemExit("--join-vlm-schema and --join-vlm-parse go together")
    return (args.join_vlm_schema, args.join_vlm_parse) if args.join_vlm_schema else None


def cmd_evaluate(args) -> int:
    dr = _open(args)
    from chord.jobs import run_evaluate

    return run_evaluate(dr, args.dataset, args.output_dir, args.retriever, index_rel=args.index,
                        splits=args.splits, k=args.k, seed=args.seed, owner=args.owner,
                        overwrite=args.overwrite, pair_models=args.pair_model, ocr_rel=args.ocr,
                        twin_density=args.twin_density, derender_join=args.derender_join,
                        query_runs=args.query_run, pool_dataset=args.pool_dataset,
                        join_parse=args.join_parse, join_posthoc_rel=args.join_posthoc_rel,
                        join_vlm=_join_vlm(args), hybrid_fallback=args.hybrid_fallback,
                        hybrid_cascade=args.hybrid_cascade, ranks_run=args.ranks_run,
                        fixed_beta=args.fixed_beta)


def cmd_encode_ocr_text(args) -> int:
    dr = _open(args)
    from chord.data.build import load_dataset
    from chord.io import read_json
    from chord.retrieval.embed import encode_chart_texts
    from chord.retrieval.ocr_optional import load_ocr
    from chord.retrieval.siglip2 import SigLIP2Encoder

    ds = load_dataset(dr, args.dataset)
    corpus = ds.store.public_corpus()
    texts = load_ocr(dr, args.ocr, corpus)
    info = read_json(dr.path(args.index) / "index_manifest.json")
    enc = SigLIP2Encoder(info["model_id"], info["revision"], offline=args.offline)
    ocr_m = read_json(dr.path(args.ocr) / "ocr_manifest.json")
    rec = encode_chart_texts(dr, args.index, corpus.ids(), texts, enc,
                             {"ocr_run": args.ocr, "ocr_sha256": ocr_m["ocr_sha256"],
                              "ocr_model": ocr_m["model_id"], "ocr_revision": ocr_m["revision"]})
    print(json.dumps(rec, indent=2))
    return 0


def cmd_reader_qa(args) -> int:
    dr = _open(args)
    from chord.jobs import run_reader_qa

    return run_reader_qa(dr, args.dataset, args.eval_dir, args.output_dir, args.owner,
                         methods=args.method, split=args.split, batch_size=args.batch_size,
                         max_questions=args.max_questions, model_id=args.model_id)


def cmd_ocr(args) -> int:
    dr = _open(args)
    from chord.jobs import run_ocr

    kind = getattr(args, "kind", "vlm")
    model = args.model_id or ("google/deplot" if kind == "deplot" else "Qwen/Qwen2.5-VL-7B-Instruct")
    return run_ocr(dr, args.dataset, args.output_dir, args.owner, model_id=model,
                   batch_size=args.batch_size, shard_size=args.shard_size,
                   max_shards=args.max_shards, offline=args.offline, kind=kind,
                   prompt_variant=getattr(args, "table_prompt", "base"),
                   image_scale=getattr(args, "image_scale", 1.0),
                   max_new_tokens=getattr(args, "max_new_tokens", None))


def cmd_derender_merge(args) -> int:
    dr = _open(args)
    from chord.jobs import run_merge_derender

    return run_merge_derender(dr, args.dataset, args.primary, args.secondary, args.output_dir, args.owner)


def cmd_finetune_pair(args) -> int:
    dr = _open(args)
    from chord.compatibility.finetune import FinetuneConfig
    from chord.jobs import run_finetune_pair

    cfg = FinetuneConfig(n_layers=args.n_layers, max_epochs=args.max_epochs, seed=args.seed,
                         lr_encoder=args.lr_encoder, facet_weight=args.facet_weight,
                         exclude_lineage_prefix=args.exclude_lineage_prefix or "", keep_lineages=args.keep_lineages)
    return run_finetune_pair(dr, args.dataset, args.index, args.output_dir, args.owner, cfg)


def cmd_train_set(args) -> int:
    dr = _open(args)
    from chord.compatibility.set_model import SetTrainConfig
    from chord.jobs import run_train_set

    cfg = SetTrainConfig(seed=args.seed, use_ocr_text=args.use_ocr_text, max_epochs=args.max_epochs,
                         lr=args.lr, patience=args.patience, grad_clip=args.grad_clip,
                         coverage=args.coverage_ocr is not None, pool_sets=args.pool_sets,
                         pool_k=args.pool_k, exclude_lineage_prefix=args.exclude_lineage_prefix,
                         keep_lineages=args.keep_lineages, listwise_weight=args.listwise_weight,
                         topk_sets=args.topk_sets, text_dropout=args.text_dropout)
    return run_train_set(dr, args.dataset, args.index, args.output_dir, args.owner, cfg,
                         device=args.device, coverage_ocr_rel=args.coverage_ocr)


def cmd_train_set_rl(args) -> int:
    dr = _open(args)
    from chord.compatibility.set_rl import SetRLConfig
    from chord.jobs import run_train_set_rl

    cfg = SetRLConfig(group=args.group, lr=args.lr, kl=args.kl, size_penalty=args.size_penalty,
                      max_epochs=args.max_epochs, patience=args.patience, seed=args.seed,
                      change_charts=args.change_charts)
    return run_train_set_rl(dr, args.dataset, args.init_model, args.output_dir, args.owner, cfg,
                            derender_rel=args.derender, answer_ocr_rel=args.ocr, device=args.device)


def cmd_llm_select(args) -> int:
    dr = _open(args)  # before importing transformers, so HF_HOME points into the data root
    from chord.jobs import run_llm_select

    return run_llm_select(dr, args.dataset, args.ocr, args.output_dir, args.owner, k=args.k,
                          max_size=args.max_size, model_id=args.model_id, splits=args.splits,
                          seed=args.seed, batch_tokens=args.batch_tokens, offline=args.offline,
                          prompt_version=args.prompt_version, pool_dataset=args.pool_dataset,
                          ranks_run=args.ranks_run)


def cmd_paraphrase(args) -> int:
    dr = _open(args)  # before importing transformers, so HF_HOME points into the data root
    from chord.jobs import run_paraphrase

    return run_paraphrase(dr, args.dataset, args.suffix, args.output_dir, args.owner, model_id=args.model_id,
                          splits=args.splits, max_attempts=args.max_attempts, batch_size=args.batch_size,
                          offline=args.offline)


def cmd_encode_queries(args) -> int:
    dr = _open(args)  # before importing transformers, so HF_HOME points into the data root
    from chord.jobs import run_encode_queries

    return run_encode_queries(dr, args.dataset, args.index, args.output_dir, args.owner, offline=args.offline)


def cmd_colqwen_rank(args) -> int:
    dr = _open(args)  # before importing transformers, so HF_HOME points into the data root
    from chord.jobs import run_colqwen_rank

    return run_colqwen_rank(dr, args.dataset, args.output_dir, args.owner, model_id=args.model_id,
                            image_run=args.image_run, batch_size=args.batch_size, offline=args.offline)


def cmd_answer_parse(args) -> int:
    dr = _open(args)  # before importing transformers, so HF_HOME points into the data root
    from chord.jobs import run_answer_parse

    return run_answer_parse(dr, args.dataset, args.output_dir, args.owner, model_id=args.model_id, splits=args.splits,
                            batch_tokens=args.batch_tokens, offline=args.offline)


def cmd_join_parse(args) -> int:
    dr = _open(args)  # before importing transformers, so HF_HOME points into the data root
    from chord.jobs import run_join_parse

    return run_join_parse(dr, args.dataset, args.ocr, args.output_dir, args.owner, model_id=args.model_id,
                          splits=args.splits, batch_tokens=args.batch_tokens, offline=args.offline,
                          measures_from=args.measures_from)


def cmd_evaluate_sets(args) -> int:
    dr = _open(args)
    from chord.jobs import run_evaluate_sets

    expand = tuple(int(x) for x in args.expand.split("x")) if args.expand else None
    return run_evaluate_sets(dr, args.dataset, args.output_dir, ocr_rel=args.ocr,
                             set_models=args.set_model or [], pair_model=args.pair_model,
                             splits=args.splits, k=args.k, seed=args.seed, owner=args.owner,
                             expand=expand, expand_index_rel=args.expand_index,
                             retriever=args.retriever, dense_rel=args.dense_index,
                             dense_extra=args.dense_extra, workers=args.workers,
                             derender_join=args.derender_join, query_runs=args.query_run,
                             pool_dataset=args.pool_dataset, join_parse=args.join_parse,
                             join_posthoc_rel=args.join_posthoc_rel, join_vlm=_join_vlm(args),
                             hybrid_fallback=args.hybrid_fallback, hybrid_cascade=args.hybrid_cascade,
                             ranks_run=args.ranks_run)


def cmd_train_retriever(args) -> int:
    dr = _open(args)
    from chord.jobs import run_train_retriever
    from chord.retrieval.train_dense import DenseTrainConfig

    cfg = DenseTrainConfig(n_vision_layers=args.n_vision_layers, n_text_layers=args.n_text_layers, lr=args.lr,
                           questions_per_step=args.questions_per_step, max_epochs=args.max_epochs,
                           seed=args.seed)
    return run_train_retriever(dr, args.dataset, args.index, args.output_dir, args.owner, cfg)


def cmd_table_qa(args) -> int:
    dr = _open(args)
    from chord.jobs import run_table_qa

    return run_table_qa(dr, args.dataset, args.eval_dir, args.output_dir, args.owner,
                        methods=args.method, derender_rel=args.derender, ocr_rel=args.ocr,
                        split=args.split, change_charts=args.change_charts, answer_parse=args.answer_parse,
                        targeted=args.targeted)


def cmd_targeted_read(args) -> int:
    dr = _open(args)
    from chord.jobs import run_targeted_read

    return run_targeted_read(dr, args.dataset, args.eval_dir, args.output_dir, args.owner, methods=args.method or [],
                             model_id=args.model_id, names_derender=args.names_derender, names_ocr=args.ocr,
                             answer_parse=args.answer_parse, split=args.split,
                             batch_size=args.batch_size, max_new_tokens=args.max_new_tokens, offline=args.offline,
                             adapter=args.adapter)


def cmd_composable_metrics(args) -> int:
    dr = _open(args)
    from chord.jobs import run_composable_metrics

    return run_composable_metrics(dr, args.eval_dir, args.output_dir, args.owner, ks=args.ks, split=args.split)


def cmd_train_pair(args) -> int:
    dr = _open(args)
    from chord.compatibility.train import TrainConfig
    from chord.jobs import run_train_pair

    cfg = TrainConfig(hidden=args.hidden, dropout=args.dropout, lr=args.lr,
                      weight_decay=args.weight_decay, batch_size=args.batch_size,
                      max_epochs=args.max_epochs, patience=args.patience, seed=args.seed,
                      exclude_invalid_twins=args.exclude_invalid_twins,
                      exclude_twin_negatives=args.exclude_twin_negatives,
                      exclude_lineage_prefix=args.exclude_lineage_prefix, keep_lineages=args.keep_lineages,
                      use_ocr_text=args.use_ocr_text)
    return run_train_pair(dr, args.dataset, args.index, args.output_dir, args.owner, cfg,
                          ledger_path=args.ledger, planned_hours=args.planned_hours,
                          device=args.device, dry_run=args.dry_run, max_steps=args.max_steps)


def cmd_diagnose_encoder(args) -> int:
    dr = _open(args)
    from chord.data.build import load_dataset
    from chord.io import read_json, write_json
    from chord.retrieval.diagnostics import run_diagnostics
    from chord.retrieval.siglip2 import SigLIP2Encoder

    ds = load_dataset(dr, args.dataset)
    info = read_json(dr.path(args.index) / "index_manifest.json")
    enc = SigLIP2Encoder(info["model_id"], info["revision"], offline=args.offline)
    report = run_diagnostics(dr, ds, args.index, enc)
    write_json(dr.path(args.output_dir) / "diagnostics.json", report)
    print(json.dumps(report, indent=2, default=str))
    return 0


def cmd_fetch_owid_grapher(args) -> int:
    dr = _open(args)
    from chord.data.owid_grapher import fetch_grapher_snapshot, load_grapher_snapshot

    raw = dr.data / "raw" / "owid_grapher"
    record = fetch_grapher_snapshot(raw, args.snapshot, offline=args.offline)
    table, source = load_grapher_snapshot(raw, args.snapshot)
    countries = table[table["entity_type"] == "country"]
    print(json.dumps({"files": len(record["files"]), "rows": len(table),
                      "countries_by_measure": countries.groupby("measure_id")["entity_id"].nunique().to_dict(),
                      "license": source["license"]["name"]}, indent=2, default=str))
    return 0


def cmd_fetch_fred_graph(args) -> int:
    dr = _open(args)
    from chord.data.fred_graph import fetch_fred_snapshot, load_fred_snapshot

    raw = dr.data / "raw" / "fred_graph"
    record = fetch_fred_snapshot(raw, args.snapshot, offline=args.offline)
    table, source = load_fred_snapshot(raw, args.snapshot)
    print(json.dumps({"files": len(record["files"]), "missing": len(record["missing"]), "rows": len(table),
                      "countries_by_measure": table.groupby("measure_id")["entity_id"].nunique().to_dict(),
                      "license": source["license"]["name"]}, indent=2, default=str))
    return 0


def cmd_fetch_owid(args) -> int:
    dr = _open(args)
    from chord.data.owid import fetch_owid_snapshot, load_owid_snapshot

    raw = dr.data / "raw" / "owid"
    record = fetch_owid_snapshot(raw, args.snapshot, offline=args.offline)
    table, source = load_owid_snapshot(raw, args.snapshot)
    countries = table[table["entity_type"] == "country"]
    print(json.dumps({"files": len(record["files"]), "rows": len(table),
                      "countries_by_measure": countries.groupby("measure_id")["entity_id"].nunique().to_dict(),
                      "citations": source["citations"], "license": source["license"]["name"]},
                     indent=2, default=str))
    return 0


def cmd_verify_dataset(args) -> int:
    from chord.data.build import verify_dataset

    dr = _open(args)
    m = verify_dataset(dr, args.dataset)
    print(f"OK {args.dataset} dataset_hash={m['dataset_hash']} files={len(m['files'])}")
    return 0


def cmd_budget(args) -> int:
    from chord.cluster.budget import BudgetLedger, JobRecord, Renewal

    ledger = BudgetLedger.load(args.ledger)
    if args.action == "report":
        print(json.dumps(ledger.report(), indent=2))
        return 0
    if args.action == "check":
        d = ledger.check(args.owner, args.hours)
        print(json.dumps(d.__dict__, indent=2))
        return 0 if d.allowed else 1
    if args.action == "record":
        d = ledger.record(JobRecord(args.job_id, args.owner, args.hours, status=args.status,
                                    note=args.note or ""))
        ledger.save(args.ledger)
        print(json.dumps(d.__dict__, indent=2))
        return 0
    if args.action == "renew":
        ledger.renew(Renewal(args.owner, args.hours, args.verified_by, args.evidence))
        ledger.save(args.ledger)
        print(json.dumps(ledger.report()[args.owner], indent=2))
        return 0
    return 2


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="chord")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("storage", help="initialize the data root layout and repo symlinks")
    _add_storage(s)
    s.set_defaults(fn=cmd_storage)

    s = sub.add_parser("smoke", help="offline end-to-end fixture run")
    _add_storage(s)
    s.add_argument("--offline", action="store_true")
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--output-dir", default="runs/fixture", help="data-root-relative")
    s.add_argument("--n-families", type=int, default=3)
    s.add_argument("--k", type=int, default=20, help="candidate pool size for selection")
    s.add_argument("--owner", default="local")
    s.add_argument("--overwrite", action="store_true", help="fixtures only: rebuild in place")
    s.set_defaults(fn=cmd_smoke)

    s = sub.add_parser("render", help="build+render a dataset version from a data config")
    _add_storage(s)
    s.add_argument("--config", required=True)
    s.add_argument("--limit", type=int, default=None, help="upper bound on number of charts")
    s.add_argument("--dataset-name", default=None)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--overwrite", action="store_true")
    s.set_defaults(fn=cmd_render)

    s = sub.add_parser("fetch-wdi", help="download (once) a pinned World Bank WDI snapshot")
    _add_storage(s)
    s.add_argument("--snapshot", required=True, help="snapshot name, e.g. wdi_2026-10-22")
    s.add_argument("--start", type=int, default=2000)
    s.add_argument("--end", type=int, default=2023)
    s.add_argument("--offline", action="store_true", help="only verify/parse an existing snapshot")
    s.set_defaults(fn=cmd_fetch_wdi)

    s = sub.add_parser("encode", help="frozen SigLIP2 chart + query embeddings (resumable shards)")
    _add_storage(s)
    s.add_argument("--dataset", required=True, help="data-root-relative dataset dir")
    s.add_argument("--output-dir", required=True, help="data-root-relative run dir; reuse it to resume")
    s.add_argument("--owner", required=True, help="authorized account owner running this job")
    s.add_argument("--model-id", default="google/siglip2-base-patch16-256")
    s.add_argument("--revision", default="main", help="pin a commit hash for exact reproduction")
    s.add_argument("--device", default="auto")
    s.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    s.add_argument("--batch-size", type=int, default=64)
    s.add_argument("--shard-size", type=int, default=512)
    s.add_argument("--max-shards", type=int, default=None, help="stop after N shards (profiling)")
    s.add_argument("--planned-hours", type=float, default=1.0, help="for the budget check")
    s.add_argument("--ledger", default=DEFAULT_LEDGER)
    s.add_argument("--offline", action="store_true", help="use only the cached model")
    s.add_argument("--dry-run", action="store_true", help="print the plan; load nothing")
    s.set_defaults(fn=cmd_encode)

    s = sub.add_parser("evaluate", help="all selection methods on one dataset, per split")
    _add_storage(s)
    s.add_argument("--fixed-beta", type=float, default=None,
                   help="diagnostic: one compatibility weight for every learned / join scorer instead of tuning on dev")
    s.add_argument("--dataset", required=True)
    s.add_argument("--output-dir", required=True)
    s.add_argument("--retriever", choices=["bm25", "bm25_ocr", "siglip2", "random", "ranks", "rrf_ranks"], required=True)
    s.add_argument("--ranks-run", default=None, help="colqwen-rank run for --retriever ranks / rrf_ranks")
    s.add_argument("--index", default=None, help="encode run dir (for --retriever siglip2)")
    s.add_argument("--ocr", default=None, help="ocr run dir (for --retriever bm25_ocr)")
    s.add_argument("--twin-density", type=float, default=1.0,
                   help="fraction of counterfactual charts kept in the corpus (adversarial load)")
    s.add_argument("--splits", nargs="+", default=["dev", "test"])
    s.add_argument("--k", type=int, default=20)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--owner", default="local")
    s.add_argument("--overwrite", action="store_true")
    s.add_argument("--pair-model", action="append", default=None,
                   help="train-pair run dir; repeatable. Selector beta is tuned on dev only")
    s.add_argument("--derender-join", action="append", default=None,
                   help="derender run dir: add the derender-then-join baseline on its tables (repeatable)")
    s.add_argument("--query-run", action="append", default=None,
                   help="encode-queries run dir: question vectors for text the models' index never saw (repeatable)")
    s.add_argument("--pool-dataset", default=None,
                   help="diagnostic: build candidate pools from this dataset's text for the same question ids "
                   "(e.g. the clean source of a paraphrased track); selectors still read --dataset's text")
    s.add_argument("--join-parse", default=None,
                   help="join-parse run dir: also run each --derender-join with LLM question parses (_llmparse)")
    s.add_argument("--join-posthoc-rel", action="store_true",
                   help="also run each join with the post-hoc T4a rule: 'Change in' / '+N%%' marks a relative "
                   "(indexed) series (_posthocrel)")
    s.add_argument("--join-vlm-schema", default=None,
                   help="derender --kind vlm_schema run: also run each join with the chart schema read by a VLM")
    s.add_argument("--join-vlm-parse", default=None,
                   help="join-parse run made with --measures-from <the same vlm_schema run> (_vlmschema)")
    s.add_argument("--hybrid-fallback", action="store_true",
                   help="also report every join x learned model as extraction with a learned fallback: the join's "
                   "selection unless it found no joinable set (fallback__<join>__<learned>)")
    s.add_argument("--hybrid-cascade", action="store_true",
                   help="also report rule join -> VLM-schema join -> learned model, each step taken only where the "
                   "previous join found no joinable set (cascade__<vlm join>__<learned>; needs --join-vlm-schema)")
    s.set_defaults(fn=cmd_evaluate)

    s = sub.add_parser("ocr", help="transcribe visible chart text from pixels with a frozen VLM")
    _add_storage(s)
    s.add_argument("--dataset", required=True)
    s.add_argument("--output-dir", required=True)
    s.add_argument("--owner", required=True)
    s.add_argument("--model-id", default="Qwen/Qwen2.5-VL-3B-Instruct")
    s.add_argument("--batch-size", type=int, default=8)
    s.add_argument("--shard-size", type=int, default=32)
    s.add_argument("--max-shards", type=int, default=None)
    s.add_argument("--offline", action="store_true")
    s.set_defaults(fn=cmd_ocr)

    s = sub.add_parser("reader-qa", help="frozen VLM answers from each method's selected charts")
    _add_storage(s)
    s.add_argument("--dataset", required=True)
    s.add_argument("--eval-dir", required=True, help="evaluate run dir holding <split>/selections/")
    s.add_argument("--method", action="append", required=True, help="selection name; repeatable")
    s.add_argument("--split", default="test")
    s.add_argument("--output-dir", required=True)
    s.add_argument("--owner", required=True)
    s.add_argument("--batch-size", type=int, default=8)
    s.add_argument("--max-questions", type=int, default=None)
    s.add_argument("--model-id", default="Qwen/Qwen2.5-VL-3B-Instruct")
    s.set_defaults(fn=cmd_reader_qa)

    s = sub.add_parser("derender", help="DePlot chart-to-table from pixels (cached, resumable)")
    _add_storage(s)
    s.add_argument("--dataset", required=True)
    s.add_argument("--output-dir", required=True)
    s.add_argument("--owner", required=True)
    s.add_argument("--batch-size", type=int, default=16)
    s.add_argument("--shard-size", type=int, default=64)
    s.add_argument("--max-shards", type=int, default=None)
    s.add_argument("--offline", action="store_true")
    s.add_argument("--kind", choices=["deplot", "vlm_table", "vlm_schema"], default="deplot",
                   help="vlm_table: a Qwen2.5-VL prompted for the same linearized table; vlm_schema: the chart's "
                   "group, absolute / relative, measure and years (join baseline, --join-vlm-schema)")
    s.add_argument("--model-id", default=None, help="default: google/deplot or Qwen2.5-VL-7B (vlm_table)")
    s.add_argument("--max-new-tokens", type=int, default=None, help="reply budget (default: the reader's own, 384 for tables)")
    s.add_argument("--table-prompt", choices=["base", "precise"], default="base",
                   help="vlm_table only: 'precise' adds gridline / log-axis / grouped-bar reading instructions")
    s.add_argument("--image-scale", type=float, default=1.0, help="vlm_table only: resize charts before reading")
    s.set_defaults(fn=cmd_ocr)

    s = sub.add_parser("derender-merge", help="reader ensemble: cell-wise mean of two derender runs")
    _add_storage(s)
    s.add_argument("--dataset", required=True)
    s.add_argument("--primary", required=True, help="derender run whose series labels lead (e.g. vlm_table)")
    s.add_argument("--secondary", required=True)
    s.add_argument("--output-dir", required=True)
    s.add_argument("--owner", required=True)
    s.set_defaults(fn=cmd_derender_merge)

    s = sub.add_parser("finetune-pair", help="Stage A: partially fine-tune SigLIP2 with the pair head")
    _add_storage(s)
    s.add_argument("--dataset", required=True)
    s.add_argument("--index", required=True, help="frozen base encode run")
    s.add_argument("--output-dir", required=True)
    s.add_argument("--owner", required=True)
    s.add_argument("--n-layers", type=int, default=4)
    s.add_argument("--max-epochs", type=int, default=4)
    s.add_argument("--lr-encoder", type=float, default=1e-5)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--facet-weight", type=float, default=0.0,
                   help="main.tex L_facet: > 0 adds provenance-supervised facet heads (transform, role); writes facets.json")
    s.add_argument("--exclude-lineage-prefix", default=None, help="drop these train lineages (pair and facet labels)")
    s.add_argument("--keep-lineages", type=int, default=0, help="few-shot: keep N of the excluded lineages")
    s.set_defaults(fn=cmd_finetune_pair)

    s = sub.add_parser("train-set", help="Stage B set-validity model (oracle-labelled subsets)")
    _add_storage(s)
    s.add_argument("--dataset", required=True)
    s.add_argument("--index", required=True)
    s.add_argument("--output-dir", required=True)
    s.add_argument("--owner", required=True)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--max-epochs", type=int, default=40)
    s.add_argument("--lr", type=float, default=5e-4)
    s.add_argument("--patience", type=int, default=6)
    s.add_argument("--grad-clip", type=float, default=0.0)
    s.add_argument("--use-ocr-text", action="store_true")
    s.add_argument("--coverage-ocr", default=None,
                   help="ocr run dir: add question-entity coverage features from chart OCR text")
    s.add_argument("--pool-sets", type=int, default=0,
                   help="extra oracle-labelled sets per question from its BM25+OCR top-k pool")
    s.add_argument("--pool-k", type=int, default=40, help="pool depth for --pool-sets")
    s.add_argument("--exclude-lineage-prefix", default=None,
                   help="drop train-split lineages with this prefix (e.g. owidg_: zero-shot on a held-out source)")
    s.add_argument("--keep-lineages", type=int, default=0,
                   help="with --exclude-lineage-prefix: keep this many of those lineages (few-shot curve)")
    s.add_argument("--listwise-weight", type=float, default=0.0,
                   help="main.tex Stage B: add a per-question listwise loss (valid sets above all candidates)")
    s.add_argument("--topk-sets", action="store_true",
                   help="add each question's relevance-only top-2 / top-3 pool sets as labelled candidates")
    s.add_argument("--text-dropout", type=float, default=0.0,
                   help="caption dropout: zero each chart's OCR-text embedding with this probability in training")
    s.add_argument("--device", default="auto")
    s.set_defaults(fn=cmd_train_set)

    s = sub.add_parser("train-set-rl", help="Stage C: GRPO of a set model with a frozen-reader answer reward")
    _add_storage(s)
    s.add_argument("--dataset", required=True)
    s.add_argument("--init-model", required=True, help="Stage B set model run (its candidates and features)")
    s.add_argument("--derender", required=True, help="derender run: the frozen reader's tables")
    s.add_argument("--ocr", default=None, help="ocr run for the reader (default: the init model's coverage OCR)")
    s.add_argument("--output-dir", required=True)
    s.add_argument("--owner", required=True)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--group", type=int, default=16)
    s.add_argument("--lr", type=float, default=5e-5)
    s.add_argument("--kl", type=float, default=0.05)
    s.add_argument("--size-penalty", type=float, default=0.1)
    s.add_argument("--max-epochs", type=int, default=12)
    s.add_argument("--patience", type=int, default=3)
    s.add_argument("--change-charts", action="store_true", help="reader's post-hoc OWID 'Change in' reading")
    s.add_argument("--device", default="auto")
    s.set_defaults(fn=cmd_train_set_rl)

    s = sub.add_parser("evaluate-sets", help="Stage B: adaptive-size (2-3) evidence-set selection")
    _add_storage(s)
    s.add_argument("--dataset", required=True)
    s.add_argument("--output-dir", required=True)
    s.add_argument("--ocr", required=True)
    s.add_argument("--set-model", action="append")
    s.add_argument("--pair-model", default=None)
    s.add_argument("--splits", nargs="+", default=["dev", "test"])
    s.add_argument("--k", type=int, default=12)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--owner", default="local")
    s.add_argument("--expand", default=None,
                   help="SEEDSxPER, e.g. 5x2: add image-neighbours of the top SEEDS candidates")
    s.add_argument("--expand-index", default=None, help="encode run used for neighbour search")
    s.add_argument("--ranks-run", default=None, help="colqwen-rank run for --retriever ranks / rrf_ranks")
    s.add_argument("--retriever", choices=["bm25_ocr", "bm25_decomp", "dense", "rrf", "rrf_decomp", "ranks", "rrf_ranks"],
                   default="bm25_ocr", help="candidate pools: BM25+OCR, per-entity decomposed BM25, a trained "
                   "dense index, or RRF fusion of (decomposed) BM25 with dense")
    s.add_argument("--dense-index", default=None, help="encode run from train-retriever")
    s.add_argument("--dense-extra", type=int, default=0,
                   help="append this many new --dense-index candidates below the pool (union pool)")
    s.add_argument("--workers", type=int, default=1,
                   help="CPU processes for the oracle set ceiling (selections are identical to serial)")
    s.add_argument("--derender-join", action="append", default=None,
                   help="derender run dir: add the derender-then-join baseline on its tables (repeatable)")
    s.add_argument("--query-run", action="append", default=None,
                   help="encode-queries run dir: question vectors for text the models' index never saw (repeatable)")
    s.add_argument("--pool-dataset", default=None,
                   help="diagnostic: build candidate pools from this dataset's text for the same question ids "
                   "(e.g. the clean source of a paraphrased track); selectors still read --dataset's text")
    s.add_argument("--join-parse", default=None,
                   help="join-parse run dir: also run each --derender-join with LLM question parses (_llmparse)")
    s.add_argument("--join-posthoc-rel", action="store_true",
                   help="also run each join with the post-hoc T4a rule: 'Change in' / '+N%%' marks a relative "
                   "(indexed) series (_posthocrel)")
    s.add_argument("--join-vlm-schema", default=None,
                   help="derender --kind vlm_schema run: also run each join with the chart schema read by a VLM")
    s.add_argument("--join-vlm-parse", default=None,
                   help="join-parse run made with --measures-from <the same vlm_schema run> (_vlmschema)")
    s.add_argument("--hybrid-fallback", action="store_true",
                   help="also report every join x learned model as extraction with a learned fallback: the join's "
                   "selection unless it found no joinable set (fallback__<join>__<learned>)")
    s.add_argument("--hybrid-cascade", action="store_true",
                   help="also report rule join -> VLM-schema join -> learned model, each step taken only where the "
                   "previous join found no joinable set (cascade__<vlm join>__<learned>; needs --join-vlm-schema)")
    s.set_defaults(fn=cmd_evaluate_sets)

    s = sub.add_parser("paraphrase", help="track T1: derived datasets with LLM-paraphrased question text")
    _add_storage(s)
    s.add_argument("--dataset", action="append", required=True, help="source dataset (repeatable)")
    s.add_argument("--suffix", default="_para", help="derived dataset = <dataset><suffix>")
    s.add_argument("--output-dir", required=True, help="run dir for the reply cache")
    s.add_argument("--owner", required=True)
    s.add_argument("--model-id", default="microsoft/phi-4")
    s.add_argument("--splits", nargs="+", default=["dev", "test"])
    s.add_argument("--max-attempts", type=int, default=4)
    s.add_argument("--batch-size", type=int, default=64)
    s.add_argument("--offline", action="store_true")
    s.set_defaults(fn=cmd_paraphrase)

    s = sub.add_parser("colqwen-rank", help="rank every question's charts with frozen ColQwen2 late interaction")
    _add_storage(s)
    s.add_argument("--dataset", required=True)
    s.add_argument("--output-dir", required=True)
    s.add_argument("--owner", required=True)
    s.add_argument("--model-id", default="vidore/colqwen2-v1.0-hf")
    s.add_argument("--image-run", default=None, help="reuse this run's chart token vectors (same charts)")
    s.add_argument("--batch-size", type=int, default=8)
    s.add_argument("--offline", action="store_true")
    s.set_defaults(fn=cmd_colqwen_rank)

    s = sub.add_parser("answer-parse", help="LLM question-to-program parses for the answer reader (table-qa --answer-parse)")
    _add_storage(s)
    s.add_argument("--dataset", required=True)
    s.add_argument("--output-dir", required=True)
    s.add_argument("--owner", required=True)
    s.add_argument("--model-id", default="Qwen/Qwen2.5-VL-7B-Instruct")
    s.add_argument("--splits", nargs="+", default=["dev", "test"])
    s.add_argument("--batch-tokens", type=int, default=32768)
    s.add_argument("--offline", action="store_true")
    s.set_defaults(fn=cmd_answer_parse)

    s = sub.add_parser("join-parse", help="LLM question parses (measure, years, change) for --join-parse")
    _add_storage(s)
    s.add_argument("--dataset", required=True)
    s.add_argument("--ocr", required=True, help="ocr run dir: the measure names come from its chart titles")
    s.add_argument("--output-dir", required=True)
    s.add_argument("--owner", required=True)
    s.add_argument("--model-id", default="Qwen/Qwen2.5-VL-7B-Instruct")
    s.add_argument("--splits", nargs="+", default=["dev", "test"])
    s.add_argument("--batch-tokens", type=int, default=32768)
    s.add_argument("--offline", action="store_true")
    s.add_argument("--measures-from", default=None,
                   help="derender --kind vlm_schema run: link questions to the VLM's measure names, not OCR titles")
    s.set_defaults(fn=cmd_join_parse)

    s = sub.add_parser("encode-queries", help="question vectors only, with an existing index's encoder")
    _add_storage(s)
    s.add_argument("--dataset", required=True)
    s.add_argument("--index", required=True, help="encode run whose encoder (and corpus) to use")
    s.add_argument("--output-dir", required=True)
    s.add_argument("--owner", required=True)
    s.add_argument("--offline", action="store_true")
    s.set_defaults(fn=cmd_encode_queries)

    s = sub.add_parser("llm-select", help="baseline: LLM listwise reranker over candidates' OCR text")
    _add_storage(s)
    s.add_argument("--dataset", required=True)
    s.add_argument("--ocr", required=True, help="ocr run dir (BM25 pools and the candidate descriptions)")
    s.add_argument("--output-dir", required=True)
    s.add_argument("--owner", required=True)
    s.add_argument("--k", type=int, default=20)
    s.add_argument("--max-size", type=int, choices=[2, 3], default=2, help="2: exactly two charts; 3: two or three")
    s.add_argument("--model-id", default="Qwen/Qwen2.5-VL-7B-Instruct")
    s.add_argument("--splits", nargs="+", default=["test"])
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--batch-tokens", type=int, default=32768)
    s.add_argument("--prompt-version", choices=["v1", "v2", "v3", "v4"], default="v2",
                   help="v1: numbers only (24 tokens); v2: brief reasoning, then an Answer: line (1024 tokens); "
                   "v3: v2 with a size-neutral 2-or-3 rule; v4: v3 plus an entity-coverage rule, no 'smallest set' (post hoc, sg035)")
    s.add_argument("--pool-dataset", default=None,
                   help="diagnostic: build candidate pools from this dataset's text for the same question ids "
                   "(e.g. the clean source of a paraphrased track); selectors still read --dataset's text")
    s.add_argument("--ranks-run", default=None,
                   help="colqwen-rank run: BM25 + ColQwen2 fused pools (as evaluate --retriever rrf_ranks)")
    s.add_argument("--offline", action="store_true")
    s.set_defaults(fn=cmd_llm_select)

    s = sub.add_parser("train-retriever", help="contrastive retrieval fine-tuning of SigLIP2 (top layers)")
    _add_storage(s)
    s.add_argument("--dataset", required=True)
    s.add_argument("--index", required=True, help="frozen base encode run")
    s.add_argument("--output-dir", required=True)
    s.add_argument("--owner", required=True)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--n-vision-layers", type=int, default=4)
    s.add_argument("--n-text-layers", type=int, default=4)
    s.add_argument("--lr", type=float, default=1e-5)
    s.add_argument("--questions-per-step", type=int, default=16)
    s.add_argument("--max-epochs", type=int, default=8)
    s.set_defaults(fn=cmd_train_retriever)

    s = sub.add_parser("composable-metrics",
                       help="Composable Recall@k and Alignment-F1 of every method of an evaluate(-sets) run")
    _add_storage(s)
    s.add_argument("--eval-dir", required=True, help="evaluate or evaluate-sets run")
    s.add_argument("--output-dir", required=True)
    s.add_argument("--owner", required=True)
    s.add_argument("--ks", type=int, nargs="+", default=[2, 3, 5, 10, 20])
    s.add_argument("--split", default="test")
    s.set_defaults(fn=cmd_composable_metrics)

    s = sub.add_parser("targeted-read", help="question-conditioned chart reading for table-qa --targeted (GPU)")
    _add_storage(s)
    s.add_argument("--dataset", required=True)
    s.add_argument("--eval-dir", required=True)
    s.add_argument("--method", action="append", default=None, help="selections to read (reference charts always)")
    s.add_argument("--model-id", default="Qwen/Qwen2.5-VL-7B-Instruct")
    s.add_argument("--adapter", default=None, help="LoRA run dir (scripts/table_lora.py) merged into --model-id")
    s.add_argument("--names-derender", required=True, help="full-table derender run: the chart's series labels")
    s.add_argument("--ocr", required=True, help="ocr run: more series labels (legend lines)")
    s.add_argument("--answer-parse", default=None, help="answer-parse run: the years each question needs")
    s.add_argument("--split", default="test")
    s.add_argument("--batch-size", type=int, default=8)
    s.add_argument("--max-new-tokens", type=int, default=160)
    s.add_argument("--offline", action="store_true")
    s.add_argument("--output-dir", required=True)
    s.add_argument("--owner", required=True)
    s.set_defaults(fn=cmd_targeted_read)

    s = sub.add_parser("table-qa", help="derender-then-execute reader on each method's selections")
    _add_storage(s)
    s.add_argument("--dataset", required=True)
    s.add_argument("--eval-dir", required=True)
    s.add_argument("--method", action="append", required=True)
    s.add_argument("--derender", required=True, help="derender run dir")
    s.add_argument("--ocr", required=True, help="ocr run dir (role/unit cues from pixels)")
    s.add_argument("--split", default="test")
    s.add_argument("--output-dir", required=True)
    s.add_argument("--owner", required=True)
    s.add_argument("--targeted", default=None,
                   help="targeted-read run: its per-(question, chart) transcripts replace the full tables")
    s.add_argument("--answer-parse", default=None, help="answer-parse run: its programs replace the wording patterns")
    s.add_argument("--change-charts", action="store_true",
                   help="post hoc: read OWID \"Change in\" charts (percent change since the first year) as an index")
    s.set_defaults(fn=cmd_table_qa)

    s = sub.add_parser("encode-ocr-text", help="embed OCR transcripts with an encode run's text tower")
    _add_storage(s)
    s.add_argument("--dataset", required=True)
    s.add_argument("--index", required=True, help="encode run dir (output goes next to it)")
    s.add_argument("--ocr", required=True, help="ocr run dir")
    s.add_argument("--offline", action="store_true")
    s.set_defaults(fn=cmd_encode_ocr_text)

    s = sub.add_parser("train-pair", help="train the operation-conditioned pair model (resumable)")
    _add_storage(s)
    s.add_argument("--dataset", required=True)
    s.add_argument("--index", required=True, help="encode run dir with chart + query embeddings")
    s.add_argument("--output-dir", required=True, help="run dir; re-run the same command to resume")
    s.add_argument("--owner", required=True)
    s.add_argument("--hidden", type=int, default=256)
    s.add_argument("--dropout", type=float, default=0.1)
    s.add_argument("--lr", type=float, default=1e-3)
    s.add_argument("--weight-decay", type=float, default=1e-4)
    s.add_argument("--batch-size", type=int, default=256)
    s.add_argument("--max-epochs", type=int, default=60)
    s.add_argument("--patience", type=int, default=8)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--exclude-invalid-twins", action="store_true",
                   help="narrow ablation: drop invalid pairs of kind 'twin' only")
    s.add_argument("--exclude-twin-negatives", action="store_true",
                   help="ablation D: drop every invalid pair that contains a counterfactual chart")
    s.add_argument("--exclude-lineage-prefix", default=None,
                   help="drop train-split lineages with this prefix (e.g. owidg_: zero-shot on a held-out source)")
    s.add_argument("--keep-lineages", type=int, default=0,
                   help="with --exclude-lineage-prefix: keep this many of those lineages (few-shot curve)")
    s.add_argument("--use-ocr-text", action="store_true",
                   help="add embeddings of OCR text (run encode-ocr-text on --index first)")
    s.add_argument("--device", default="auto")
    s.add_argument("--max-steps", type=int, default=None, help="stop early (resume tests)")
    s.add_argument("--planned-hours", type=float, default=0.5)
    s.add_argument("--ledger", default=DEFAULT_LEDGER)
    s.add_argument("--dry-run", action="store_true")
    s.set_defaults(fn=cmd_train_pair)

    s = sub.add_parser("diagnose-encoder", help="probe what a cached encoder can and cannot see")
    _add_storage(s)
    s.add_argument("--dataset", required=True)
    s.add_argument("--index", required=True, help="encode run dir")
    s.add_argument("--output-dir", required=True)
    s.add_argument("--offline", action="store_true")
    s.set_defaults(fn=cmd_diagnose_encoder)

    s = sub.add_parser("fetch-owid", help="download (once) a pinned Our World in Data snapshot")
    _add_storage(s)
    s.add_argument("--snapshot", required=True, help="snapshot name, e.g. owid_2026-10-23")
    s.add_argument("--offline", action="store_true")
    s.set_defaults(fn=cmd_fetch_owid)

    s = sub.add_parser("fetch-owid-grapher", help="download (once) the OWID grapher CSVs / configs for track T4a")
    _add_storage(s)
    s.add_argument("--snapshot", required=True, help="snapshot name, e.g. owidg_2026-10-26")
    s.add_argument("--offline", action="store_true")
    s.set_defaults(fn=cmd_fetch_owid_grapher)

    s = sub.add_parser("fetch-fred-graph", help="download (once) the FRED OECD series CSVs for track T4c")
    _add_storage(s)
    s.add_argument("--snapshot", required=True, help="snapshot name, e.g. fredg_2026-10-28")
    s.add_argument("--offline", action="store_true")
    s.set_defaults(fn=cmd_fetch_fred_graph)

    s = sub.add_parser("verify-dataset", help="recheck every file hash of a dataset version")
    _add_storage(s)
    s.add_argument("--dataset", required=True, help="data-root-relative dataset dir")
    s.set_defaults(fn=cmd_verify_dataset)

    s = sub.add_parser("budget", help="per-account 16 h allocation ledger (planning only)")
    s.add_argument("action", choices=["report", "check", "record", "renew"])
    s.add_argument("--ledger", default=DEFAULT_LEDGER)
    s.add_argument("--owner")
    s.add_argument("--hours", type=float)
    s.add_argument("--job-id")
    s.add_argument("--status", default="planned")
    s.add_argument("--note")
    s.add_argument("--verified-by", default="")
    s.add_argument("--evidence", default="")
    s.set_defaults(fn=cmd_budget)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.fn(args)
    except StorageError as exc:
        print(f"storage error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

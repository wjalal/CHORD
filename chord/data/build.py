"""Build an immutable ChartLake-Lite dataset version under the data root.

Layout (all paths data-root-relative, rooted at ``dataset_rel``)::

    normalized/<lineage>.parquet      source tables (never modified after write)
    tables/<chart_id>.parquet         exactly the rows each chart displays
    charts/<chart_id>.png             rendered image
    render_specs/<chart_id>.json      render specification
    provenance/charts.jsonl           PRIVATE ChartProvenance
    provenance/mutations.jsonl        PRIVATE MutationSpec
    manifests/public_charts.jsonl     PUBLIC RetrievalChart
    manifests/splits.json             lineage -> split, seed, caveats
    questions/questions.jsonl         PRIVATE QuestionRecord
    questions/public_questions.jsonl  PUBLIC PublicQuestion
    questions/rejected.jsonl          rejected candidates with reasons
    labels/pair_labels.jsonl          PRIVATE question-conditional PairLabel
    reports/...                       QC pairs, stats, render log, contact sheet
    dataset_manifest.json             SHA-256 of every file + dataset hash
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import warnings
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone

from chord import RENDER_VERSION, SCHEMA_VERSION
from chord.data.fixture import make_fixture_families
from chord.data.renderer import contact_sheet, render_with_rejection
from chord.data.split import assign_family_holdout, assign_splits, check_leakage, split_weakness
from chord.data.twins import family_plans
from chord.hashing import sha256_bytes, sha256_file, stable_hash
from chord.io import (atomic_write_bytes, read_json, read_jsonl, write_json, write_jsonl,
                      write_parquet)
from chord.programs.oracle import validate_alignment
from chord.programs.questions import FactoryConfig, generate_family_questions
from chord.provenance import ProvenanceStore, check_foreign_keys
from chord.schemas import (ChartProvenance, MutationSpec, PublicQuestion, QuestionRecord,
                           from_dict, to_dict)
from chord.seed import derive_seed
from chord.storage import DataRoot


BUILD_MARKER = "BUILD_IN_PROGRESS.json"
# Bump whenever the builder's output changes for the same config; reuse requires equality.
# 2: pair labels restricted to the question's split; cross-lineage pairs get their own kind.
# 3: evidence enumeration limited to charts that can be valid (exact); wrong-entity topical
#    negatives sampled (FactoryConfig.max_topical_negatives) instead of enumerated.
BUILDER_VERSION = 3


class DatasetExistsError(FileExistsError):
    pass


def _pid_alive(pid) -> bool:
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _prepare_target(ds, overwrite: bool) -> None:
    """Clear the way for a build. Completed datasets are immutable; our own crashed builds are not."""
    if not ds.exists():
        return
    if not any(p.is_file() for p in ds.rglob("*")):
        shutil.rmtree(ds)  # only empty directories, e.g. a build that died on its first write
        return
    if (ds / "dataset_manifest.json").exists():
        if not overwrite:
            raise DatasetExistsError(f"{ds} is a completed dataset; datasets are immutable "
                                     "(use a new version name, or --overwrite for fixtures)")
        shutil.rmtree(ds)
        return
    marker = ds / BUILD_MARKER
    if not marker.exists():
        raise DatasetExistsError(f"{ds} contains files but is not a CHORD dataset; refusing to delete")
    info = read_json(marker)
    same_host = info.get("host") == socket.gethostname()
    if same_host and _pid_alive(info.get("pid")) and info.get("pid") != os.getpid():
        raise DatasetExistsError(f"{ds} is being built right now by pid {info['pid']}")
    if not same_host and not overwrite:
        raise DatasetExistsError(f"{ds} is an incomplete build from host {info.get('host')}; if that "
                                 "process is gone, re-run with --overwrite")
    warnings.warn(f"removing incomplete build left by a crashed run: {ds}", stacklevel=3)
    shutil.rmtree(ds)


class IntegrityError(RuntimeError):
    pass


@dataclass
class BuildConfig:
    n_families: int = 3
    n_entities: int = 3
    years: tuple = (2016, 2020)
    seed: int = 42
    split_ratios: tuple = (0.7, 0.15, 0.15)
    themes: list = field(default_factory=lambda: ["plain", "grid", "dark", "mono"])
    holdout_themes: list = field(default_factory=lambda: ["soft"])  # style-holdout suite only
    max_twins_per_chart: int | None = None
    max_render_attempts: int = 8
    contact_sheet_max: int = 30
    qc_max_questions: int = 40
    holdout_family: str | None = None  # e.g. "wdi_unemployment": whole family -> test split
    style_holdout_split: str | None = None  # render this split ONLY with holdout_themes
    holdout_train_ratio: float = 0.0  # with holdout_family: this share of its lineages -> train (T4a)

    def __post_init__(self):
        overlap = set(self.themes) & set(self.holdout_themes)
        if overlap:
            raise ValueError(f"holdout themes {overlap} also in training themes")


def _point_values(table, q: QuestionRecord) -> dict:
    ents = set(q.alignment["required_entities"])
    years = set(q.alignment["required_years"])
    sub = table[table["entity_id"].isin(ents) & table["year"].isin(years)]
    return {f"{r.entity_id}@{r.year}": r.value for r in sub.itertuples()}


def _qc_rows(questions: list[QuestionRecord], store: ProvenanceStore, limit: int) -> list[dict]:
    rows = []
    for q in questions[:limit]:
        if len(q.gold_chart_ids) != 2:
            continue  # QC table is pairwise; set-level gold is covered by dataset_stats
        a_gold, b_gold = q.gold_chart_ids
        pairs = [("gold", a_gold, b_gold)]
        for kind, ids in (("adversarial", q.adversarial_chart_ids),
                          ("lookalike", q.valid_lookalike_chart_ids),
                          ("ambiguous", q.ambiguous_chart_ids)):
            for twin in ids:
                other = b_gold if store.chart(twin).counterfactual_of == a_gold else a_gold
                pairs.append((kind, twin, other))
        for kind, i, j in pairs:
            v = validate_alignment(q, store.chart(i), store.chart(j), store)
            rows.append({
                "question_id": q.question_id, "question": q.question, "kind": kind,
                "chart_i": i, "chart_j": j,
                "mutation_i": store.chart(i).mutation, "mutation_j": store.chart(j).mutation,
                "status": v.status, "reason_codes": v.reason_codes,
                "values_i": _point_values(store.table(i), q), "unit_i": store.chart(i).unit,
                "norm_i": store.chart(i).normalization,
                "values_j": _point_values(store.table(j), q), "unit_j": store.chart(j).unit,
                "norm_j": store.chart(j).normalization,
                "computed_answer": v.computed_answer, "gold_answer": q.gold_answer,
            })
    return rows


def _qc_markdown(rows: list[dict]) -> str:
    out = ["# QC: sampled chart pairs with values and validator reasons", "",
           "| question | kind | mutation | status | reasons | values (twin/i) | gold |",
           "|---|---|---|---|---|---|---|"]
    for r in rows:
        vals = ", ".join(f"{k}={v:.4g}" for k, v in sorted(r["values_i"].items())) or "(none)"
        mut = r["mutation_i"] or r["mutation_j"] or "-"
        out.append(f"| {r['question_id']} | {r['kind']} | {mut} | {r['status']} | "
                   f"{', '.join(r['reason_codes'])} | {vals} [{r['unit_i']}/{r['norm_i']}] | "
                   f"{r['gold_answer']} |")
    return "\n".join(out) + "\n"


FIXTURE_SOURCE = {"source": "fixture", "snapshot": None}


def build_fixture_dataset(data_root: DataRoot, dataset_rel: str, cfg: BuildConfig,
                          overwrite: bool = False) -> dict:
    return build_dataset(data_root, dataset_rel, cfg, overwrite)


def build_dataset(data_root: DataRoot, dataset_rel: str, cfg: BuildConfig, overwrite: bool = False,
                  families: list | None = None, source: dict | None = None, renderer=None) -> dict:
    """Families default to the offline fixture. ``source`` describes real-data provenance.
    ``renderer(plan) -> (png, spec, displayed rows) | None`` supplies external chart images (e.g. OWID grapher
    exports, track T4a); plans it returns ``None`` for are rendered here as usual."""
    ds = data_root.path(dataset_rel)
    manifest_path = ds / "dataset_manifest.json"
    _prepare_target(ds, overwrite)
    ds.mkdir(parents=True)
    write_json(ds / BUILD_MARKER, {"host": socket.gethostname(), "pid": os.getpid(),
                                   "started_utc": datetime.now(timezone.utc).isoformat()})
    rel = lambda *parts: "/".join([dataset_rel.rstrip("/"), *parts])  # noqa: E731

    if families is None:
        families = make_fixture_families(cfg.n_families, cfg.seed, cfg.n_entities, tuple(cfg.years))
    source = source or FIXTURE_SOURCE
    if source["source"] != "fixture":
        write_json(ds / "sources.json", source)
    lineages = [f.family_id for f in families]
    group_split = (assign_family_holdout(lineages, cfg.holdout_family, cfg.seed,
                                         holdout_train_ratio=cfg.holdout_train_ratio)
                   if cfg.holdout_family else
                   assign_splits(lineages, cfg.seed, tuple(cfg.split_ratios)))
    for f in families:
        write_parquet(data_root.path(rel("normalized", f"{f.family_id}.parquet")), f.table)

    provs, mutations, render_log, tables = [], [], [], {}
    originals: dict[str, dict[str, str]] = {}
    key_to_id: dict[str, str] = {}
    for f in families:
        split = group_split[f.family_id]
        originals[f.family_id] = {}
        for p in family_plans(f, split, cfg.seed, cfg.max_twins_per_chart):
            render_seed = derive_seed(cfg.seed, "render", p.key)
            themes = cfg.holdout_themes if split == cfg.style_holdout_split else cfg.themes
            external = renderer(p) if renderer else None
            if external is not None:
                png, spec, shown = external
                rejected = []
            else:
                png, spec, rejected = render_with_rejection(p.rows, render_seed, p.chart_type, p.y_scale,
                                                            themes, cfg.max_render_attempts)
                shown = p.rows
            chart_id = "c_" + stable_hash({"content": p.key, "spec": spec.to_dict()}, length=16)
            if chart_id in tables:
                raise IntegrityError(f"chart id collision {chart_id}")
            image_rel = rel("charts", f"{chart_id}.png")
            table_rel = rel("tables", f"{chart_id}.parquet")
            spec_rel = rel("render_specs", f"{chart_id}.json")
            atomic_write_bytes(data_root.path(image_rel), png)
            write_parquet(data_root.path(table_rel), shown)
            write_json(data_root.path(spec_rel), spec.to_dict())
            parent = key_to_id[p.parent_key] if p.parent_key else None
            first = shown.iloc[0].to_dict()
            prov = ChartProvenance(
                chart_id=chart_id, image_path=image_rel, image_sha256=sha256_bytes(png),
                visible_title=spec.title, caption=spec.caption, split=split,
                lineage_group=f.family_id, source_id=str(first["source_family"]),
                source_table_id=f.family_id,
                measure_id=first["measure_id"], concept_id=first["concept_id"],
                entity_keys=sorted(shown["entity_id"].unique().tolist()),
                time_start=int(shown["year"].min()), time_end=int(shown["year"].max()),
                time_granularity=first["time_granularity"], unit=first["unit"],
                unit_dimension=first["unit_dimension"], normalization=first["normalization"],
                transform="log_display" if p.y_scale == "log" else "none",
                chart_type=p.chart_type, style_theme=spec.theme, render_seed=render_seed,
                render_version=RENDER_VERSION, render_spec_path=spec_rel, table_ref=table_rel,
                parents=[parent] if parent else [], counterfactual_of=parent, mutation=p.mutation,
                in_corpus=not p.withheld,
            )
            prov.validate()
            provs.append(prov)
            tables[chart_id] = shown
            key_to_id[p.key] = chart_id
            if p.mutation is None:
                originals[f.family_id][p.role] = chart_id
            else:
                mutations.append(MutationSpec(chart_id, parent, p.mutation, p.mutation_params))
            render_log.append({"chart_id": chart_id, "rejected_attempts": rejected,
                               "accepted_attempt": spec.attempt})

    store = ProvenanceStore(provs, data_root=data_root, tables=tables)
    questions, rejected_q, labels = [], [], []
    for f in families:
        acc, rej, lab = generate_family_questions(f, group_split[f.family_id], originals[f.family_id],
                                                  store, cfg.seed, FactoryConfig())
        questions += acc
        rejected_q += rej
        labels += lab
    questions.sort(key=lambda q: q.question_id)
    check_foreign_keys(store, questions)
    leakage = check_leakage(store, questions, labels)

    provs.sort(key=lambda c: c.chart_id)
    # `in_corpus` is written only when False, keeping pre-Stage-B datasets byte-identical.
    write_jsonl(data_root.path(rel("provenance", "charts.jsonl")),
                [{k: v for k, v in to_dict(c).items() if not (k == "in_corpus" and v)} for c in provs])
    write_jsonl(data_root.path(rel("provenance", "mutations.jsonl")),
                [to_dict(m) for m in sorted(mutations, key=lambda m: m.chart_id)])
    write_jsonl(data_root.path(rel("manifests", "public_charts.jsonl")),
                [to_dict(c.to_public()) for c in provs if c.in_corpus])
    write_json(data_root.path(rel("manifests", "splits.json")), {
        "seed": cfg.seed, "ratios": list(cfg.split_ratios), "group_to_split": group_split,
        "split_unit": "lineage_group", "assigned_before_twins": True,
        **({"split_mode": f"family_holdout:{cfg.holdout_family}"} if cfg.holdout_family else {}),
        "caveats": split_weakness(group_split), "holdout_themes": cfg.holdout_themes,
    })
    write_jsonl(data_root.path(rel("questions", "questions.jsonl")), [to_dict(q) for q in questions])
    write_jsonl(data_root.path(rel("questions", "public_questions.jsonl")),
                [to_dict(q.to_public()) for q in questions])
    write_jsonl(data_root.path(rel("questions", "rejected.jsonl")), rejected_q)
    write_jsonl(data_root.path(rel("labels", "pair_labels.jsonl")), [to_dict(x) for x in labels])

    qc = _qc_rows(questions, store, cfg.qc_max_questions)
    write_jsonl(data_root.path(rel("reports", "qc_pairs.jsonl")), qc)
    atomic_write_bytes(data_root.path(rel("reports", "qc_report.md")), _qc_markdown(qc).encode())
    write_jsonl(data_root.path(rel("reports", "render_log.jsonl")), render_log)
    sample = provs[:cfg.contact_sheet_max]
    sheet = contact_sheet([data_root.path(c.image_path).read_bytes() for c in sample],
                          [f"{c.chart_id[:10]} {c.mutation or 'original'}" for c in sample])
    atomic_write_bytes(data_root.path(rel("reports", "contact_sheet.png")), sheet)

    stats = {
        "n_charts": len(provs), "n_questions": len(questions), "n_rejected": len(rejected_q),
        "charts_by_split": dict(Counter(c.split for c in provs)),
        "charts_by_mutation": dict(Counter(c.mutation or "original" for c in provs)),
        "questions_by_split": dict(Counter(q.split for q in questions)),
        "questions_by_operation": dict(Counter(q.operation for q in questions)),
        "rejected_by_reason": dict(Counter(r["reason"] for r in rejected_q)),
        "pair_labels_by_status": dict(Counter(x.label for x in labels)),
        "pair_labels_by_kind_status": dict(Counter(f"{x.pair_kind}|{x.label}" for x in labels)),
        "pair_reasons": dict(Counter(r for x in labels for r in x.reason_codes)),
        "questions_with_traps": sum(1 for q in questions if q.adversarial_chart_ids),
        "questions_with_alternates": sum(1 for q in questions if q.alternate_evidence_sets),
        **({"withheld_charts": sum(1 for c in provs if not c.in_corpus),
            "questions_by_gold_size": dict(Counter(len(q.gold_chart_ids) for q in questions))}
           if any(not c.in_corpus for c in provs) else {}),
        "leakage": leakage,
    }
    write_json(data_root.path(rel("reports", "dataset_stats.json")), stats)

    files = {}
    for path in sorted(ds.rglob("*")):
        if path.is_file() and path != manifest_path and path.name != BUILD_MARKER:
            files[path.relative_to(ds).as_posix()] = sha256_file(path)
    dataset_hash = stable_hash(files)
    write_json(manifest_path, {
        "dataset_rel": dataset_rel, "dataset_hash": dataset_hash, "schema_version": SCHEMA_VERSION,
        "render_version": RENDER_VERSION, "builder_version": BUILDER_VERSION,
        "build_config": to_dict(cfg),
        "source": {"source": source["source"], "snapshot": source.get("snapshot")},
        "created_utc": datetime.now(timezone.utc).isoformat(), "files": files,
    })
    (ds / BUILD_MARKER).unlink()  # the manifest is the completion record from here on
    return {"dataset_rel": dataset_rel, "dataset_hash": dataset_hash, **stats}


def build_or_reuse(data_root: DataRoot, dataset_rel: str, cfg: BuildConfig,
                   overwrite: bool = False, make_families=None, source: dict | None = None,
                   renderer=None) -> dict:
    """Reuse a completed, hash-verified dataset built with the same config and source; otherwise
    build it. ``make_families`` is only called when a build is needed."""
    source = source or FIXTURE_SOURCE
    manifest_path = data_root.path(dataset_rel) / "dataset_manifest.json"
    if overwrite or not manifest_path.exists():
        families = make_families() if make_families else None
        return build_dataset(data_root, dataset_rel, cfg, overwrite, families, source, renderer)
    manifest = verify_dataset(data_root, dataset_rel)
    have = manifest.get("source", FIXTURE_SOURCE)
    if (have["source"], have.get("snapshot")) != (source["source"], source.get("snapshot")):
        raise DatasetExistsError(f"{dataset_rel} was built from {have}, not {source['source']} "
                                 f"snapshot {source.get('snapshot')}; use a new dataset name")
    built_by = manifest.get("builder_version", 1)
    if built_by != BUILDER_VERSION:
        raise DatasetExistsError(f"{dataset_rel} was built by builder v{built_by}, code is "
                                 f"v{BUILDER_VERSION}; build under a new name (or --overwrite a fixture)")
    wanted = json.loads(json.dumps(to_dict(cfg)))  # tuples -> lists, as stored in the manifest
    # Fields added to BuildConfig later take their defaults for older manifests.
    have_cfg = {**json.loads(json.dumps(to_dict(BuildConfig()))), **manifest["build_config"]}
    if have_cfg != wanted:
        raise DatasetExistsError(f"{dataset_rel} was built with a different config; use a new "
                                 "output directory or --overwrite")
    stats = read_json(data_root.path(f"{dataset_rel}/reports/dataset_stats.json"))
    return {"dataset_rel": dataset_rel, "dataset_hash": manifest["dataset_hash"], "reused": True,
            **stats}


@dataclass
class Dataset:
    dataset_rel: str
    dataset_hash: str
    store: ProvenanceStore
    questions: list[QuestionRecord]

    def public_questions(self, split: str | None = None) -> list[PublicQuestion]:
        return [q.to_public() for q in self.questions if split is None or q.split == split]

    def questions_by_id(self) -> dict[str, QuestionRecord]:
        return {q.question_id: q for q in self.questions}


def verify_dataset(data_root: DataRoot, dataset_rel: str) -> dict:
    """Recompute every file hash; raise IntegrityError on any mismatch or missing file."""
    ds = data_root.path(dataset_rel)
    manifest = read_json(ds / "dataset_manifest.json")
    bad = []
    for relpath, digest in manifest["files"].items():
        p = ds / relpath
        if not p.exists():
            bad.append(f"missing {relpath}")
        elif sha256_file(p) != digest:
            bad.append(f"hash mismatch {relpath}")
    if stable_hash(manifest["files"]) != manifest["dataset_hash"]:
        bad.append("dataset_hash does not match file list")
    if bad:
        raise IntegrityError(f"{dataset_rel}: " + "; ".join(bad[:10]))
    return manifest


def load_dataset(data_root: DataRoot, dataset_rel: str, verify: bool = True) -> Dataset:
    manifest = verify_dataset(data_root, dataset_rel) if verify else read_json(
        data_root.path(dataset_rel) / "dataset_manifest.json")
    store = ProvenanceStore.load(data_root, f"{dataset_rel}/provenance/charts.jsonl")
    questions = [from_dict(QuestionRecord, r)
                 for r in read_jsonl(data_root.path(f"{dataset_rel}/questions/questions.jsonl"))]
    return Dataset(dataset_rel, manifest["dataset_hash"], store, questions)

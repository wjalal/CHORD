# Implementation status

_Last updated: 2026-10-22, iteration 1 (Phase 0 plus the offline-fixture part of Phase 1)._

## Status: fixture pipeline ran once on sg023 (builder v1); pytest result not yet reported

The user ran these manually; the results were read from the artifacts on disk.

- **`smoke --offline --seed 42`:** passed all 7 checks. Observed runtime was 0.0028 h (about 10 s) on host sg023,
  CPU only.
- **`render ... --limit 100`:** built `chartlake_lite_fixture_v0` with 100 charts and 141 questions (3 rejected as
  ties or rounding-sensitive). Splits are 66/17/17 charts, and the leakage check passed.
- **Not yet known:** the `pytest -q` outcome hasn't been reported.

A review of these outputs found that **builder v1 pair labels referenced charts from other splits**: other replicates
of the same template, mislabelled `within_lineage`. Builder v2 fixes this and `check_leakage` now covers labels and
alternate evidence sets. Both v1 datasets stay on disk unchanged but are no longer reused. The fixture config now
builds `chartlake_lite_fixture_v1`.

## Implemented (untested)

| Area | Files | Behaviour |
|---|---|---|
| Storage | `chord/storage.py` | Mandatory per-node data root, layout marker, repo symlinks (`data`, `runs`, `cache`), safe relinking, `HF_HOME`/`MPLCONFIGDIR` under the data root |
| Core | `hashing.py`, `io.py`, `seed.py`, `config.py`, `schemas.py`, `provenance.py` | Stable content hashes, atomic writes, hash-derived seeds, versioned private/public schemas, `HiddenProvenanceError`, `PublicCorpus`, foreign-key checks |
| Units | `chord/data/units.py`, `normalize.py` | Unit dimensions (percent↔fraction and year↔month convertible; per-capita vs absolute not), measure registry, normalized long-form schema and validator, aggregate filtering by `entity_type` |
| Fixture | `chord/data/fixture.py` | 3 templates (life expectancy, enrollment percent/fraction, health spending per capita), fictional entities, aggregate rows, auxiliary series |
| Twins | `chord/data/twins.py` | time_slice, entity_drop, index_normalize, unit_convert, measure_swap (definition or per-capita→total), log_display, chart_type_variant |
| Renderer | `chord/data/renderer.py` | Agg/OO Matplotlib, 5 themes (`soft` held out), fonts, palettes, legend placement, tick formats, log axis, grouped bars, legibility rejection sampling, contact sheet |
| Splits | `chord/data/split.py` | Lineage-group 70/15/15, assigned before twins; leakage checks on lineage, image hash and source series |
| Programs | `chord/programs/{taxonomy,execute,oracle,questions}.py` | 3 operations, text-only parser, executor (argmax/argmin/scalar diff or ratio, compare, relative-change trend), `validate_alignment` from rows, `judge_evidence_set`, question factory with tie/rounding/single-chart/round-trip rejection, alternate evidence sets, per-question twin classification, pair labels |
| Dataset | `chord/data/build.py` | Immutable dataset version with SHA-256 manifest, QC pair report with values and reasons, stats, verification and loading. A `BUILD_IN_PROGRESS.json` marker lets a later run safely clear its own crashed builds. Smoke reuses a verified dataset with an identical config |
| Retrieval | `chord/retrieval/{base,bm25}.py` | `Retriever` interface, random baseline, BM25 over visible title and caption |
| Selection | `chord/selection/{pair_search,oracle_selector}.py` | Exact pair enumeration over top-K, score decomposition, abstention, pool-subset guarantee, oracle scorer (upper bound), random-edge control |
| Evaluation | `chord/evaluation/{metrics,uncertainty,evaluate}.py` | Per-question rows, recall@K, perfect gold-set recall, set P/R/F1, strict composable success via the oracle, twin confusion, candidate ceiling including alternates, failure taxonomy, lineage-group bootstrap, paired differences |
| Cluster | `chord/cluster/{budget,checkpoint,handoff,manifest}.py` | 16 h ledger (14 h warning, no implicit reset, verified renewal only), `ShardedRunner` resume, checkpoint policy, SIGTERM flag, handoff manifest and verification, run.json/resources.jsonl |
| World Bank (untested) | `chord/data/{sources,worldbank}.py`, `configs/data/chartlake_lite_wdi.yaml` | Pinned snapshot fetch (retries, timeouts, SHA-256 sidecars, never re-downloads), offline parse, aggregates excluded via the API's region metadata, units read from indicator names, disjoint country groups as lineages (an **entity holdout**, not a domain holdout), total life expectancy as a real definition-mismatch twin, `sources.json` with license and attribution |
| Question factory scaling (builder 3, untested) | `chord/programs/{oracle,questions}.py` | The first WDI render (360 charts, about 96 s on sg023) stalled in question generation, which was enumerating about 51k pairs per question. Enumeration now covers only charts whose rows cover the required points (exact) plus the question's own lineage. Wrong-entity negatives are sampled, up to 6 per question |
| Phase 2: frozen SigLIP2 (untested on GPU) | `chord/retrieval/{siglip2,embed}.py`, `chord/jobs.py`, `chord/evaluation/run.py`, `scripts/slurm_encode.sh` | `encode`: official processor, L2-normalized pooled FP16 embeddings, resolved commit hash recorded, SIGTERM-safe resumable shards, per-shard images/s, peak GPU memory, run.json/resources.jsonl/metrics.json/handoff.md, `--dry-run` plan with ledger check. Exact cosine `CachedEmbeddingRetriever` checks corpus/index hashes. `evaluate`: BM25, SigLIP2 or random retrieval × {top-2, MMR, random edges, oracle upper bound}, per split, with paired group-bootstrap Δ vs top-2. Environment observed: sg045, A100-SXM4-80GB (31.7 GB already in use), Slurm partition `public`, torch 2.12.1, transformers 5.12.1 |
| Diversity baseline (smoke: strict 0.353, twin confusion 0.647) | `chord/selection/diversity.py` | MMR over visible text, with identical images treated as fully redundant. Runs in smoke as `B1m_bm25_mmr_top2`. λ = 0.5 is untuned (tune on dev only) |
| CLI | `chord/cli.py`, `chord/smoke.py` | `storage`, `smoke --offline`, `render --config --limit`, `verify-dataset`, `budget {report,check,record,renew}` |
| Tests | `tests/test_*.py` | storage, normalize, renderer, twins/alignment, programs, splits, public-feature policy, metrics, selector, bootstrap, checkpoint, budget, handoff, end-to-end smoke and determinism |

## How to validate (run manually)

Node Python is 3.10.20 (reported by the user). The code avoids 3.11+ features; a source scan found no 3.11-only
stdlib use and no 3.12-only f-string syntax.

```bash
bash scripts/prepare_environment.sh /scratch/wjalal/chord python3
source /scratch/wjalal/chord/envs/chord/bin/activate
python -m pytest -q
python -m chord.cli smoke --offline --seed 42 --output-dir runs/fixture --data-root /scratch/wjalal/chord
python -m chord.cli render --config configs/data/chartlake_lite_fixture.yaml --limit 100 --data-root /scratch/wjalal/chord
```

Record here: the pytest summary line, the smoke check lines, `dataset_hash` values, and the number of charts and
questions.

## Artifact hashes

| Dataset (builder) | dataset_hash | Charts | Questions | Status |
|---|---|---:|---:|---|
| `runs/fixture/dataset` (v1) | `06dd052800aeb878c3aa81dbd04edbb2f5d112d6fa33af50d3a93b6b0e561abc` | 25 | 34 | superseded (cross-split labels) |
| **`data/datasets/chartlake_lite_wdi_v0` (v3)**: real World Bank WDI snapshot `wdi_2026-10-22`, 40 disjoint country groups, built in about 150 s on sg045 (CPU) | `230a918c6516c12c280a0420b7c65e29e49383ad480b86c422988e7dc4b74cb5` | 360 | 446 | **current**: 311/69/66 questions, 34 rejected as ties, leakage pass |
| `data/datasets/chartlake_lite_fixture_v0` (v1) | `d0482b9592a329a0a3a3483a374bec9cbc09215dd13060eaf251cd04c6e74b16` | 100 | 141 | superseded (cross-split labels) |

## Round 3 (2026-10-23, autonomous on sg045): OWID publisher holdout, DePlot QA, Stage A fine-tuning, Stage B bridges

Details are in `reports/preliminary.md`. All numbers below are test-split, measured.

- **OWID adapter** (`data/owid.py`, `fetch-owid`, snapshot `owid_2026-10-23`). It holds UNDP schooling and WHO
  cardiovascular mortality; two non-redistributable (HTTP 403) charts are excluded.
  - Train on World Bank only, test on OWID (n=756): top-2 0.372, frozen learned **0.610**, oracle 0.996.
  - OCR-text features *hurt* here (0.498) because the vocabulary shifts.
- **Multi-publisher training** (configs `*_publisher_holdout_{cvd,schooling}`). Adding the other OWID family to
  training: CVD 0.579 → **0.726**, schooling 0.630 → **0.878**.
- **Stage A fine-tuning** (`compatibility/finetune.py`, `finetune-pair`). Trains the last 4 SigLIP2 layers jointly
  with the pair head.
  - OWID holdout: frozen 0.610 → **0.781 ± 0.057** (3 seeds).
  - Multi-publisher, 3 seeds each (run on sg030 as sislam76): CVD 0.726 → **0.830 ± 0.084**; schooling
    0.878 → **0.994 ± 0.004** (oracle 1.000). One seed per family under-trains (pair AUPRC about 0.73–0.77).
  - Each run takes about 30 min and peaks at 34–48 GB. Don't run two concurrently: one OOM was observed.
- **DePlot derender-then-execute QA** (`retrieval/derender.py`, `evaluation/table_reader.py`, `derender`,
  `table-qa`). Answer accuracy finally tracks evidence validity:
  - top-2 0.09 vs learned 0.39–0.44 (in-family);
  - top-2 0.21 vs learned 0.31 (OWID).
  - Extraction error (p90 14–26%) caps accuracy at about 0.45.
- **Stage B bridges** (`twins.bridge_template`, `oracle.validate_evidence_set`, `selection/set_search.py`,
  `compatibility/set_model.py`, `train-set`, `evaluate-sets [--expand]`). There are 351 three-chart questions.
  - Hybrid (pair model + set transformer) at k = 20: **0.709** overall vs 0.655 for best-pair. On 3-chart questions
    it scores **0.21**, against 0.00 for every pairwise method and 0.43–0.49 for the oracle.
  - Neighbour expansion raises the oracle but not the learned model.
  - **v3, entity-coverage features** (`EntityCoverage`, `train-set --coverage-ocr`; question-entity coverage from
    chart OCR, plus role cues). On 3-chart questions the set model reaches **0.415** (oracle 0.434); overall
    **0.762 ± 0.005** vs 0.709. Retrieval is now the limit.
- **Bugs found and fixed this round:**
  - withheld charts leaked into pair labels via sampled topical negatives (caught by a new test);
  - non-minimal valid sets were preferred by the set oracle (minimality is now explicit);
  - the set model trained unstably (lr / clip fix).
- **Tests:** 128 CPU tests pass.

## WDI v1 (3 indicator families, 1,080 charts, 1,356 questions): measured 2026-10-23

- **Datasets:** `chartlake_lite_wdi_v1` (mixed lineage split) and `chartlake_lite_wdi_v1_holdout_unemployment`
  (source-family holdout). They share the same charts. Snapshot `wdi_2026-10-23`. Pipeline:
  `scripts/pipeline_wdi_v1.sh`, about 62 min on one A100.
- **Test strict success**, BM25+OCR pools:

  | Split | Independent top-2 | Learned so400m/512 + OCR (3 seeds) | Oracle |
  |---|---:|---:|---:|
  | Mixed | 0.248 | 0.903 ± 0.026 | 0.956 |
  | **Family holdout (n=455, 40 groups)** | 0.178 | **0.886 ± 0.006** | 0.943 |

  On the holdout, Δ vs top-2 has a smallest per-seed 95% CI lower bound of **+0.62**. Ablation D falls to the top-2
  level.
- **Reader QA (Qwen2.5-VL-3B and 7B): uninformative.** Both readers are near chance even with gold evidence (0.46 /
  0.48) and insensitive to evidence validity. This is reported as a reader bottleneck.
- **New modules:** `evaluation/reader.py` and command `reader-qa`; `split.assign_family_holdout`;
  `BuildConfig.holdout_family` and `style_holdout_split`; multi-family `worldbank.py`; `scripts/make_figures.py`
  (3 figures).

## Phase 3–4 status (2026-10-23, autonomous run on sg045)

The full write-up is in `reports/preliminary.md`, with figures in `reports/figures/`, rebuilt by
`scripts/make_figures.py`.

- **Test result** (n=66, 6 groups, BM25+OCR pools, B=2), measured:

  | Method | Strict success |
  |---|---:|
  | Independent top-2 | 0.288 |
  | Learned so400m/512 + OCR text (3 seeds) | **0.924 ± 0.040** |
  | Oracle (upper bound) | 1.000 |
  | Ablation D, no twin negatives | 0.429 |

- **Adversarial load:** top-2 drops from 0.80 to 0.29 as twin density goes 0 → 1, while the learned model stays at
  0.83–0.97.
- **New modules:** `compatibility/{labels,model,train,predict}.py`, `retrieval/{diagnostics,ocr_optional}.py`,
  `evaluation/run.py`; commands `train-pair`, `ocr`, `encode-ocr-text`, `diagnose-encoder`, and
  `evaluate --pair-model/--twin-density`.
- **Tests:** 115 CPU tests pass, plus the opt-in real-SigLIP2 GPU test.
- **Bugs found and fixed during the run:**
  - ablation D initially leaked twins back in as `within_lineage` negatives; strict `--exclude-twin-negatives` was
    added;
  - the OCR cache and pair-scorer index were verified against the reduced corpus in density sweeps.

## Measured: WDI v0, B=2, K=20 (dev n=69, test n=66; 6 lineage groups each, so CIs are unreliable)

- **Encode:** `runs/encode_siglip2_wdi_v0` on sg045 (A100-80GB, Slurm job 66372811). 360 images in 17.2 s
  (about 21 img/s), peak GPU memory 1.05 GB, 0.036 h wall. Model revision `3f9f96cb90da5dbc758b01813f2f6f1aee24c1ab`.

| Retriever | Method | Dev strict | Test strict | Valid set in pool (dev / test) |
|---|---|---:|---:|---:|
| BM25 visible text | top-2 | 0.246 | 0.242 | 0.986 / 0.591 |
| BM25 | MMR | 0.319 | 0.424 | |
| BM25 | random edges | 0.246 | 0.303 | |
| BM25 | oracle compatibility (upper bound) | 0.986 | 0.591 | |
| SigLIP2 frozen, pixels | all | 0.000 | 0.000 | 0.000 / 0.000 |

- **SigLIP2 is at chance:** gold recall@10 is 0.043 on dev and 0.000 on test, against 10/360 ≈ 0.028 for random.
  The likely cause is that country names in legends are unreadable at 256 px. A diagnostic is needed to rule out a
  bug.
- **BM25 test candidate failures:** 27/66, because entity names appear only in captions (about 50% of charts have
  one).

## Measured smoke results: builder v1, 25 charts, 34 questions, 3 lineage groups, K=20, B=2

These numbers validate the pipeline only, not the hypothesis.

| Method | Strict composable success | Twin confusion | Main failure |
|---|---:|---:|---|
| B0 random top-2 | 0.000 | 0.294 | irrelevant chart (24) |
| B1 BM25 independent top-2 | 0.000 | 0.294 | redundant same measure (24) |
| B1r BM25 + random edges | 0.294 | 0.412 | invalid twin (14) |
| B5 BM25 + oracle compatibility (upper bound) | 1.000 | 0.000 | none |

**Caveat: B1 is degenerate on this fixture.** Near-identical visible titles make BM25's top-2 two variants of the
*same* measure, so even random edges beat it. A learned scorer measured only against B1 would be compared with a
straw man. Before any Phase 4 claim, add a non-learned diversity baseline (MMR over visible text, or "best chart per
requested measure term") and report learned compatibility against B1r and that baseline, not just B1.

## PROMPT.md §14 tests not yet present

- GPU-marked tests: wait for SigLIP2 encoding and pair-model training.
- Pair-training resume test (`test_checkpoint_resume` for an optimizer): waits for Phase 3. Shard resume is covered.

## Next concrete tasks

1. **Gate 0/1 check:** run the commands above and fix anything that fails.
2. **Phase 1b, World Bank adapter:** add `chord/data/worldbank.py`. It needs pagination, `--offline` cache, retries and
   timeouts, ISO3 mapping, and aggregate exclusion via the `/country` metadata `region.id == "NA"`. It also records
   URL, access date and license. Add `test_worldbank_parsing` on a saved JSON fixture, then a `source: world_bank`
   build path in `build.py` for `SP.DYN.LE00.FE.IN` and `SP.DYN.LE00.MA.IN`.
3. **Phase 2 prep (CPU first):** add `chord/retrieval/siglip2.py`. It covers the official processor, bounded batches
   via `ShardedRunner`, and FP16 pooled embeddings with IDs and hashes. Add a `--dry-run` resource plan and
   `scripts/slurm_encode.sh`. Profile on 200 charts before using any A100 slot.
4. **Phase 3:** add `chord/compatibility/` (label builder from `labels/pair_labels.jsonl` plus cross-lineage easy
   negatives, MLP on `[a, b, |a-b|, a*b, q, op]`, checkpoint and resume, calibration on dev).

## Known risks and blockers

- **Unverified environment:** the Python version, A100 memory (40 vs 80 GB), scheduler, network and the scratch
  purge policy on this node are all unchecked.
- **Too few groups for real statistics:** the fixture has 3 lineage groups (1 per split), and 12 at most. Intervals
  are flagged as unreliable, so nothing here supports a domain-generalization claim.
- **Shortcut risk in BM25:** visible titles and captions differ between originals and twins (year range,
  "index = 100", units), so BM25 may partly exploit them. That is legitimate visible text, but image-only and
  visible-text settings must be reported separately.
- **Label imbalance:** the v0 labels were about 70:1 invalid to valid, mostly wrong-entity topical pairs. Phase 3
  needs an operation- and kind-balanced sampler. Report the counts by `pair_kind` in the dataset card.
- **Single-chart IDs:** each chart shows one measure. Multi-measure charts would need the single-chart-sufficiency
  check, which exists, plus renderer support.
- **Monthly data:** monthly series are not executable yet. They are labelled `ambiguous`, which is acceptable for now
  but is a taxonomy gap.

## Round 4 (2026-10-23/24, autonomous on sg030 as sislam76): multi-publisher Stage A seeds, Stage B coverage, retrieval

Details are in `reports/preliminary.md`. All numbers are test split, 3 seeds unless noted.

- **Multi-publisher Stage A fine-tunes:**
  - CVD held out: **0.830 ± 0.084**.
  - Schooling held out: **0.994 ± 0.004**.
  - One seed per family under-trains.
- **Set model v3 with entity coverage** (`EntityCoverage`, `train-set --coverage-ocr`). Per-chart coverage of the
  question's entity mentions comes from chart OCR, plus role cues. v1 bridge, k = 20: 3-chart 0.208 → **0.415**
  (oracle 0.434), overall 0.709 → 0.762.
  - Deeper BM25 pools: k = 30 → 0.785 / 3-chart 0.541; k = 40 → **0.809 / 0.635** (oracle 0.922 / 0.774).
  - Image-neighbour expansion now helps too (0.774 / 0.472).
  - **Pool-aware negatives** (`train-set --pool-sets 30`, `label_pool_sets`) are oracle-labelled gold-swap and
    random subsets from each training question's BM25+OCR top-40 pool. At k = 40 the set model reaches
    **0.832 ± 0.008 / 3-chart 0.673 ± 0.011** (v3 without them: 0.809 / 0.635).
    On v2 they help more: k = 40 gives 0.768 → **0.817 ± 0.011** (3-chart 0.604 → 0.631). At v1 k = 50 the
    set model reaches **0.843 / 0.717** (oracle 0.942 / 0.849).
- **v2 bridge dataset** (`chartlake_lite_wdi_v2_bridge`, 196 lineages, 1.6× v1). Coverage lifts the set model from
  0.577 to 0.721 at k = 20. It reaches 0.744 / 3-chart 0.521 at k = 30, and 0.768 / 0.604 at k = 40 (oracle
  0.916 / 0.718).
- **Answer-level Stage B** (derender-then-execute with same-role unions; `table-qa` now reports a 2-/3-chart
  breakdown). Results below are v1 k = 40 after the parser fix.
  - DePlot: learned 0.511 (3-chart **0.553**) vs oracle 0.563 (0.566) vs top-2 0.141 (0.019) vs gold 0.617.
  - New Qwen2.5-VL-7B table extractor (`derender --kind vlm_table`, `VLMTableTranscriber`, DePlot's linearized
    format): learned **0.542** (3-chart 0.566) vs oracle 0.583 vs gold **0.718**.
  - Pool-trained selections answer no better than v3 (paired Δ ≈ −0.01, CI includes 0).
- **Negative results:**
  - Retrieval-side SigLIP2 contrastive training (`train-retriever`, `retrieval/train_dense.py`, RRF /
    `--dense-extra` pools): test ceiling stays at 0.058, and deeper BM25 beats BM25 + dense at equal pool size.
  - Per-entity query decomposition (`--retriever bm25_decomp`).
  - Stage A fine-tuned embeddings for the set model.
- **Bugs fixed:**
  - Resuming a pair or set model on GPU crashed (the CPU RNG state was moved by `map_location`); a CUDA regression
    test was added.
  - Entity removal in decomposition was substring-based (now span-based).
  - The `table-qa` baseline lookup didn't match the `evaluate-sets` method names.
  - `parse_deplot` took DePlot's occasional lone "Year" line as the header and dropped the whole table. It also
    mishandled outer pipes. Fixing it raised every answer-level number (gold 0.485 → 0.617), and all `table-qa`
    runs were redone.
- **Speed:** the oracle memoises role fits per store (about 2× faster), and the learned set scorer memoises across
  the β sweep.
- **Operations:**
  - Every background job runs in tmux session `claude`, with queue scripts and logs in `runs/logs/`.
  - 136 tests pass.


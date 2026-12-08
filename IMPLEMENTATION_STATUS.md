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

The ordered plan, its status and the stop rules are in `NEXT_NODE_PLAN.md`. The original Gate 0/1 and
Phase 1b–3 items listed here are all done (see Rounds 1–5).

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
    random subsets from each training question's BM25+OCR top-40 pool. *Superseded:* the Round 4 numbers
    (0.832 v1, 0.817 v2) were inflated by test-split charts in the training pools. For the clean re-run see Round 5.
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


## Round 5 (2026-10-24, sg008 as sachinde): faster Stage B evaluation, reader analysis

Plan: `NEXT_NODE_PLAN.md`. Env: `/home/sachinde/.conda/envs/chord` (3.10.22, torch 2.12.1+cu130, transformers 5.12.1).

- **Faster evaluation, identical results.**
  - `evaluate-sets --workers N` forks the CPU-only oracle over questions (`select_sets_parallel`), before any model
    touches the GPU.
  - `SetFeaturizer.batch_one_question` vectorises the learned set scorer: per-chart features are built once per
    question and then gathered.
  - v1 bridge k = 40 with 3 set models: 42 min → **7 min**. All 6 methods × 206 test selections are identical to
    the serial run, latency aside (`runs/evalsets_covpool_bridge_k40_par{,2}`).
  - New tests: parallel vs serial oracle, and vectorised vs per-set featurizer.
- **`train-set --pool-k`** exposes the pool depth for `--pool-sets` (previously fixed at 40).
- **Reader analysis.**
  - `scripts/diagnose_extraction.py` measures per-chart extraction quality against the true tables.
  - `derender-merge` / `merge_tables` is a cell-wise DePlot + VLM reader ensemble; it gives +0.03 on v1 and ±0 on
    v2.
  - Upper bound for readability-aware selection: +0.02, so that plan item was dropped.
  - Findings are in `reports/preliminary.md`, under "Where the remaining answer gap comes from".
- **Pool depth.**
  - **Split-hygiene bug fixed.** `label_pool_sets` drew training pools from the whole public corpus: 25% of v1
    pool sets held test-split charts (always as negatives). Pools are now the top `pool_k` charts *of the
    question's split* (`*_insplit` caches); `test_pool_sets_never_use_charts_from_another_split`. Every
    pool-trained model was retrained, and the old runs were moved to `*_xsplitneg`.
  - Clean results, test, 3 seeds:

    | | All | 3-chart | Before (contaminated) |
    |---|---|---|---|
    | v1 k = 40 | 0.814 ± 0.030 | 0.660 | 0.832 / 0.673 |
    | v1 k = 50 | 0.828 ± 0.030 | 0.711 | 0.843 / 0.717 |
    | v2 k = 40 | 0.798 ± 0.015 | 0.596 | 0.817 / 0.631 |
    | v2 k = 50 | 0.802 | 0.616 | 0.818 / 0.635 |

    v3 without pool negatives: v1 0.809 / 0.635, v2 0.768 / 0.604 (k = 40); v1 0.817 / 0.667, v2 0.764 / 0.604
    (k = 50). Negatives from top-50 pools (`--pool-k 50`) don't help on v1 (k = 50 0.803) but match or beat
    top-40 on v2 (k = 50 0.806).
  - Deeper pools (after the retrieval-depth fix below), test, 3 seeds, strict / 3-chart:

    | | top-40-trained | top-50-trained | Oracle |
    |---|---|---|---|
    | v1 k = 60 | 0.822 / 0.698 | 0.803 / 0.648 | 0.942 / 0.849 |
    | v1 k = 80 | 0.828 / 0.736 | 0.809 / 0.635 | 0.951 / 0.887 |
    | v1 k = 100 | 0.824 / 0.736 | (OOM-killed) | 0.951 / 0.887 |
    | v2 k = 60 | 0.806 / 0.631 | 0.813 / 0.647 | 0.937 / 0.800 |
    | v2 k = 80 | 0.821 / 0.694 | 0.835 ± 0.006 / 0.722 | 0.961 / 0.894 |
    | v2 k = 100 | 0.835 / 0.682 (s42/s43; s44 OOM-killed) | **0.841 ± 0.016 / 0.714** | 0.964 / 0.906 |

    v1 is flat overall from k = 50 (the 3-chart moves are within seed noise). At k = 100 neither dataset's 3-chart
    rate gains 0.01, so the stop rule ends the depth sweep: v1 plateaus at about 0.83 (k ≥ 50), v2 at about 0.84
    (k ≥ 80). The oracle flattens at k = 100 too. Runs: `runs/evalsets_covpool{,50}_bridge{,2}_k100`.
    Two of the four parallel k = 100 lanes were OOM-killed by the job's 80 GB memory cgroup (up to 40 GB per process).
  - Answer level is unchanged: v1 k = 40 VLM 0.544 vs v3 0.542; v2 0.576 vs 0.558.
  - Answer level at k = 80 (VLM reader): v1 0.549 / 0.553 (oracle 0.607, gold 0.718), flat vs k = 50; v2
    0.599 / 0.595 (oracle 0.623, gold 0.728), +0.02 over k = 40. DePlot rows are in the report.
- **OWID bridge (Stage B on a held-out publisher).** New config `chartlake_lite_publisher_holdout_owid_bridge`.
  - First run: learned ≈ top-2 (0.28), with no 3-chart sets. The role flags matched only "female"/"male", but OWID
    titles say "women"/"men", so P(valid) was ≈ 0.
  - Fix: role-lexicon synonyms (`_ROLE`). Test-informed, but WDI features are byte-identical, checked on all
    OCR runs.
  - Clean, k = 40, World Bank-only training: pool-trained **0.857 ± 0.013 / 3-chart 0.715** and v3 0.833 / 0.653
    (oracle 0.931 / 0.856). Answers (VLM): 0.584 vs oracle 0.603 vs gold 0.667.
- **Reader variants** (`derender --table-prompt precise`, `--image-scale 2`): readability 0.50 / 0.48 vs 0.49.
  This is a negative result.
- **Qwen2.5-VL-32B table reader** (`derender --kind vlm_table --model-id Qwen/Qwen2.5-VL-32B-Instruct`; license
  entry added in `ocr_optional.LICENSES`). v2: readability 0.52 vs 0.51 (7B), answers on the k = 80 selections
  0.56 vs 0.60 (7B), gold 0.689 vs 0.728. v1: readability 0.50 vs 0.49, answers 0.54–0.56 vs 0.55 (7B), gold
  0.665 vs 0.718. Negative result: reader scale doesn't raise value precision.
  - **Bug fixed:** `evaluate-sets` (and `evaluate`) retrieved only `max(KS)` = 50 candidates. Any `--k` above 50
    therefore silently evaluated a 50-chart pool: the first k = 60 / 80 runs were byte-identical to k = 50 and
    were moved to `*_capped50_INVALID`. Retrieval depth is now `max(max(KS), k)`. No earlier reported number used
    k > 50.
- **Figures.** `scripts/make_figures.py` now draws per-family pool-depth curves for v1 and v2 (v3, pool negatives
  from top-40 pools, pool negatives from top-50 pools), plus an answer-level bar figure (top-2 / learned / oracle /
  gold × DePlot / VLM).


## Round 6 (2026-10-25, sg016 as mdalwai): strong baselines

Plan: `NEXT_NODE_PLAN.md` §2. Env: `/home/mdalwai/.conda/envs/chord` (3.10.22, torch 2.12.1+cu130, transformers
5.12.1, torchvision 0.27.1), built by `runs/logs/q_E0_env_mdalwai.sh` and `q_E1_torchvision.sh`.

- **Node setup.**
  - The repo came from git `fc2f677`, which carries the Round 5 working tree.
  - `runs/logs/q_common_clean.sh` now derives the env, `--owner` and the repo dir from `$USER`.
  - `link_repo` no longer fails when two CLI processes create the repo symlinks at once (a fresh clone hit this);
    test `test_concurrent_link_creation_is_not_an_error`.
  - The Qwen2.5-VL processor needs torchvision, which the first env build lacked.
- **Derender-then-join baseline** (`chord/selection/derender_join.py`, `--derender-join` on `evaluate` and
  `evaluate-sets`).
  - A public schema matcher over OCR titles and derendered tables; tests in `tests/test_derender_join.py`.
  - Stage A test, 7B tables: WDI v1 1.000, unemployment holdout 0.998, OWID 0.999. With DePlot tables: 0.976 /
    0.985 / 0.993. Learned so400m(+OCR): 0.903 / 0.886–0.892 / 0.610.
  - Stage B test, 7B tables: v1 bridge k = 50 0.922 / 3-chart 0.811 (learned 0.828 / 0.711, oracle 0.942 / 0.849);
    OWID bridge k = 40 0.894 / 0.747 (learned 0.857 / 0.715); v2 bridge k = 80 0.946 / 0.859 (learned 0.835 / 0.722,
    oracle 0.961 / 0.894). With DePlot tables: 0.825 / 0.623, 0.851 / 0.655 and 0.859 / 0.682.
    32B tables are identical to 7B on v1.
  - Against the oracle on every Stage A test-pool pair: precision 1.000, and recall 0.81–1.00 depending on the
    reader.
  - Failure modes, OWID bridge (7B tables), 28 oracle-solvable misses:
    - 22: the 3B OCR transcript of a dark-themed schooling chart omits the role word that its title shows.
    - 3: OCR merges the unit into the title line, so the measure-word check rejects a valid chart.
    - 3: other causes.
    - Gallery panels `08` and `09` show the first two (`scripts/failure_gallery.py`).
  - Two rules were fixed during development:
    - Role words are read from the OCR title line only, because the legend entry "Isle of Man" made "total" charts
      male. This was found on WDI v1 test pools.
    - Indexed series may not be unioned with others. This changed no selection: there were 0 such selections in
      `evalsets_djoin_bridge_k50`.
- **LLM listwise reranker** (`chord/selection/llm_rerank.py`, `llm-select`; tests in `tests/test_llm_rerank.py`).
  - Qwen2.5-VL as a text LLM over the candidates' OCR.
  - v1 (numbers only), 7B: Stage A 0.398 / 0.365 / 0.234 (WDI v1 / holdout / OWID); Stage B 0.320 / 0.299 /
    0.228 (v1 / v2 / OWID bridge), with almost no 3-chart sets.
  - v2 (reason, then an "Answer:" line) needed a 1024-token budget. At 384, 54 / 206 replies were truncated
    (`llm7b_v2_wdi_v1_k20_maxtok384_INVALID`, strict 0.650 despite that).
  - 32B v1 is invalid: it reasoned despite "numbers only" and was cut off at 24 tokens.
  - v2 (1024 tokens), 7B: Stage A 0.728 / 0.730 / 0.655; Stage B 0.515 / 0.503 / 0.476 (v1 / v2 / OWID bridge),
    3-chart ≤ 0.038. Fallback replies: 10 / 31 / 43 and 45 / 96 / 209; long lists exhaust the budget.
  - v2, 32B: Stage A 0.927 / 0.914 / 0.886, above the learned pair model on all three (no training needed).
    Stage B v1 bridge 0.709 / 2-chart 0.882 / 3-chart 0.208, against the learned set model's 0.828 / 0.711.
    OWID bridge (`runs/llm32b_v2_pubbridge_k40`, finished just before sg016 ended): 0.649 / 2-chart 0.818 /
    3-chart 0.160, 80 / 756 fallback replies, against the learned set model's 0.857 / 0.715. v2 bridge (`runs/llm32b_v2_bridge2_k80`,
    sg033): 0.680 / 2-chart 0.876 / 3-chart 0.106, 43 / 334 fallback replies, against 0.835 / 0.722.
- **Reproduction.** `scripts/report_tables.py` rebuilds the Stage A / Stage B tables from pinned run dirs.
  `scripts/reproduce_preliminary.sh` runs it together with `make_figures.py` (the Phase 4 gate, `PROMPT.md` §13).
- **Known issue, not fixed.** `table_reader.chart_role` reads role words from the whole OCR text, so a "total" chart
  whose legend lists Isle of Man is read as male. It only affects answers on sets that are already invalid, so the
  reported answer-level numbers for valid evidence are unaffected.
- **Interpretation.** On clean synthetic renderings with template questions, explicit extraction recovers the
  compatibility signal completely. See the report section "Strong baselines" and `NEXT_NODE_PLAN.md` for what
  follows.
- **Positioning (user decision, end of sg016): method paper.** The next step is test tracks that break the
  join's assumptions (paraphrased questions, degraded titles, unseen twin families, then real charts). The plan
  is in `NEXT_NODE_PLAN.md` §2.

## Round 7 (2026-10-26, sg031 as wjalal): track T1, the parsed join, positioning, T4a

- **Code.**
  - `chord/data/paraphrase.py` and the `paraphrase` command build derived `*_para` datasets: the same charts,
    programs and ids, with Phi-4 rewriting the dev/test question text. Each rewrite passes mechanical checks and a
    Phi-4 equivalence judge.
  - `encode-queries` plus `--query-run` give the learned models vectors for new question text.
  - `--pool-dataset` is a retrieval-controlled diagnostic: candidate pools come from the paired dataset's text.
  - `chord/selection/question_parse.py` plus `join-parse` / `--join-parse`: Qwen2.5-VL-7B parses the measure,
    years and change / no change for the join (`_llmparse`).
  - `chord/data/owid_grapher.py` plus `fetch-owid-grapher` (track T4a) take OWID's own chart exports as images:
    `build_dataset(renderer=...)`, and `holdout_train_ratio` for a small in-domain train split.
  - `scripts/paraphrase_sheet.py`.
  - VLM-schema join (the "automatic adaptation" extraction baseline):
    - `derender --kind vlm_schema` has a 7B VLM read each chart's group, absolute / relative, measure and years
      (`VLMSchemaTranscriber`, `parse_schema`);
    - `join-parse --measures-from` links questions to the VLM's measure names;
    - `--join-vlm-schema` / `--join-vlm-parse` on `evaluate` / `evaluate-sets` (suffix `_vlmschema`).
  - Training options `--exclude-lineage-prefix` (zero-shot controls) and `--keep-lineages N` (few-shot curves). Post-hoc join rule `--join-posthoc-rel`
    ("Change in" / "+N%" marks a relative series), reported as post hoc.
  - Tests: 172 passed, 2 skipped (`tests/test_owid_grapher.py`, `tests/test_paraphrase.py`, and new cases in
    `tests/test_derender_join.py`).
- **T1 results** (report, "Track T1").
  - The rule join collapses on paraphrases: WDI Stage A 1.000 → 0.359, OWID 0.999 → 0.393, v1 bridge 0.922 →
    0.354.
  - The 7B-parsed join returns to the pool ceiling: 0.709 / 0.714, 0.996 / 0.996, and 0.718 / 0.733.
  - The learned models degrade less (OWID image-only pair 0.610 → 0.585; OWID bridge set 0.857 → 0.790) but stay
    below the parsed join.
  - BM25 loses the valid set for 22–29% of WDI questions under paraphrase.
- **Positioning (user decisions).**
  - Reference baseline: the join with the 7B parser. Compete on cost.
  - Measured, the cost case is weak: the learned path saves only derendering, 0.58 vs 1.31 GPU-s per chart. An
    OCR-free path is not viable, and CPU OCR (RapidOCR) is worse and slower than the 3B VLM OCR.
  - The post-hoc fallback hybrid (join, then learned when the join finds no joinable set) reaches the oracle on the
    v1 and v2 bridges, and 0.914–0.931 on the OWID bridge (oracle 0.931). The synthetic tracks are saturated.
  - The method claim is therefore decided on real charts: T4a (OWID grapher) and T4b (in the wild). Scope and
    decision rule: `NEXT_NODE_PLAN.md` §2.
- **T4a results** (report, "Track T4a"). OWID's own chart exports; 38 test lineages; train 10 lineages, by
  user choice; a zero-shot control on the same test set.
  - **Stage A** (n = 440): zero-shot image-only pair 0.925 ± 0.040 against the frozen parsed join 0.373. Under
    the pre-registered rule, learned wins.
    - Small split: 0.968.
    - Post-hoc rule: join 0.968.
    - 32B reranker: 0.700 (103 fallbacks).
  - **Stage B:** zero-shot set models collapse (OCR features 0.243 ± 0.226; image-only 0.352 ± 0.066), and the
    frozen parsed join scores 0.327.
    - Small split: 0.915 (image-only 0.811).
    - Post-hoc join: 0.986.
  - The frozen join fails through one OWID convention: relative-change charts say "Change in" / "+N%", not
    "index".
  - **VLM-schema join** (no OWID rule): A 0.784, B 0.798; clean WDI v1 A 0.913. Prompt v2 was chosen on
    train-split charts after v1 called every OWID chart "relative".
  - **32B reranker:** A 0.700, B 0.600 (3-chart 0.124). On T1 it scores 0.646 on WDI Stage A (0.927 clean) and
    0.549 on the v1 bridge (0.709 clean); on OWID A it scores 0.893 (0.886 clean, `llm32b_v2_t1para_pubhold_k20`,
    36 / 756 fallback replies) and on the OWID bridge 0.653 / 3-chart 0.149 (0.649 / 0.160 clean,
    `llm32b_v2_t1para_pubbridge_k40`, 41 / 756).
  - **Few-shot curve** (`--keep-lineages N`, a fixed lineage subset), N = 0 / 2 / 5 / 10 in-domain lineages:
    - Stage A pair: 0.925 / 0.944 / 0.946 / 0.968;
    - Stage B set: 0.243 / 0.471 / 0.839 / 0.915.
  - The first build let region aggregates in as countries; it was renamed `_INVALID_regions` and rebuilt.
- **Environment.** `rapidocr-onnxruntime` 1.4.4 was installed into `envs/wasif`, pulling in onnxruntime 1.23.2
  and protobuf 7.36.2. Only the CPU-OCR comparison uses it.

## Round 8 (2026-10-27, sg033 as sislam76): extraction with a learned fallback

- **Setup.** The clone was at `3170f33`, with a stale untracked sg030 `NEXT_NODE_PLAN.md`. That file was moved
  to the session scratchpad, and the clone was fast-forwarded to `dff15a8` (the sg031 work). Tests: 172 passed,
  2 skipped.
- **`scripts/hybrid_fallback.py`.**
  - The hybrid: use the join's selection, and when the join found no joinable set (selected set's join score 0),
    use the learned model's.
  - The gate was fixed on the synthetic bridges on sg031. Results are computed exactly from existing
    per-question rows.
  - It reproduces the sg031 clean-bridge numbers (0.942 / 0.961 / 0.924).
- **T4a results** (report, "Extraction with a learned fallback").
  - VLM-schema join with a zero-shot learned fallback: A 0.961, B 0.841–0.864. That beats every single method,
    with no labels and no human diagnosis.
  - With 2 labelled lineages: 0.971 / 0.975, level with the hand-repaired join (0.968 / 0.986).
  - The frozen parsed join almost never abstains (6–8 / 440), so the fallback cannot help it (0.373 → 0.386).
- **`--hybrid-fallback`** (`evaluate`, `evaluate-sets`; `chord/evaluation/run.py` `fallback_selections`): the
  hybrid as a real selector. It reproduces the row analysis exactly on T4a Stage A (0.952 / 0.970 / 0.961,
  `eval_t4a_owidg_hybrid_k20`) and Stage B (`evalsets_t4a_owidgb_hybrid_k40`: VLM-schema join + zero-shot
  image-only / pool-negative set 0.841 / 0.863, N = 2 0.975).
  - T1 v1 bridge (`evalsets_hy_t1para_bridge_k50`): rule join + fallback 0.576 (join 0.354, learned 0.524);
    parsed join + fallback 0.728 (join 0.718, pool ceiling 0.733).
  - T1 OWID bridge (`evalsets_hy_t1para_pubbridge_k40`): rule join + fallback 0.818 (join 0.329, learned 0.790);
    parsed join + fallback 0.913 (join 0.886, pool ceiling 0.925).
  - Clean rule-join hybrids as real runs (`evalsets_hy_bridge_k50`, `evalsets_hy_pubbridge_k40`) match the row
    analysis (0.942, 0.924).
  - **Negative:** VLM-schema join + fallback on the clean v1 bridge (`evalsets_hyvlm_bridge_k50`, new
    `vlmschema7b_bridge`, `jp7b_vlm_bridge`): 0.718 vs rule join 0.922; twin confusion 0.233; only 11 / 206
    abstentions, so the fallback cannot help. The OWID bridge counterpart (`evalsets_hyvlm_pubbridge_k40`, rerun on
    sg015 after the sg033 cut-off) repeats it: 0.812 vs 0.894, twin confusion 0.165, 34 / 756 abstentions, hybrid
    0.816.
  - **Cascade** (sg015, `scripts/hybrid_fallback.py` second table, from rows): rule join → VLM-schema join →
    learned. Clean WDI A 1.000, v1 bridge 0.922, OWID bridge 0.922, T4a A 0.961 (N = 2: 0.971), T4a B
    0.841 / 0.864 zero-shot (N = 2: 0.975). Within 0.02 of the better two-stage hybrid everywhere. Order chosen
    after seeing the sg033 runs.
- **`parse_schema` fix** (sg015): Qwen2.5-VL-32B answers the schema prompt in markdown ("- **Y-axis**: Levels",
  sometimes numbered); keys are now stripped of bullets, numbering and bold. 146 / 1072 (T4a A) and 138 / 992
  (T4a B) 32B replies had lost their relative / level answer; every 7B parse is unchanged (checked on all
  `vlmschema7b_*` runs). Test `test_parse_schema_reads_markdown_answers`.
- **32B schema reader** (sg015, `vlmschema32b_*`, prompt v2 frozen): reads OWID "Change in" charts as well as 7B
  (48 / 48, fewer false positives) but our renderer's index axes worse (23 / 120 vs 35 / 120 on the v1 bridge).
- **32B-schema join** (sg015, lane S32, `vlmschema32b_*`, `jp7b_vlm32_*`, `*_vlm32join_*`): T4a A 0.927 alone /
  cascade 0.982; T4a B 0.957 alone / cascade 0.986 with any learned model (zero-shot or N = 2); abstains on
  14 / 440 and 6 / 440. Clean v1 bridge 0.675 alone (cascade 0.922). It closes T4a with zero labels; the learned
  model adds ≤ 0.03.
- **32B reader, full matrix** (sg015, lane S32T, `vlmschema32b_pubhold`, `jp7b_vlm32_*_para`, `*_vlm32join_t1para_*`,
  `eval_vlm32join_pubhold_k20`): worse than 7B off OWID-grapher charts. Clean OWID bridge 0.640 (7B 0.812), clean
  OWID A 0.858 (0.919), T1 cascade 0.914 / 0.641 / 0.720 (7B 0.947 / 0.665 / 0.844). WDI v1 A selections are
  identical to the 7B reader's on all 206 questions (checked).
- **32B cascade as a real selector** (sg015, lane H32, `eval_t4a_owidg_vlm32cascade_k20`,
  `evalsets_t4a_owidgb_vlm32cascade_k40`): reproduces the rows (0.982 / 0.986). Answers: 0.559 (A) / 0.591 (B),
  below the 7B cascade (0.588 / 0.593 zero-shot, 0.645 at N = 2): higher strict success, not better answers.
- **Facet probe** (sg027, `scripts/facet_probe.py`, analysis only): logistic heads on frozen so400m embeddings,
  provenance labels as targets. Synthetic test: relative 18 / 18, role 0.988. Zero-shot OWID: role 275 / 275,
  relative 9 / 38 (image) or 25 / 38 (+ OCR text); with 2 / 5 / 10 OWID train lineages (`--keep-holdout`) relative
  38 / 38 at 2 / 6 / 3 false positives; the log head over-fires on OWID (~75 false positives at every N).
- **`scripts/facet_schema.py`** (sg027 / sg020): writes a VLM schema run whose relative / level answer comes from a
  facet head (a linear probe, or `--facets <finetune run>`). Clean bridges (`evalsets_facetschema_*`): VLM join
  0.718 → 0.796 / 0.812 → 0.872, cascade 0.922 → 0.942 / 0.923. `DerenderJoinScorer.from_runs` accepts a derived
  schema run (`derived_from`) with its source's question parse.
- **`finetune-pair --facet-weight`** (sg020; `FacetHeads`, `facet_labels`, `--exclude-lineage-prefix`,
  `--keep-lineages`): main.tex's L_facet in Stage A fine-tuning; writes `facets.json`. First seed, zero-shot on
  T4a: OWID relative / log 0 / 38, pair test AUROC 0.904 → 0.800. Three seeds, Stage A strict success: frozen
  0.925, fine-tuned 0.429, + facet loss 0.200, + facet loss with N = 2 0.766 (negative: keep the encoder frozen).
  Tests `tests/test_facets.py`.
- **`facet_schema.py --combine or`** (sg020): relative if the VLM or the linear facet head says so (lane FO,
  `facetor_*`, `*_facetor_*`). VLM join / cascade: clean v1 bridge 0.796 / 0.942 (oracle 0.942), clean OWID bridge
  0.927 / 0.931 (oracle 0.931), T4a A 0.784 / 0.961 and B 0.798 / 0.863 (unchanged).
- **Frozen pipeline candidate** (sg010, lane C2, `eval_t4a_owidg_frozen_k20`, `evalsets_{t4a_owidgb_,}frozen_*`):
  cascade 0.981 / 0.986 / 0.942 / 0.931 (T4a A / B / clean bridges; oracle 0.982 / 1.000 / 0.942 / 0.931); answers
  0.657 / 0.726 (change charts) / 0.748 / 0.672. Stage A (lane C5): clean WDI v1 1.000, clean OWID 0.999, T1 WDI
  v1 0.714 (pool ceiling), T1 OWID 0.996 (ceiling). Under paraphrase (lane C4): T1 bridges 0.733 / 0.925 (ceilings),
  T4a × para 0.930 / 0.923. Stage A over 3 reader seeds (lane C6): strict success identical; answers 0.762 / 0.721 /
  0.453 / 0.621 (clean WDI, clean OWID, T1 WDI, T1 OWID).
- **32B + LoRA y-axis** (`schema_lora.py apply --replies-from`, lane L32): T4a A 0.927 / 0.982, B 0.957 / 0.986, clean
  v1 bridge 0.942 / 0.942 (VLM join / cascade); best extraction stage on both renderers so far.
- **Facet OR under paraphrase** (lane FOX): cascade T1 OWID bridge 0.925 (ceiling), T1 v1 bridge 0.694, T4a × para A 0.916 / B 0.714.
- **`scripts/table_lora.py`** (sg020): LoRA on Qwen2.5-VL-7B for chart-to-table (targets: displayed provenance values
  under the base reply's title and legend header). Our-renderer cells within 5%: 0.80 → 0.91–0.92; OWID 0.84 → 0.80.
  Answers on the clean bridges: gold 0.718 → 0.752 / 0.667 → 0.745, cascade 0.613 → 0.730 / 0.633 → 0.686.
  Runs `lora_table7b_owidg_zs`, `loratable7b_owidg_zs_*`, `tableqalora{,cc}_*`; seed 43 replicates (`*_s43_*`,
  `tableqalora43_*`: cascade 0.730 / 0.678, gold 0.782 / 0.763). Three seeds: clean-bridge cascade 0.727 ± 0.006 /
  0.682 ± 0.004 (7B tables 0.613 / 0.633); T4a gold 0.694 / 0.699 (7B 0.659 / 0.680).
- **`scripts/schema_lora.py`** (sg020): LoRA on Qwen2.5-VL-7B teaching only the y-axis answer (targets = the base
  VLM's reply with the y-axis set from provenance); `apply` writes a derived schema run (lane SL).
- **T4a × paraphrase** (sg027, `para_phi4_t4a`, `chartlake_lite_owidgrapher{,_bridge}_para`, `*_t4a_para_*`): learned
  pair zero-shot 0.902 (A); VLM-schema join 0.591 / 0.891 (7B / 32B reader) on A, 0.605 / 0.911 on B; cascade
  0.916 / 0.930 (A), 0.707 (7B, zero-shot) / 0.914 (32B) on B; frozen parsed join 0.332 / 0.314; 32B reranker A 0.723,
  B 0.566 (3-chart 0.080). Few-shot on B: set N = 5 / 10 0.731 / 0.701 alone; cascade 0.860 / 0.842 (7B reader),
  0.926 / 0.922 (32B reader; join alone 0.911).
  `evalsets_t4a_para_vlm32cascade_k40` ran CPU-only (lane T4PB) so the 32B reranker could use the GPU (T4P was closed before writing any output).
- **`parse_deplot` single-year layout** (sg027): rows "Peru | 74.9" under an empty "Year |" header (Qwen2.5-VL-32B on
  OWID bar charts) take the one year the title names. 85 parses change, all in `vlmtable32b_owidg{,b}` (77 had been
  empty); every 7B / DePlot parse is unchanged (20 runs checked). Test
  `test_parse_deplot_reads_a_single_year_table_under_an_empty_year_header`.
- **32B table reader on T4a** (sg027, `vlmtable32b_owidg{,b}`, `tableqa32{,cc}_*`): 0.05–0.08 worse answers than 7B
  tables on every method (gold 0.607 vs 0.680 on B). Negative.
- **ColQwen2 first stage** (sg236; `chord/retrieval/colqwen.py`, `colqwen-rank`, `--retriever ranks|rrf_ranks --ranks-run`,
  `colqwen_*`, `*_frozenrrf_*`): BM25 + ColQwen2 fusion, candidate pipeline otherwise unchanged. Cascade at the pool ceiling on
  10 of 12 sets; T1 WDI A 0.714 → 1.000, T1 v1 bridge 0.733 → 0.956; T4a B 0.986 (ceiling 0.998), T4a × para B 0.975 (1.000).
- **Answer parse** (sg236; `chord/evaluation/answer_parse.py`, `answer-parse`, `table-qa --answer-parse`, `apar7b_*`, `tableqaap_*`).
  Dev: operation 1.000, program 0.985 (patterns 0.663 / 0.605). With fused pools T1 WDI A answers 0.453 → 0.762 (gold 0.748).
- **Stage B / C evaluated** (sg236, `evalsets_sbc_*`; code and training sg045): listwise 0.851 vs 0.828 on the v1 bridge, 0.716 vs
  0.471 at N = 2; caption dropout no gain; GRPO 0.819 / 0.089 (baseline 0.828 / 0.243), negative.
- **Dense real-chart track** (sg025, `configs/data/chartlake_lite_dense{,_bridge}.yaml`, `derender --max-new-tokens`, `table_lora.py apply
  --max-new-tokens`; `*_dense*`): OWID exports, 8 countries × 10 years. Fused pools: cascade 0.996 / 0.964 (ceiling 0.999 / 1.000), learned
  0.973 / 0.186; answers about 0.55–0.58 (reference charts 0.551 / 0.568, vs 0.686 / 0.691 on T4a; between tracks, not controlled). Selection holds, reading is lower.
  N = 2 fallback on sets 0.988, at the candidate's upper CI bound (0.965 [0.937, 0.988]). 32B reranker 0.760 / 0.624. Paraphrased pairs: cascade 0.992. Seed-42 readers only;
  reader seeds 43 / 44, paraphrased sets and paraphrased keyword pools were cut off and finished on sg040: three reader seeds, cascade 0.997 / 0.968, answers
  0.557 / 0.573; paraphrased fused pools 0.992 / 0.963 (keyword 0.872 / 0.903).
- **Composable Recall@k and Alignment-F1** (sg035, sachinde; `chord/evaluation/composable.py`, `composable-metrics`,
  `DerenderJoinScorer.alignment_plan`, `scripts/composable_summary.py`, lane CM, runs `cm_*`). main.tex's two
  structural measures, computed post hoc from an evaluation run's selections with each method's scorer rebuilt from
  the run's parameters. Definitions are in the module docstring.
  - Composable Recall@k: a reference set lies in the first k candidates, the method accepts it, and the method rejects
    its twin-corrupted copies in those k.
  - Alignment-F1: the join's (role, entity, year) → chart plan against the reference cells.

  Results on 24 runs:
  - Relevance-only top-2 reaches a CR of 0.000–0.105, although the reference set is in the pool for 0.94–1.00 of
    questions (RQ1).
  - The candidate join and cascade are at or near the ceiling, and the join's Alignment-F1 is 0.92–1.00.
  - The learned models' CR falls far below their strict success off-domain (T4a A 0.515 vs 0.998): their
    dev-calibrated acceptance does not transfer (negative).

  - Twin-density sweep (WDI v0, `cm_eval_wdi_v0_bm25ocr_*`): ordinary Recall@20 stays at 0.924 at every density,
    while relevance-only Composable Recall@20 goes 0.848 / 0.652 / 0.167 / 0.015 at densities 0 / 0.25 / 0.5 / 1.0
    (main.tex's RQ1).
  - Two labelled lineages largely restore the learned models' acceptance for pairs and partly for sets. Zero-shot →
    N = 2 CR: T4a A pair 0.483 → 0.857, T4a B set 0.077 → 0.309 (N = 5 0.686), house A pair 0.283 → 0.874,
    house B set 0.000 → 0.569.

  Two definition fixes were made after the first T4a B run: valid lookalikes count as suppliers, and fuzzy entity names
  match. The earlier outputs are kept as `cm_*_INVALID_{facetrule,nofuzzy}`. Tests: 205 passed, 2 skipped.
- **`llm32b_v2_denseb_rrf_k40` finished** (sg035, lane LF2, `q_LF2_denseb_resume.sh`, 6.5 h on the GPU): the 32B
  reranker on the dense bridge's fused pools (sg040 had cached no reply). Strict success 0.582 [0.528, 0.639]: 2-chart
  0.647, 3-chart 0.053, with 153/679 fallbacks. The cascade gets 0.968 and top-2 0.175.
- **Edge-case human review** (2026-11-24, sislam76, no GPU; `scripts/edge_case_review_pack.py`,
  `scripts/edge_case_review_import.py`, `reports/edge_cases/review_key.csv`). A blind pack (45 unique items, shuffled, no labels)
  went to two outside reviewers; `edge_cases.csv` now has `human_verdict` / `notes` for all 51 cases. Agreement with the oracle
  39 / 45 items: 3 legend occlusions and 1 unreadable flat line that the provenance oracle cannot see, and 2 reviewer misses of
  "total" measure swaps.
- **Question-conditioned ("targeted") reading** (sg002, mdalwai; `chord/evaluation/targeted_read.py`, `targeted-read [--adapter]`,
  `table-qa --targeted`, `scripts/targeted_{cells,tracks}.py`, `tests/test_targeted_read.py`; lanes TR, TR32, TRE, TRE32, TRX, TRXE, TRL, TRLE,
  TRP, TRPE; runs `targeted{7b,32b,lora}_*`, `tableqatg{7b,32b,lora}_*`). The VLM sees one selected chart and is asked only for the cells
  the question needs (the chart's own series labels that the question mentions × the years of its LLM answer parse); the reply becomes a
  table for the unchanged reader. Dense reference-chart answers: base 7B 0.571 / 0.604 against the bar's 0.551 / 0.568 (paired +0.021
  [−0.016, 0.058] / +0.035 [0.004, 0.065]); needed cells within 5% 0.644 / 0.677 → 0.798 / 0.848. **The pre-registered bar (both stages)
  is not met: B only.** The 32B targeted reader is worse (0.552 / 0.551). Gap questions (196 / 679 per stage) cap the answers under the
  strict 2% tolerance; lenient +0.05 on both stages (post hoc). **Dense-specific:** on the clean WDI, publisher-holdout and T4a tracks the
  base-7B targeted reads cost 0.03–0.07 (WDI A −0.073 [−0.134, −0.019], publisher holdout A −0.060 [−0.095, −0.021]; T4a within CI),
  because the frozen LoRA's full tables of 1–3-series charts are already more accurate (WDI needed cells 0.910 vs 0.840). Clean-track
  reference charts all have ≤ 3 series in the LoRA transcript and dense ones 4 or 8 (one dense-bridge chart 2), so a series-count router
  would take the targeted numbers on dense and the full-table numbers elsewhere (threshold seen post hoc; not run).
  Targeting with the frozen table LoRA (`--adapter runs/lora_table7b_owidg_zs_r42`) loses less on clean tracks (publisher holdout A −0.009,
  T4a 0.000, WDI A −0.044) but helps nowhere off dense; dense 0.564 / 0.608, again B only. Paraphrased dense questions: 0.574 / 0.607 (same
  verdict). Held-out house renderer (1–3 series; no-gain prediction written before the read): −0.022 [−0.058, 0.014] / −0.003 [−0.038,
  0.035], prediction holds. Over the three reader seeds (series names and selections from each seed's run) the base-7B targeted answers are 0.572 / 0.604 (seeds 0.571–0.573 / 0.602–0.605) against the bar readers' 0.557 / 0.573; same verdict. (lanes TRS, TRSE.)
  Also on sg002: sg040's end guard had renamed 32 finished answer runs to `*_INVALID_cutoff` (it checked only `report.md`); each was
  verified complete and restored (`runs/logs/restore_mislabelled_cutoff_mdalwai.done.log`; Gotcha in NEXT_NODE_PLAN). Tests: 209 passed,
  2 skipped.
- **Dense value reading** (sg040; `loratabledense7b_r*`, `vlmtable32b_*`): a LoRA table reader trained on dense charts (answers 0.545 / 0.579) and the 32B
  as a table reader (0.470 / 0.489) do not beat the 15-value reader (0.557 / 0.573); about 60% of cells are read within 5% by every reader. 1.5x resolution
  (0.480 / 0.524), the 'precise' prompt (0.513 / 0.517) and direct VLM answering (`reader-qa`, 32B 0.482 / 0.489, 7B 0.443 / 0.446) do not either.
- **`llm-select --ranks-run`** (sg040): the 32B reranker on the cascade's fused pools (pools identical to `evaluate`'s, 679 / 679 on both stages). Dense
  pairs 0.736 vs cascade 0.997; dense sets cut off (reply cache resumable).
- **House track, N = 2** (sg040, `pair_so400m_house_k2_s*`, `setcovpool_so400m_ocr_houseb_k2_s*`): learned alone 0.415 → 0.770 (pairs), 0.205 → 0.775
  (sets); cascade unchanged (0.964 / 0.970); candidate join 0.945 / 0.970 stays above the learned models.
- **`chord/data/house_renderer.py`** (sg236; `house_renderer_prefix`, configs `chartlake_lite_house{,_bridge}`): a second renderer with
  its own conventions, 365 test questions per stage, zero-shot. Fused pools, cascade 0.960 / 0.970 (ceiling 0.975 / 0.981), paraphrased
  0.984 / 0.970; learned pair alone 0.415 (OWID charts 0.925), set 0.205. The learned model's zero-shot transfer is renderer-specific.
- **`table-qa --change-charts`** (sg027, post hoc; `table_reader.CHANGE_CHART`): reads OWID "Change in" charts as an
  index (value + 100). The frozen reader returned no answer on them (division by the 0 at the start year). T4a
  answers (`tableqacc_*`): 32B cascade 0.673 / 0.705, 7B cascade 0.655 / 0.698 (N = 2), oracle set 0.705, gold
  0.659 / 0.680. Test `test_change_charts_are_read_as_an_index_only_when_asked`.
- **Answer accuracy** (sg015, lane HQ, `tableqa_evalsets_{t4a_owidgb,cascade_bridge,cascade_pubbridge}_*`): 7B cascade
  T4a B 0.645 (N = 2) / 0.593 (zero-shot) vs gold 0.680; clean bridges 0.613 / 0.633 vs gold 0.718 / 0.667.
- **T4c (FRED) abandoned** (sg015). `chord/data/fred_graph.py`, configs and tests were written and the OECD CSVs
  fetched (`data/raw/fred_graph/fredg_2026-10-28`, 204 series). FRED's robots.txt disallows `/graph/fredgraph.png`,
  which the track needs; its server then stopped answering our identified client. Not circumvented. The partial
  build is `chartlake_lite_fredgraph_INVALID_crashed` (WDI charts only, no FRED image).
- **Cascade under paraphrase** (sg015, lane T1V, `vlmschema7b_pubhold`, `jp7b_vlm_*_para`, `*_vlmjoin_t1para_*`):
  0.665 / 0.947 / 0.665 / 0.844 (WDI A / OWID A / v1 bridge / OWID bridge), below the parsed join + learned
  (0.709 / 0.996 / 0.728 / 0.913). Clean OWID A: VLM join 0.919, cascade 0.999.
- **`--hybrid-cascade`** (sg015; `evaluate`, `evaluate-sets`; `chord/evaluation/run.py` `chain_selections`,
  `cascade_triples`, `hybrid_methods`). `fallback_selections` and `cascade_selections` are now both
  `chain_selections` over 2 or 3 stages; each selection records `stage`. Reproduces the row analysis exactly on
  T4a Stage A (`eval_t4a_owidg_cascade_k20`, CPU). Tests: 174 passed, 2 skipped.
  - T1 Stage A (`eval_hy_t1para_{wdi_v1,pubhold}_k20`): rule join + pair 0.558 WDI (+ OCR pair) and 0.649 OWID
    (image-only pair), above both parts; the parsed join is at the pool ceiling (0.709, 0.996) and unchanged.
- **GPU.** Lane L33 ran the remaining 32B reranker configs (T1 OWID A, clean v2 bridge, T1 OWID bridge); all done.

## Round 9 (2026-11-24, sg035 as sislam76, Slurm 2351484): density sweep, size-neutral reranker, packaging

- **Matched-concept density sweep** (lanes DS0 / DS / DSE / DSC; `configs/data/chartlake_lite_dense_n{2,4}.yaml`,
  `scripts/density_sweep.py`; report "Matched-concept density sweep"). Same concepts, years and country order as the dense
  track, with 2 / 4 / 8 countries per chart and frozen readers. Reference-chart answers, standardized to the n8 operation mix (LoRA
  3-seed means): 0.684 / 0.615 / 0.557. Pre-registered P1 holds (n2 − n8 +0.119 [+0.070, +0.165] for r42), and n2 matches T4a's
  0.686, so the dense-track drop is density. Cells within 5% fall in step: 0.72–0.75 / 0.66–0.71 / 0.54–0.57. Gap questions stay at
  0.03–0.14 even with 98.7% of needed cells within 5% (the 2% grade). Targeted − full is +0.02 to +0.03 at every n (CI includes 0),
  so the post-hoc series-count router is not supported.
  Stage B replication (lane DSB, `chartlake_lite_dense_bridge_n{2,4}`): 0.689 / 0.652 / 0.573; n2 − n8 +0.142 [+0.081, +0.204].
- **Our renderer replicates the density effect** (sg032, lane RD, dev split, `tableqadev_*`): standardized LoRA means 0.810 /
  0.662 / 0.468 / 0.372 for 2 / 4 / 8 / 12 countries (the pre-registered ordering holds). Gap questions pass 27–46% at n2 on this
  renderer, so the 2% grade is a cap only for imprecise reading.
- **`scripts/diagnose_extraction.py`** now handles OWID grapher render specs (no `chart_type`) and reports the share of all cells
  within 5% (`cells_within_tol`).
- **`llm-select --prompt-version v3`** (`chord/selection/llm_rerank.py`): v2 with a size-neutral 2-or-3 rule. Post-hoc prompt
  change motivated by the v2 replies, which name 3 charts on only 12 / 53, 38 / 194 and 9 / 85 three-chart questions but are right
  on 11 / 12, 31 / 38 and 9 / 9 of those. Lane LV3 runs it (dev gate, then the three bridges); analysis
  `scripts/size_neutral_reranker.py`. Test `test_v3_is_v2_with_a_size_neutral_three_chart_rule`.
  **Negative:** v3 failed its dev gate (v1 bridge dev: 3 charts named on 8 / 53, 3-chart 0.151), so no test run. Its replies
  assume one chart per measure covers every requested country. `--prompt-version v4` (no "smallest set", plus an entity-coverage
  rule, post hoc) also failed its dev gate (3-chart 0.264, 2-chart 0.796 < 0.80), so no test run. Test
  `test_v4_states_entity_coverage_and_drops_smallest_set`.
  32B v2 on the same dev split (lane BK): 0.624 / 2-chart 0.770 / 3-chart 0.208. The gates' 2-chart floor was set from test
  numbers and was miscalibrated; v4 is +0.035 over v2 on dev (report caveat).
- **12 countries per chart** (lane BK, `chartlake_lite_dense_n12`): budget-bound. The 768-token table budget truncates 12 × 10
  tables, giving 648 / 952 empty LoRA answers (full-table 0.15, targeted 0.50). Lane BKT re-read it with 1,536 tokens
  (`*_t1536`; prediction held): LoRA r42 0.481, r43 0.470 (lane BKT2), r44 0.479 (lane BKT3, sg032), unadapted 0.455, 12 / 952 empty; targeted − full +0.017 [−0.007, +0.041].
- **`SelectionRecord.predicted_alignment`** is filled at selection time from any scorer with `alignment_plan` (the join),
  in `select_evidence` and `select_set`, so the join, fallback and cascade records carry it. Test
  `test_selection_records_carry_the_join_alignment_plan_at_selection_time`.
- **Packaging (§1.1, §1.3):** `scripts/report_tables.py` adds the Stage B pool-depth table and the answer-level table
  (selection × reader) to `reports/tables_generated.md`; `scripts/failure_gallery.py` adds `10_reader_misread.png`, a dense
  question whose gold charts are selected but whose reader takes Estonia's 2020 value as 97.1 instead of 90.75.
- **Slides:** draft frames for the edge-case review and the dense track in `reports/slides/draft_sg035_frames.tex`; the teammate's
  `chord_overview.tex` is untouched.
- Tests: 209 passed, 2 skipped at session start; 212 passed, 2 skipped after the three new tests (sg035, 2026-11-24).

## Round 10 (2026-11-27, sg032 as sislam76, Slurm 2490089): selection across density, a second LLM reranker family

- **n12 third seed** (lane BKT3): LoRA r44 at 1,536 tokens 0.479; three-seed n12 point 0.477.
- **Our renderer replicates the density effect** (lane RD, dev split): see Round 9's entry.
- **Selection across density** (lanes SD / SDE; `eval_dense_n{2,4,12}_rrf_k20`): under the frozen dev-tuned β the cascade scores
  0.958 / 0.955 / 0.996 / 0.926 and the zero-shot learned pair 0.891 / 0.536 / 0.973 / 0.413 (n2 / n4 / n8 / n12). Pre-registered S1
  fails at n12, S2 at n2 / n4 / n12, S3 holds. Post hoc (lane SDB, `--fixed-beta 2.0`, `_beta2`): cascade 0.996–1.000 everywhere,
  learned 0.999 / 0.889 / 0.973 / 0.793. The dev split (our renderer) saturates and the tie rule picks low β.
- **`evaluate --fixed-beta`** (`chord/jobs.py` `run_evaluate(fixed_beta=)`): one compatibility weight for every learned or join
  scorer instead of dev tuning (diagnostic; the dev table is still recorded).
- **`llm-select` text-only path** (`chord/selection/llm_rerank.py`): non-VL chat LLMs (e.g. `microsoft/phi-4`) with the same
  prompts and parsing. Lane PH: phi-4 on the three bridges (original v2 prompt): 0.743 / 0.716 / 0.669, 3-chart 0.415 / 0.306 /
  0.299. It beats Qwen-32B everywhere; the learned set models keep the 3-chart lead on every bridge.
  Lane PHA (Stage A): phi-4 0.956 / 0.921 / 0.906, above Qwen-32B (0.927 / 0.914 / 0.886) and the learned pair models.
  Lane PHB (real renderers): T4a B 0.652, house B 0.742, dense B 0.533 (3-chart 0.345 / 0.400 / 0.187); pairs 0.795 / 0.751 /
  0.756. Beats Qwen-32B on 5 / 6 tracks and the zero-shot learned set models on the real-renderer bridges; the cascade stays best.


## Round 11 (2026-11-30, sg001 as sachinde, Slurm 2764045): dense value reading, grading, β sensitivity, phi-4 on paraphrases

- **Pixel line tracer** (`scripts/line_tracer.py`; lanes TR, pre-registered, and TR2, post-hoc v2; `scripts/tracer_eval.py` →
  `reports/tracer_eval{,_v2}.json`). Reads OWID grapher line charts from pixels + OCR (gridline lattice, exact line colours, end-label
  colours for names) with the LoRA r42 table as fallback; writes a derender run that `table-qa --derender` reads. Built on train-split
  charts only. Pre-registered bar B1 (sg040's dense bar) **holds**: reference answers dense n8 A 0.551 → 0.733 (+0.183 [+0.126, +0.243]),
  B 0.568 → 0.644 (+0.075 [+0.034, +0.118]); P1 and P2 hold; **P3 fails** (T4a A −0.043). Diagnosed on T4a train charts (end labels
  abutting the lines stretched the year grid); v2 caps the plot block at the gridlines (post hoc): dense A 0.779, B 0.798, n2 / n4 / n12 A
  0.886 / 0.843 / 0.627, T4a A / B 0.793 / 0.827; cascade answers dense 0.73 / 0.75, T4a 0.81 / 0.84.
- **Gap-question grade sensitivity** (`density_sweep.py --grade {propagated,lenient}`, post hoc): the tolerance carried through the
  subtraction lifts gap questions 0.11 → 0.79 at n2 and keeps the density conclusion (n2 − n8 +0.19 to +0.22 vs +0.12 to +0.14 strict).
  Recommendation: strict stays primary, propagated reported alongside.
- **`diagnose_extraction.py --splits`** restricts the cell-accuracy diagnosis to given splits (development off the test split).
- **Composable metrics across density** (lane CM; `cm_eval_dense_n{2,4,12}_rrf_k20{,_beta2}`, `cm_eval_dense_rrf_k20_beta2`;
  `composable_summary.py` rows): join / cascade CR 0.96–0.99 at every density; learned pair acceptance 0.65–0.68 at n4 / n12.
- **β sensitivity across density** (lane SDS, post hoc; `eval_dense*_rrf_k20_beta{0.5,1,4,8}`): cascade 0.989–1.000 for every β ≥ 1 at
  n2–n12; learned pair best at β 2–4 (n12 still rising: 0.413 / 0.620 / 0.793 / 0.861 / 0.876 for β 0.5–8). The S1 failure was the dev tie
  rule picking β < 1 on a saturated dev split; tie-break toward the largest β, or fix β = 2.
- **phi-4 on the paraphrased tracks** (lane PHP; `phi4_v2_*para*`; confound: phi-4 wrote the paraphrases). Strict: T1 WDI A 0.680, v1
  bridge 0.578 (3-chart 0.245), OWID A 0.933, OWID bridge 0.693 (0.304), T4a × para A 0.677 / B 0.591 (0.301), house × para A 0.614 /
  B 0.699 (0.442). P1 (≥ 32B on ≥ 6 / 8) holds (7 / 8); P2 (3-chart ≤ 0.40) fails on house B; P3 (drop ≤ 0.10 on ≥ 6 / 8) fails (4 / 8),
  mostly shallow BM25 paraphrase pools (ceilings 0.64–0.73 on three tracks).
- **Renderer-diverse training** (lanes MR, MRL, MRA, MRG; `configs/data/chartlake_lite_mixrender{,_bridge}.yaml`; `scripts/rebase_set_model.py`
  points a trained set / pair model at another dataset's index and OCR, weights unchanged). Training: the T4a World Bank families with the
  unemployment lineages drawn by the house renderer, no OWID chart. All pre-registered bars hold. Learned set alone, zero-shot → mixed (plain /
  listwise / caption dropout): T4a B 0.356 → 0.698 / 0.808 / 0.873; house B 0.205 → 0.806 / 0.814 / 0.779; dense B 0.186 → 0.329 / 0.328 /
  0.304 (3-chart stays 0: density, not renderer). Pairs: house A 0.415 → 0.810, dense / T4a A 0.973 / 0.976 → 0.958 / 0.958. Cascade unchanged
  (within 0.01). Extra plain seeds 45–49 (declared before any result): T4a B 0.797, house B 0.819, dense B 0.331. Set models scored on the GPU;
  the stopped CPU runs are `evalsets_{t4a_owidgb,houseb}_mixb_k40_INVALID_stopped_cpu`.
- **Renderer × density** (lane MRD; `chartlake_lite_mixrender_dense_bridge`): 8-country mixed-renderer training lifts the dense bridge's
  learned set 0.186 → 0.752 (3-chart 0.044 → 0.373); MRD1 / MRD2 hold, MRD3 (cascade within 0.01) fails upwards (0.964 → 0.981).

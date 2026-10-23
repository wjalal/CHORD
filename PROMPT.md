# MASTER IMPLEMENTATION PROMPT — CHORD / ChartLake-Lite

> **Purpose:** Paste this complete file into a capable software-engineering/coding agent as its project brief. It is a request to **implement and test working research software**, not merely to produce a new research plan. The complete CHORD research proposal is in `main.tex`; the operational roadmap is in `CHORD_implementation_plan.md`. This prompt provides explicit interfaces, deliverables, validation gates, and the corrected four-member/16-hour cluster constraint.
>
> **Planning context:** 22 October 2026. The first goal is a credible preliminary research presentation within a proposed six-week project period. The full method remains a longer-term research objective. Dataset sizes and milestone dates are *engineering targets*, not established results.

---

## 0. Your role and operating instructions

You are the lead research software engineer responsible for implementing a reproducible preliminary version of **CHORD: Composable Multi-Chart Retrieval**, together with a small provenance-grounded **ChartLake-Lite** benchmark. Implement code, tests, configuration, experiment orchestration, analysis, and documentation. Work incrementally with an executable end-to-end pipeline after each milestone.

**Read and treat as project context, in this order:**

1. `main.tex`: finalized CHORD research proposal. Its problem definition, operations, training stages and scientific objectives govern the research scope.
2. `CHORD_implementation_plan.md`: detailed staged implementation plan and the **corrected** 16-hour-per-member access constraint; prefer this file to any older compute paragraph in the proposal.
3. This prompt: implementation interfaces, coding order and acceptance tests.

If a source file is absent, state which source is missing; implement what is independently specified here instead of inventing its contents. If source documents disagree about resource availability, **the user's corrected allocation below takes precedence**. The proposal's former RTX 5090 and DGX Spark assumptions are obsolete for this implementation.

**Working rules:**

- Produce actual source files and tests. Do not respond with a long conceptual discussion in place of implementation.
- Never fabricate downloaded assets, measured results, benchmark scores, model accuracy, GPU-hours, paper citations or availability of a cluster.
- Prefer a runnable, small prototype to unfinished large-scale pipelines. Maintain a functioning CPU smoke-test path even without GPU access or network connectivity.
- Execute unit tests and smoke tests after meaningful changes; report real commands and their observed outputs. If tests cannot run, explain exactly why.
- Separate experimental *ground truth/provenance* from features visible to the retrieval model at inference. Prevent data leakage structurally, not just by convention.
- Use fixed dataset hashes and run identifiers. Do not overwrite datasets, checkpoints or run outputs from completed experiments.
- Respect source-data/model licenses, authentication gates, local IT rules, cluster quotas, and the four owners' authorized accounts. Never instruct members to share credentials or evade scheduler restrictions.
- Do not deploy a large language model as a prerequisite for the benchmark generator. Use deterministic or template-based question verbalization and a separate executable data oracle first.
- Keep reinforcement learning, full-scale VLM fine-tuning and 100k+ chart generation outside the initial critical path.
- When choosing a parameter not specified here, use a small conservative default in a documented config and record the decision.
- Continue implementation to the next feasible stage after passing each gate; do not stop merely because a design document has been written.

### Required initial response from the coding agent

Before editing, inspect repository contents, available resources and relevant source files. In a brief implementation note identify: the existing entry points, missing files, likely dependencies, whether GPU/Slurm/data download access exists, the first executable milestone, and any known blockers. Then begin creating code immediately. Do not claim access to hardware or network tools you have not actually tested.

---

## 1. Scientific objective and non-negotiable experiment

A conventional image/text retriever assigns **independent relevance** `r(q,c)` to a question `q` and each chart `c`. CHORD must additionally predict **query- and operation-specific composability** between charts, and select a compact evidence set whose underlying entities, time coverage, units, normalization and measure meanings support the requested operation.

The main distinction is:

- `relevance(q, chart)`: a chart is individually topical/useful;
- `compatibility(q, operation, chart_i, chart_j)`: the two charts' data can be jointly aligned **for the requested operation**;
- `answerability(q, evidence_set)`: the selected set contains sufficient, correctly aligned evidence to execute a valid answer program.

**Primary falsifiable preliminary question:** Given identical candidate pools and an identical final budget, does a *learned operation-conditioned compatibility model* select valid two-chart evidence more often than independent top-2 retrieval when the pool contains topical near-duplicate but incompatibly aligned charts?

Report positive, null or negative results as measured. Also measure candidate-stage oracle ceiling; if the gold charts are absent from top-K, the final selector cannot recover them without an explicit expansion operation. Do not confuse high individual recall with success of the evidence set.

### Preliminary deliverable / minimal viable scientific result

Implement and evaluate:

1. Dataset ingest and normalization for two public indicators with aligned country/year keys.
2. Deterministic synthetic chart renderer with immutable provenance and realistic style variation.
3. Query-specific and operation-specific adversarial chart twins with a verifier rejecting invalid labels.
4. Executable two-chart question generation with gold answer, evidence IDs and an alignment plan.
5. Leakage-resistant train/dev/test split and oracle data executor.
6. Frozen text/image independent retrieval baseline and metadata-based oracle upper bound.
7. Frozen visual embeddings plus **trained** operation-conditioned pair-compatibility classifier.
8. A question-conditioned two-chart selector using relevance plus predicted compatibility.
9. Strict composability evaluation, error analysis, controlled ablations and reproducible presentation artifact.

The first working fixture should be **100–500 chart images** and dozens of questions. With a conservative one-rotation budget, target **2,000–4,000 total rendered charts and 300–800 verified two-chart questions** for the preliminary demonstration. Stretch larger only when actual throughput and renewed access justify it; these are goals, not performance guarantees.

### Explicitly postponed work

- 100k–500k synthetic charts, comprehensive ChartLake release and 1k–2k human-annotated real-chart questions;
- end-to-end 2–3B VLM fine-tuning, full learned facet slots and multi-vector late interaction as first-day requirements;
- trainable 3–4-chart bridge retrieval, learned listwise sets and differentiable subset selection;
- 7B reader co-resident with retriever, online GRPO/reader-reward training or distributed training;
- large multi-model sweeps before a trusted evaluation pipeline exists.

These are later research stages, described near the end of the prompt.

---

## 2. Hard compute envelope: four 16-hour access windows

**Known from user:** The group has four members. Each can access **one computing node with an NVIDIA A100 and 32 CPU cores**, and each member has a **16-hour access window**. The team will rotate through four authorized accounts/allocations. Until verified by the cluster administrator, treat **each 16-hour window as the account's entire available quota**, not an automatically renewing allocation. Also do not assume that four nodes can run simultaneously or that queued time is not charged.

The maximum for **one complete four-account rotation**, assuming one A100 per allocated node, is **64 aggregate GPU/node hours**. This is *not* 64 GPU-hours per member, *not* four GPUs in one distributed job, and *not* a promise of 64 elapsed wall-clock hours. If all four slots can legitimately overlap, 64 GPU-hours might be consumed in ~16 elapsed compute hours; if sequential they require up to 64 elapsed compute hours before queue/overhead. Later training requires outputs from earlier slots, so schedule based on artifact readiness.

**Strict operational rules:**

- One active node per member at any given time; account owners submit their own authorized jobs. Do not share logins or circumvent policy.
- Plan **≤14 hours of intentional work** per account and keep **~2 hours reserve** for startup, verification, shutdown or needed short restart; never plan uninterrupted 16-hour training runs.
- If the cluster has a *stricter* per-job walltime, honor the smaller limit. A job split into shorter runs still consumes the owner's total 16-hour allocation.
- CPU-heavy rendering should run without holding an A100 when an approved workstation/CPU-only partition exists. Otherwise track its time against the same account window.
- GPU work must be sharded and restartable. Checkpoint training **every 15–30 minutes or ≤500 optimizer steps**, whichever comes first; write completed embedding shards atomically. Save RNG/optimizer/scheduler/global step and shard cursor.
- Stop starting new large tasks **30–60 minutes before the user's cutoff**. Export an integrity-checked checkpoint and a written handoff for the next member.
- Record every actual job's owner, start/end timestamps, requested walltime, allocated node-hours, estimated and observed GPU-hours, GPU memory, seed, git SHA, dataset hash, output hash, errors and resume instructions.
- Never estimate A100 throughput from model size alone. First profile a small real subset at the exact image resolution/batch size and extrapolate.
- Confirm GPU memory with `nvidia-smi`; it might be 40 or 80 GB. Begin with configurations that should be viable on 40 GB and reduce microbatch size on OOM.

### Proposed first rotation, prioritized by dependencies

| Authorized account window | Entry requirement | Productive work (up to ~14 h) | Immutable handoff | Buffer |
|---|---|---|---|---|
| Member A / Slot 1 | small frozen chart manifest + code ready | profile, frozen SigLIP2 encoding, embeddings/index and baseline scoring | `embeddings`, `index_manifest.json`, `topk` and throughput ledger | 2 h |
| Member B / Slot 2 | same chart manifest, baseline interface tested | OCR/hybrid or higher-resolution retrieval baseline; optionally basic reader pilot if appropriate | comparison baseline scores and cached candidate pools | 2 h |
| Member C / Slot 3 | frozen input embeddings, gold pairs and splits | operation-aware pair model, few short checkpointed runs, calibration | trained checkpoint + probability files + metrics | 2 h |
| Member D / Slot 4 | all previous results, CPU-complete selector | no-twin/negative-type ablations, paired retrieval evaluation and optional frozen reader QA | final predictions, plots, reproducibility manifest | 2 h |

These allocations are **budgets rather than required runtimes**. If embedding finishes quickly, the owner can do a predeclared useful follow-on task without exceeding the 16-hour total; or release the node. If only 64 GPU-hours are ever available, remain with frozen SigLIP2 + small MLP + exact pair selection, and reduce scope rather than relying on a second rotation.

### Mandatory files for each GPU job

- `runs/<run_id>/run.json`: job owner, timestamps, dataset/model hash, parameters, allocated and actual hours, Git SHA, relevant licenses, artifact paths.
- `runs/<run_id>/resources.jsonl`: sampled elapsed time, GPU memory, task throughput, utilization if available, CPU/RAM where measurable.
- `runs/<run_id>/metrics.json`: valid measured metrics, not assumptions.
- `runs/<run_id>/handoff.md`: checkpoint path, sharded progress, checksums, exact resume command, pending work and remaining authorized budget.
- `runs/<run_id>/logs/`: text logs without secrets.

Implement an allocation ledger that **sums all jobs by account**, warns when approaching 14/16 hours, and refuses to plan additional work over the 16-hour budget unless a human verifies renewed quota. This is software planning logic, not a way to infer actual cluster billing; actual consumption must be reconciled with administrator/scheduler records.

---

## 3. Technical stack and repository layout

Use Python 3.11 and standard open-source tooling. Prefer `pyproject.toml` with pinned minimum/compatible ranges and a reproducible lockfile or environment export. Core libraries: `numpy`, `pandas`, `pyarrow`, `matplotlib`, `Pillow`, `scipy`, `scikit-learn`, `pydantic` or typed dataclasses, `torch`, `transformers`, `accelerate`, `huggingface_hub`, optional `sentence-transformers`, `faiss-cpu`, `rank-bm25`, `pytest`, `ruff`, and optionally `safetensors`/`peft`. Use dependencies only when a corresponding feature is implemented. Don't install or download large models as part of the CPU-only fixture tests.

Proposed repository layout (adapt if an existing repo already has a coherent structure, and document the mapping):

```text
CHORD/
  README.md
  PROMPT.md                             # This implementation specification
  main.tex                              # Research proposal supplied by user
  CHORD_implementation_plan.md
  pyproject.toml
  .gitignore
  configs/
    default.yaml
    cluster.yaml                        # example, no private credentials
    data/chartlake_lite.yaml
    baselines/siglip2.yaml
    models/pair_mlp.yaml
    selection/pair_search.yaml
    experiments/preliminary.yaml
  chord/
    __init__.py
    cli.py
    schemas.py
    provenance.py
    io.py
    hashing.py
    seed.py
    data/
      sources.py
      worldbank.py
      owid.py
      normalize.py
      validate.py
      renderer.py
      twins.py
      split.py
    programs/
      taxonomy.py
      execute.py
      questions.py
      oracle.py
    retrieval/
      base.py
      bm25.py
      siglip2.py
      embed.py
      index.py
      ocr_optional.py
    compatibility/
      labels.py
      features.py
      model.py
      train.py
      predict.py
      calibrate.py
    selection/
      pair_search.py
      oracle_selector.py
      graph.py
    evaluation/
      metrics.py
      evaluate.py
      uncertainty.py
      error_analysis.py
    cluster/
      budget.py
      checkpoint.py
      manifest.py
      handoff.py
      profiles.py
    jobs.py
  scripts/
    reproduce_fixture.sh
    reproduce_preliminary.sh
    slurm_encode.sh
    slurm_train_pair.sh
    prepare_environment.sh
  data/
    raw/                               # ignored if licensed/private/large
    normalized/
    charts/
    provenance/
    manifests/
    questions/
    embeddings/
  runs/                                 # run artifacts, most ignored by Git
  reports/
    figures/
    preliminary.md
    dataset_card.md
    model_card.md
  tests/
    fixtures/
    test_normalize.py
    test_renderer.py
    test_twins.py
    test_programs.py
    test_splits.py
    test_no_leakage.py
    test_metrics.py
    test_selector.py
    test_checkpoint.py
    test_budget.py
    test_smoke_cpu.py
```

Expose CLI entry points either as `python -m chord.cli ...` or `chord ...`, consistently. Run subprocesses with an explicit subprocess command list and no shell interpolation of input paths. All CLI data paths are configurable: don't bake in a user's home directory or Slurm partition.

---

## 4. Source-data and model download links

### Start with these datasets

1. World Bank Indicators API documentation: https://datahelpdesk.worldbank.org/knowledgebase/articles/898581-api-basic-call-structures
2. Female life expectancy time series: https://api.worldbank.org/v2/country/all/indicator/SP.DYN.LE00.FE.IN?format=json&per_page=20000
3. Male life expectancy time series: https://api.worldbank.org/v2/country/all/indicator/SP.DYN.LE00.MA.IN?format=json&per_page=20000
4. OWID chart data API: https://docs.owid.io/projects/etl/api/chart-api/
5. Example OWID CSV: https://ourworldindata.org/grapher/life-expectancy.csv
6. Example OWID metadata: https://ourworldindata.org/grapher/life-expectancy.metadata.json
7. Eurostat data access documentation (later): https://ec.europa.eu/eurostat/en/web/user-guides/data-browser/api-data-access/api-detailed-guidelines/api-statistics

### Existing retrieval/QA data for later evaluation

- ChartFinder/CRBench: https://github.com/Evanwu1125/CRBench and https://huggingface.co/datasets/lutaoyan/CRBench
- MultiChartQA-R: https://github.com/tomatoyuan/MultiChartQA-R
- ChartQA: https://github.com/vis-nlp/ChartQA
- Spider: https://yale-lily.github.io/spider
- BIRD: https://bird-bench.github.io/
- BEAVER: https://github.com/beaverbench/beaver (some assets may require agreement/authentication)

### Pretrained model sources

- SigLIP2 Base (preferred initial visual backbone): https://huggingface.co/google/siglip2-base-patch16-256
- ColQwen2 (later frozen multi-vector baseline): https://huggingface.co/vidore/colqwen2-v1.0-hf
- Qwen2.5-VL-3B-Instruct (optional fixed reader pilot): https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct
- DePlot (later derendering baseline): https://huggingface.co/google/deplot

**Download behavior:** write download helpers with retries/timeouts, explicit `--offline` mode and checksums. Store URL, access date, indicator ID/version, original dataset license and attribution. Verify the particular source's redistribution rights. Treat external data/model downloads as contingent on live availability; do not claim they succeeded until the files exist and pass validation. Provide a tiny locally generated test fixture that needs none of the above downloads.

---

## 5. Data model and strict separation of provenance

Implement well-defined serializable schemas, test their validation, and version the schemas. A suggested canonical representation is below; expand fields where necessary. Use JSONL for manifests and Parquet for numeric tables, pairs and scores. Make source series and their rendered variants traceable.

### Chart record / private provenance

```json
{
  "chart_id": "c_123",
  "image_path": "data/charts/c_123.png",
  "caption_path": null,
  "split": "train",
  "lineage_group": "wdi_life_expectancy_country_2000_2020",
  "source_id": "world_bank",
  "source_table_id": "life_expectancy_female",
  "measure_id": "female_life_expectancy",
  "entity_keys": ["FRA", "DEU", "ESP"],
  "time_start": 2000,
  "time_end": 2020,
  "time_granularity": "year",
  "unit": "year",
  "unit_dimension": "duration",
  "normalization": "none",
  "transform": "none",
  "chart_type": "line",
  "render_seed": 812,
  "render_version": "v0.1",
  "table_ref": "data/normalized/c_123.parquet",
  "parents": [],
  "counterfactual_of": null,
  "mutation": null
}
```

The above fields include *private* provenance. Inference code must receive only permitted inputs: chart pixels, optional visibly available title/caption, and text recovered through OCR from those pixels. **Never pass `source_id`, lineage, `unit`, entity list, time bounds, `table_ref`, mutation type or gold label as hidden features** into a vision-only baseline or learned model. Split the structures into a public `RetrievalChart` and a separate `ChartProvenance` object if this is the safest design.

### Question/program record

```json
{
  "question_id": "q_0001",
  "question": "Which country had the largest female-minus-male life expectancy difference in 2020?",
  "operation": "difference_ratio",
  "requested_measures": ["female_life_expectancy", "male_life_expectancy"],
  "gold_chart_ids": ["c_female", "c_male"],
  "alignment": {
    "entity_key": "ISO3",
    "time_key": "year",
    "required_years": [2020],
    "unit": "year",
    "expression": "female - male"
  },
  "program": {"op": "argmax_entity", "inner_op": "difference", "year": 2020},
  "gold_answer": "<computed by numeric executor; never guessed>",
  "adversarial_chart_ids": ["c_male_wrong_window"],
  "split": "train"
}
```

At inference, the model may read the **question text**, and operation type predicted by a parser from that text; it may not read the gold program as a shortcut. During evaluation, the oracle can use provenance and the executable gold program to decide whether a proposed evidence set is sufficient. Keep both interfaces clearly separate.

### Model pair-label record

```json
{
  "question_id": "q_0001",
  "chart_i": "c_female",
  "chart_j": "c_male",
  "operation": "difference_ratio",
  "label": "valid",
  "alignment_axes": ["entity", "year", "unit"],
  "reason_code": "same_entities_same_year_convertible_units",
  "source_group": "wdi_life_expectancy_country_2000_2020"
}
```

Support `valid`, `invalid`, and **`ambiguous`** rather than forcing all borderline cases into binary negatives. Exclude ambiguous labels from binary loss by default and count them separately in the dataset card. Pair validity is conditional on `question_id` and operation; do not indiscriminately mark a pair valid or invalid globally.

Use stable content hashes (source records + normalized filters + render spec + renderer version) rather than fragile sequential identifiers when possible. Validate every foreign key (`chart_id`, `question_id`, `table_ref`) and ensure manifest order does not change outputs.

---

## 6. Operations and compatibility semantics

Implement a small, **machine-executable** taxonomy first:

1. `aligned_comparison`: same entity/time point or compatible window, and properly comparable semantics.
2. `difference_ratio`: two measures aligned by entity and time and with valid computation/units. Difference requires commensurate units (or clearly defined normalized rates); ratios of different dimensions may be meaningful only if the question explicitly requests a derived unit. Do not silently compare absolute counts with per-capita rates.
3. `trend_alignment`: overlapping time points, compatible temporal aggregation, minimum valid observations and query-specified trend operator. Log-display scale alone does not invalidate a trend if numerical values remain interpretable.

Implement the `validate_alignment(question, chart_i_provenance, chart_j_provenance) -> AlignmentVerdict` API. The verdict contains `status ∈ {valid, invalid, ambiguous}`, `reason_codes`, operation, compatible entity/time keys, conversion(s), required inputs and verified program-executability. For all cases, test from *actual source-data rows*, not keyword similarity of provenance strings.

**Rules that matter for scientific validity:**

- Two charts need not be identical in topic, chart type, axis style or display scale to compose.
- Changing a linear y-axis to a logarithmic **display** axis is not automatically incompatibility. It can be a valid hard positive if underlying values and operation remain available.
- Percent and fraction may be directly convertible: do not label them incompatible merely because strings differ.
- Non-overlapping requested years, disjoint relevant entities, mismatched denominators, and missing conversion/context may create genuine incompatibility.
- A time window need only overlap sufficiently **for the specific question**. Whole-period questions generally require complete relevant coverage; a single-year query may need just one shared year.
- A source program might be answerable from a *different* chart pair; initially exclude shortcut charts in controlled candidate pools or explicitly annotate multiple minimal sufficient evidence sets.
- Track mislabelled twins and uncertain cases as dataset quality findings, not silent exclusions.

Create tests: valid pair; wrong requested year; missing overlapping entity; per-capita versus absolute without denominator; convertible percent/fraction valid pair; log-vs-linear valid pair; incompatible definitions; ambiguous annual/monthly aggregation; invalid duplicate or non-unique gold answer.

---

## 7. Data ingestion, generation, and splitting

### 7.1 Implement public-source adapters

Start with **World Bank life expectancy by sex** as a clean two-measure task. Normalize API pagination and missing values. Map country codes to stable ISO3 keys, exclude regional aggregates by metadata rather than string heuristics, and preserve raw files and source URIs. Build a reusable normalized schema: `(source_family, indicator_id, entity_id, year_or_date, value, original_unit, unit_dimension, normalization, source_version)`.

Next add one OWID indicator pair when metadata permits and one non-overlapping source family for held-out experiments. Do **not** require Spider/BIRD/BEAVER for the initial prototype.

### 7.2 Deterministic renderer

Use Matplotlib. Support at least line and grouped-bar charts. Given a normalized table, spec, seed and data hash, output the same image/provenance. Randomize render styles intentionally: fonts, aspect ratios, themes, legend ordering, tick density, line styles, colors, visible title/caption presence and time-axis formatting. All image text must remain legible at specified resolution; rejection sample bad plots where critical labels are cut off.

Output: PNG image, JSON render specification, private provenance, hash, sample visualization sheet. Implement `python -m chord.cli render --config ... --limit 100` and one CPU-only test that renders a known 2-chart pair.

### 7.3 Controlled counterfactuals

Generate 1–2 initial twins per original chart. Candidate transformations: non-overlapping time slice, subset dropping required entities, altered unit/denominator, cumulative versus interval measure, normalized versus absolute, altered quantity definition, different currency base when no conversion is supplied. For **each question** re-run the alignment validator and label `invalid` only if the changed chart genuinely breaks the required operation. Keep valid visual variants as difficult **positive** controls.

Every twin inherits the original lineage/split. Store mutation specification separately; it is not a model input. Provide a sampled quality-control report listing positive and negative chart pairs, their actual values and validator reasons.

### 7.4 Executable question factory

Generate a structured program and numerical answer first, then realize text from stable templates and diverse paraphrases. Include cross-chart same-year comparison, difference, ratio (with sound dimensional semantics) and overlapping trend questions. Reject questions with insufficient observations, ties without deterministic tie rules, non-unique answers, inadvertent one-chart sufficiency or results sensitive to rounding artifacts.

Generate a `QuestionRecord` with a minimal evidence set, alignment plan, gold numeric or categorical answer, and trap IDs. The *executor* must be able to reproduce the answer from underlying tables exactly (numeric tolerance configured for floating point). The generator must round-trip the program, table values and answer before accepting the question.

### 7.5 Leakage-resistant splits

Split by **source lineage/indicator family or source domain**, not random image/question rows. A chart's style variants, entity/time subsets, counterfactuals and all overlapping source-series variations stay together. Make leakage checks assert no train/test lineage intersection, no duplicated image content hashes across splits, and no source-series overlaps that inadvertently expose test values through slightly different charts. Record a manifest hash and an immutable split seed. Reserve novel rendering styles separately as an additional generalization evaluation; don't conflate style holdout and source holdout.

Proposed 70/15/15 source groups where there are enough independent families. If only two underlying source measures exist, do not pretend to have a statistically meaningful domain-disjoint test; report the split weakness and expand source diversity before a publication claim.

---

## 8. Retrieval baselines and saved candidate pools

Implement a common `Retriever` interface:

```python
class Retriever:
    def fit_or_load(self, chart_public_manifest, cache_dir): ...
    def retrieve(self, question_text: str, k: int) -> list[tuple[str, float]]: ...
```

Minimum baselines:

1. **Random/reproducible** baseline.
2. **BM25 on visibly available titles/captions**; if OCR is used, OCR output must be extracted from input chart pixels, cached and reported as an additional modality.
3. **Frozen SigLIP2 Base Patch16 256** image–text retrieval from the official model link above. Use model-provided processor and recommended embedding/similarity convention rather than ad-hoc pooling. Encode images in bounded batches, save FP16/BF16 or FP32 pooled embeddings with chart IDs and hashes, and build exact similarity search at 2k–4k scale; optional FAISS when needed.
4. Optional text/image hybrid: normalize scores on the development fold, tune the weight on development only, lock before test.
5. **Oracle provenance selector** for the upper ceiling, clearly labelled as non-deployable. It is not a valid visual baseline.

All methods must use the *same corpus, question set, top-K size and final set budget*. Cache top-K retrieval results, with score, chart ID, method, image hash, model revision and index hash. Measure `Recall@K` for K ∈ `{10,20,50}`. The final pair-selector uses only these pools; do not allow the learned method to secretly pull ground-truth items from the full provenance store.

**Limitations to record:** low-resolution vision encoders may fail on small axis text; captions/titles can shortcut dataset artifacts; no model should ingest hidden labels. Produce image-only and optional visible-text variants as distinct, transparently named experimental settings.

---

## 9. Pair compatibility: model, training, and evaluation

Train the **smallest useful learned operation-aware model first**, using cached frozen image embeddings rather than backpropagation through a large vision encoder. Include a query embedding and an operation descriptor derived *from question text*.

Suggested feature tensor, for query embedding `q`, chart embeddings `a,b`, and learned operation embedding `o`:

```text
concat([a, b, |a-b|, a*b, q, o]) -> MLP(256, dropout=0.1) -> logits
```

Also implement a symmetric formulation (mean/max of both chart orders, or two-order averaging) for operations where swapping `a,b` does not change validity. For directional ratio/difference, preserve order in the execution plan and test reversal semantics. A small bilinear head is an optional ablation. Use `torch.nn.BCEWithLogitsLoss`, an operation-balanced sampler and properly split positive/negative examples. Never use chart IDs/source families/mutation tags as direct classifier features.

**Training data:** valid pairs, invalid one-facet twins, wrong-entity/time topical negatives, easy irrelevant pairs and **difficult valid examples** (e.g., display scale changes that do not affect composability). Sample pair labels within the same split; never create negative pairs that are secretly compatible for the question. Store precise `reason_code` distributions. Avoid duplicate nearly identical pairs dominating the loss.

**Implementation:** `python -m chord.cli train-pair --config ... --resume <optional>`; full training and inference must be deterministic when possible, checkpointed and able to run on one A100. For a very small data sample, training must also execute on CPU for tests. Use small batch sizes first, verify peak memory and training throughput. Save exact seed, dataset hash, encoder revision, optimizer/scheduler state, best development checkpoint and calibration threshold. Do not choose thresholds based on the final test fold.

**Pair metrics:** AUROC, AUPRC, class-balanced F1, calibration/ECE, precision/recall at fixed threshold, and results by operation, mutation type and source family. Evaluate the strict held-out source split and the style-holdout suite separately. A classifier that only recognizes rendering-family shortcuts is not a successful result.

Optional after a good frozen baseline: add OCR-derived *visible* features or a small learned facet head (`entity`, `measure/unit`, `time`, `transform`, `chart type`). Only then evaluate SigLIP2 partial fine-tuning or ColQwen frozen features. Check the remaining authorized account hours before suggesting any large model run.

---

## 10. Composable evidence-set selection

Implement `select_evidence(query, candidate_chart_ids_and_relevance, pair_model, budget=2)`.

For **two-chart** questions and K=50, exhaustive enumeration is only `50 × 49 / 2 = 1,225` unordered candidate pairs; use exact pair enumeration rather than prematurely implementing an approximate graph-search algorithm. Compute a transparent score, for example:

```text
score(q, i, j) = alpha * relevance(q,i)
               + alpha * relevance(q,j)
               + beta  * calibrated_compatibility(q, op(q), i, j)
               - gamma * redundant_duplicate_penalty(i,j)
```

The concrete scale and weights are chosen on **development data only** and saved. The compatibility score must be meaningful on the same query; model probability and an alignment label are distinct. If the learned model only gives a probability, do not fabricate predicted alignment keys; implement a separately assessed heuristic or classifier for alignment fields, or explicitly report edge-only composability and label full Alignment-F1 unavailable in that model version.

Return a structured selection record: query ID, selected chart IDs, relevances, pair compatibility score, operation estimate, predicted alignment evidence, and selection latency. Never consult gold charts/validity while ranking; only an isolated evaluation module may use the oracle. If no pair passes threshold, allow an explicit abstention with transparent metrics rather than silently choosing gold evidence.

**Upper bound:** oracle compatibility on precisely the same top-K candidate pool and final budget. If no correct gold set exists in top-K, count it as a candidate retrieval failure. Later, implement 3–4-item graph selection, bridge recovery and query-conditioned expansion, but do not block initial validation.

---

## 11. Evaluation: rigorous and reproducible

Implement one evaluation pipeline for every method. The output is a row per question with all predictions and oracle judgments; summary metrics derive from these rows.

Mandatory metrics:

- `gold_chart_recall@K` and **candidate-stage perfect gold-set recall@K**;
- perfect gold-set recall in final `B=2` (and `B=3` only as a secondary budget comparison);
- set precision / recall / F1 where an unambiguous reference set exists;
- **strict composable success**: returned evidence actually satisfies question-specific operator, entities, years, measure semantics, conversions and any required ordering under the independent provenance/program oracle; it is **not enough** to output a predicted graph edge;
- edge-validity classification metrics and *alignment field* precision/recall/F1 (only for fields actually predicted by the model);
- invalid-twin selection / twin-confusion rate;
- oracle-compatible selection ceiling at identical top-K;
- latency (after warm-up), encoding throughput, training GPU-hours and peak GPU memory;
- per-operation, per-source-domain and per-negative-facet breakdown;
- 95% paired bootstrap intervals, clustering by source lineage when sample size permits. Report limitations if source groups are too few for credible intervals.

**Key experiments (same candidate pools and budgets):**

A. independent top-2 relevance;
B. relevance + oracle pair compatibility (upper ceiling);
C. relevance + learned compatibility;
D. learned compatibility trained **without** invalid twins;
E. learned compatibility trained with twins, plus valid lookalike controls;
F. optional rule-based OCR/visible-text compatibility;
G. optional frozen reader QA after the main retrieval metrics are credible.

Run an adversarial-load sweep varying the fraction/number of planted twins at evaluation time. Guard against data leakage by generating twins only from already split source lineages, not by splitting after twin generation. Do not tune models on test errors. Keep negative examples valid even when chart displays differ only superficially.

**Statistical integrity:** record all tested variants, avoid cherry-picking seeds, publish counts and intervals alongside rates, and label all plots with exact sample counts. The core visual comparison is strict composable success and twin-confusion, not only Recall@K.

**Failure taxonomy:** missing gold chart from candidate top-K; wrong operation parser; unreadable axis/legend text; measure/unit misunderstanding; temporal or entity mismatch; valid pair rejected; invalid twin preferred; alternate valid evidence unannotated; oracle-label ambiguity; reader error despite correct evidence.

---

## 12. Jobs, checkpointing, and handoffs

Implement lightweight orchestration that works locally and on Slurm. `--dry-run` must print the requested walltime/resource plan, total planned usage by owner, output artifacts, and a budget warning before committing expensive work.

Required scheduler utilities:

- `chord.cluster.budget`: `BudgetWindow(owner, limit_hours=16)` and `BudgetLedger` to sum known consumed time, reserve ~2 h, validate any new request, and flag unknown renewal status. Do not assume that the project's ledger overrides scheduler reality.
- `chord.cluster.checkpoint`: atomic, restartable save/load for model states and deterministic shard progress; graceful `SIGTERM` best effort and independent periodic checkpointing.
- `chord.cluster.handoff`: writes/verifies SHA-256 artifact manifest, last completed step/shard, exact resume command and account-owner attribution.
- `chord.cluster.profiles`: measure actual throughput for image embedding, CPU rendering and optimizer steps.
- `chord.jobs`: subcommands `encode`, `train-pair`, `evaluate`, `handoff` and `budget-report` reusing existing library APIs.

Provide two **site-editable** Slurm examples (only if the target environment uses Slurm): one encoding job and one training job. Use one GPU, `--nodes=1`, `--cpus-per-task` no more than 32, and **`--time=14:00:00` or a shorter site limit**, plus signal/checkpoint handlers when supported. Make clear that partitions, accounts and GPU scheduling flags are site-dependent. `logs/` must exist *before* calling `sbatch`, because Slurm may open the output path before executing the script. Do not make Slurm required for ordinary unit tests.

An example submission envelope:

```bash
mkdir -p logs
# Only the owner of this authorized account should submit the job.
sbatch scripts/slurm_encode.sh
```

Ensure `python -m chord.cli ... --resume` can recover from any completed shard/periodic checkpoint even when the scheduler kills the process. Verify this with a test that deliberately interrupts after a few shards/steps and checks that resumed output is identical (within documented numerical tolerance) to an uninterrupted run.

---

## 13. Required phases and exact completion gates

### Phase 0 — Repository bootstrap and infrastructure verification

**Implement:** package, CLI, config parser, deterministic seeds, schemas, logging and hash utilities, CPU fixture generator, environment/setup docs, cluster quota config, budget unit tests, a model-independent evaluation skeleton.

**Complete when:** `pytest -q` passes CPU tests and `python -m chord.cli smoke --offline` produces a small known dataset/question/evidence validation report with no network or A100. A test covers the 16-hour quota: 10h + 4h allowed, 10h + 7h rejected, and no implicit reset.

### Phase 1 — Data normalization, rendering and verified questions

**Implement:** WDI ingest with caching, normalized tables, deterministic renderer, private/public chart schemas, operation-dependent validator, twins, question program executor, lineage split checks.

**Complete when:** at least 100 real-source or offline-fixture charts can render with provenance; 30+ questions execute and independently round-trip; all selected negative twins fail for justified reasons; valid log-axis/convertible-unit examples remain valid; no twin lineage crosses splits.

### Phase 2 — Baselines and candidate-pool cache

**Implement:** BM25, frozen SigLIP2 feature cache, image-query retrieval, top-K export, oracle perfect-recall ceiling, run manifest, measured throughput and memory. The first A100 slot should not begin until scripts and input manifests are tested on a small fixture.

**Complete when:** a reproducible retrieval command outputs sorted top-K IDs/scores for every question; a frozen model revision and dataset hash are recorded; the evaluator distinguishes candidate failures from selection failures. The next member can load immutable artifacts without rerunning image encoding.

### Phase 3 — Trained compatibility model

**Implement:** pair label builder, pair feature cache, sampler, small MLP, checkpoint/resume, model prediction, calibration and per-type evaluation.

**Complete when:** training executes end-to-end on a small CPU fixture and, when legitimately available, a single A100; checkpoints restore; development metrics are measured; no private provenance enters image-only inference.

### Phase 4 — Full preliminary CHORD-Lite evaluation

**Implement:** exhaustive top-K pair selector, relevance-only and learned comparisons, oracle compatibility ceiling, ablations with/without hard twins, uncertainty estimates, plots, errors and a deterministic demo.

**Complete when:** `scripts/reproduce_preliminary.sh` rebuilds final metric tables and figures from pinned inputs/artifacts without hidden API calls. The report includes the exact test counts, success/failure cases, throughput and GPU-hour accounting. If the learned model fails to improve performance, report it faithfully and preserve the dataset/diagnostic contributions.

### Phase 5 — Research-grade follow-ons ONLY after preliminarily complete

**Stage A:** Add ColQwen frozen comparison; train supervised query/facet representations (entity, unit, time, transform, chart type), `L_rel`, `L_facet`, `L_pair`, and test encoder LoRA/QLoRA only with a new measured budget.

**Stage B:** Extend to genuine 3–4-chart and bridge-required tasks, learned query requirements, graph expansion, listwise set loss, controlled restoration, and additional real-chart annotations.

**Stage C (optional):** machine-checkable frozen reader evaluation/reward and small selector RL; attempt only if new A100 access, compatibility gains, and reader feasibility have been demonstrated. Never presuppose that a 7B reader plus retriever fits one A100.

---

## 14. Automated tests the project must include

At least the following automated tests are required. Keep tests fast and CPU-only by default; optional integration/GPU tests must be explicitly marked and skipped gracefully when their prerequisites are absent.

- `test_worldbank_parsing`: pagination, missing values, regional aggregation filtering and indicator metadata;
- `test_normalized_schema`: unique `(entity,time,measure)` keys, units, source IDs, date sorting;
- `test_deterministic_render`: same input/hash/seed produces identical specification and stable image hash within the pinned environment;
- `test_twin_labels`: invalid missing requested time; invalid wrong denominator; **valid** log-scale display variant; **valid** convertible percent/fraction variant;
- `test_executable_question`: true gold answer is computed and reverified from data, not copied from a template;
- `test_alternate_evidence`: ambiguous multiple-valid evidence is detected or recorded;
- `test_group_splits`: source lineage, chart parents, twins and derived subsets stay together;
- `test_public_feature_policy`: attempt to access hidden provenance from retriever/selector input fails explicitly;
- `test_gold_candidate_ceiling`: no selector can receive gold charts not present in top-K without an explicit retrieval expansion;
- `test_pair_symmetry`: operation-specific symmetric/asymmetric cases handled correctly;
- `test_strict_composability`: a topical but wrong-year pair does not pass, even if the learned predictor gives a high edge score;
- `test_metric_numerical`: hand-computed small fixture with known recall, F1, twin confusion and exact-set outcome;
- `test_group_bootstrap`: resample source groups, not independent twins;
- `test_checkpoint_resume`: resumed encoding/training does not repeat completed shards or lose optimizer/step state;
- `test_budget_window`: one account capped at 16 hours across all recorded jobs, reserve warnings, no presumed automatic quota reset;
- `test_handoff_manifest`: hash mismatch or incomplete artifact causes a validation error;
- `test_end_to_end_smoke`: small question -> images -> retrieval -> pair selection -> independent oracle judgment -> JSON report.

Do not assume perfect deterministic GPU math across all CUDA versions; record tolerances and hardware differences. Prefer property tests and seeded fixtures where useful.

---

## 15. Experiment artifacts, figures and documentation

Build a machine-readable experiment ledger (CSV or Parquet) with: experiment ID, owner, Git SHA, data hash, code/config hash, source family and train/dev/test sizes, seed, input modality, encoder/model revision, number of training pairs, candidate K, selected B, training/encoding time, allocated GPU-hours, peak GPU memory, per-operation and overall metrics, confidence intervals and prediction path.

Write:

- `README.md`: installation, source downloads, legal/license notes, data generation, GPU requirements, offline smoke-test, running baselines/compatibility training/evaluation, cluster constraints and checkpoint recovery;
- `reports/dataset_card.md`: origins, license, chart count, split rules, provenance definition, label-verification method, examples, alternative evidence and limitations;
- `reports/model_card.md`: training data, model inputs, prohibited hidden features, architecture, checkpoint format, model provenance, CPU/GPU needs and known weaknesses;
- `reports/preliminary.md`: research questions, baselines, measured results, statistical uncertainty, negative findings, ablations, failure analysis, compute accounting and next steps;
- `reports/figures/`: (i) architecture, (ii) valid vs topical-incompatible example, (iii) success vs twin density, (iv) failure by facet, (v) measured cost/performance, each with source data or plotting script.

The presentation package should give a short *live or recorded* example showing the question, relevant candidate charts, independent top-2, CHORD-selected pair, score decomposition, and executable oracle judgment. Keep at least 6–10 representative errors; do not show only successes. Report all methods at identical K/B budgets and the candidate oracle ceiling. Reproduce plots with a documented command.

---

## 16. Immediate implementation request: begin with these tasks

Implement the following **first**, before any large GPU job:

1. Inspect `main.tex` and `CHORD_implementation_plan.md`, reconcile project naming and confirm their presence.
2. Create the proposed package/repository skeleton and a `README.md` with working CPU-only setup instructions.
3. Write the schemas, private/public retrieval view, taxonomy and program executor.
4. Create a **tiny synthetic in-memory two-measure, three-country, five-year numeric fixture** requiring no download. Include one valid pair and at least three hard counterfactuals.
5. Implement renderer and reproducible image manifest for the fixture.
6. Implement a pure-CPU lexical/deterministic dummy retriever and an oracle compatibility selector so that one complete question goes from `question -> top-K chart IDs -> selected chart pair -> independent oracle success/failure`.
7. Implement all fundamental tests for alignment correctness, source-group splitting, lineage, oracle separation and the 16-hour per-account budget.
8. Run the fixture tests and show exact commands/results. Only then proceed to public World Bank downloading, actual SigLIP2 feature encoding and trained pair model.
9. Save the implementable milestones in `IMPLEMENTATION_STATUS.md` with tested/untested items, current artifact hashes, the next concrete coding tasks and blockers. Update it after each phase.

**Minimum offline reproduction command to support early:**

```bash
python -m chord.cli smoke --offline --seed 42 --output-dir runs/fixture
pytest -q
```

**Target preliminary reproduction command (implement when the corresponding pipeline exists):**

```bash
bash scripts/reproduce_preliminary.sh
```

The latter must consume immutable, verified chart/question manifests and cached model results; it should not silently spend GPU budget or redownload huge models. Provide a separate intentional command for a new training run.

### Finish-of-task response format for the coding agent

After each significant implementation iteration, concisely state:

1. **Implemented:** actual files/modules and key behaviors.
2. **Validated:** exact commands and genuine pass/fail results.
3. **Artifacts:** reproducible paths and hash/run IDs, not invented URLs.
4. **Compute used:** observed CPU/GPU hours, account owner and remaining 16-hour budget (or `not measured/not allocated`).
5. **Next gate:** one specific implementable phase, not a general wish list.
6. **Research risks:** unresolved label quality, leakage, hardware, dataset licenses or metric validity.

**Overall success condition:** deliver a complete, reproducible ChartLake-Lite + CHORD-Lite demonstration that can scientifically test independent relevance retrieval against trained composability-aware set selection on held-out source data, within the **actual authorized 16-hour-per-member account windows**. A correct negative result is acceptable; fabricated improvements or non-executable infrastructure are not.

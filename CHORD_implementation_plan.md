# CHORD: Step-by-step implementation and experimental plan

**Planning date:** 22 October 2026  
**Team:** four researchers  
**Resources:** four members can each request one compute node with an assumed single NVIDIA A100 GPU and 32 CPU cores, but **each member has a 16-hour access window**. Until the cluster confirms whether those windows renew and whether accounts may run concurrently, budget **at most 16 node-hours per member and 64 aggregate A100-hours across all four accounts for one rotation**. A100 memory (40 versus 80 GB), reservation/queue behavior, RAM, storage and scheduler configuration must be verified.  
**Primary milestone:** substantial preliminary research demonstration within a proposed six-week cycle (22 October–3 December 2026).  
**Extended scope:** a supervised research system by approximately January 2027; full eight-month proposal horizon through May 2027.

## Executive decision

Build **ChartLake-Lite + CHORD-Lite** first: a provenance-preserving chart generator; strictly verified chart-pair compatibility and adversarial twins; executable two-chart questions; frozen image/text retrieval baselines; a trained operation-aware compatibility classifier; graph/beam or greedy evidence-set selection; and controlled retrieval evaluation. This is the smallest system that actually tests the research hypothesis.

Do **not** make a 2–3B visual backbone, end-to-end Gumbel selection, a 100k–500k corpus, 1–2k human-labeled real questions, or GRPO prerequisites for the first demonstration. These remain in the proposal as later research objectives. Their absence from a course-stage deliverable is not a failure of scope.

The uploaded `main.tex` retains the proposal's staged losses (relevance, facet, pair, listwise set selection, optional RL) and October 2026–May 2027 horizon. It still specifies RTX 5090/DGX Spark hardware; the implementation below supersedes those old resource assumptions with your four-node A100 constraint.

## 1. Scope and acceptance tests

### Preliminary deliverable (recommended hard requirement)

- **ChartLake-Lite stretch scale**: target 4,000–8,000 original chart images, 4,000–12,000 additional counterfactual images, and 1,500–3,000 executable questions with gold sets and typed alignments. Start with 200–500 end-to-end samples; use **2,000–4,000 rendered charts and 300–800 verified questions as the conservative 64-GPU-hour preliminary target**, and scale toward the larger figures only if CPU/rendering capacity, measured encoding throughput, and renewed access allow it. Counts are targets, not promises; quality overrides volume.
- **Operations**: compare a common value or a change over a period; calculate cross-chart difference/ratio after semantic unit checks; align trends. Start with exactly two evidence charts. Include at least one held-out subtype of transform or chart style, and 20–50 hand-reviewed edge cases. Add three-chart bridge cases only when two-chart operations are reliable.
- **Baselines**: BM25/OCR or caption text retrieval; frozen SigLIP2 text–image retrieval; top-2/top-3/top-k independent selection; an oracle-metadata selector *as an upper bound only*.
- **Learned method**: cached frozen visual embeddings + a supervised pairwise operation-conditioned MLP/bilinear head; query rule parser for typed template questions; small graph-based set selector. Optional SigLIP2 LoRA/fine-tuning if the classifier overfits or ignores units.
- **Evaluation**: held-out source groups, known chart-twin groups, Recall@K, exact-set and perfect gold-set recall at a fixed budget, true composable success, alignment F1, twin-confusion rate, latency, and ablations of pair score and counterfactual training.
- **Presentation**: reproducible command, demo visualization of good/bad chart sets, 1–2 charts of metric differences with confidence intervals, 6–10 failure cases, experiment manifest and model checkpoint. No improvement should be claimed until demonstrated.

### Research-grade completion (after the preliminary milestone)

- Frozen ColQwen2 late-interaction baseline; learned visual facet-slot adapters with auxiliary facet losses; image-encoder LoRA if worthwhile.
- Learned query requirement prediction; operation-specific heads; listwise set training; optional differentiable selection; restoration for bridge evidence.
- 50k–150k synthetic chart benchmark target (the proposal suggests 100k–500k training charts, but compute and labels should determine actual scale), real-chart adaptation and test track, strong derender-then-join baseline, reader QA, rigorous time/memory evaluation.
- GRPO / reader-reward only if essential supervised research is complete and remaining compute supports controlled comparison.

## 2. Four-person responsibilities and dependency graph

Assign *roles* rather than hardcode named people. Each member owns one code area, maintains its tests, and may submit at most one node job under their own authorized cluster access at a time; **coding ownership and the four 16-hour compute windows are separate**. Cross-member checkpoint handoffs use approved shared storage, with account owners submitting only their own jobs.

| Role | Owner responsibilities | Deliverable to next person | Typical compute |
|---|---|---|---|
| A — Data/provenance | source download, table normalization, renderer, twins, licensing, splits | immutable chart and provenance files | 16–28 CPU workers; GPU normally not needed |
| B — Questions/benchmark | taxonomy, executable question programs, gold alignment, validator, evaluation scripts | JSONL question instances + trusted metrics | CPU; optional small GPU for reader evaluation |
| C — Visual retrieval | SigLIP2/ColQwen2 baselines, OCR/text baseline, embedding cache, candidate index | top-K scores and chart embeddings for all splits | one A100 during batch encoding/training |
| D — Compatibility/selection | pair labels, operation-conditioned model, set search, ablations, integration/demo | scores, final evidence sets, checkpoints | one A100 for pair or facet training; CPU for selection |

Roles B and D must jointly sign off taxonomy and negative-label semantics. A and B jointly test the data contract before C/D train. A rotating integration lead reviews merged datasets/checkpoints and evaluation runs each week.

**Dependency path:** raw tables -> normalized data -> chart records and provenance -> verified questions and twins -> splits -> embeddings and candidate pools -> pair training -> set selector -> metrics and demonstration. Run independent work in parallel: A builds sources while B defines programs; C implements baseline API on a 100-chart fixture while D implements an oracle-compatibility selector and unit tests.

## 3. Data: verified download locations and prioritization

**Phase 1 sources (actually needed):**

1. **World Bank World Development Indicators**, official API documentation: https://datahelpdesk.worldbank.org/knowledgebase/articles/898581-api-basic-call-structures . Example direct JSON request: https://api.worldbank.org/v2/country/all/indicator/SP.DYN.LE00.FE.IN?format=json&per_page=20000 . Pair with `SP.DYN.LE00.MA.IN` for female–male life-expectancy comparisons. Other indicator ideas: `NY.GDP.PCAP.CD`, `SP.POP.TOTL`; choose exact measures and units from indicator metadata before generating questions. No API key required. Download/cache both values and definitions. Alternatively official zipped CSV is supported via `downloadformat=csv`.
2. **Our World in Data Grapher**, official API guide: https://docs.owid.io/projects/etl/api/chart-api/ . Download example https://ourworldindata.org/grapher/life-expectancy.csv and accompanying https://ourworldindata.org/grapher/life-expectancy.metadata.json (or `.zip` package). The documented `Entity`, `Code`, and `Year`/`Day` fields make entity-time joins relatively straightforward. Check license and per-indicator redistribution restrictions; an overall API documentation CC BY license does **not** imply every underlying dataset is unrestricted.
3. **Eurostat**, official Statistics API docs: https://ec.europa.eu/eurostat/en/web/user-guides/data-browser/api-data-access/api-detailed-guidelines/api-statistics . Useful for an independent source/domain and richer time and unit taxonomy; unnecessary for the first 200 examples.

**Existing chart retrieval/QA baselines and stress tests (do not mislabel as composability ground truth):**

4. **ChartFinder / CRBench**: https://github.com/Evanwu1125/CRBench ; public Hugging Face assets: https://huggingface.co/datasets/lutaoyan/CRBench . The project reports 21,862 charts and 326 text-to-chart queries; HF lists total repository size around 4.66 GB. Useful for single-chart retrieval sanity checking and real-world image encoder transfer, **not** as ready-made pair labels.
5. **MultiChartQA-R**, especially its `benchmark-extended/` retrieval stress split: https://github.com/tomatoyuan/MultiChartQA-R . The repository reports 101 multi-chart articles and 1,212 extended QA instances. Inspect fields and annotation granularity before converting to CHORD evaluation; do not assume typed cross-chart alignment labels exist.
6. **MultiChartQA**: https://github.com/Zivenzhu/Multi-chart-QA . Helpful for chart reasoning examples but not an open-book chart-set retrieval benchmark without re-indexing.
7. **ChartQA**: https://github.com/vis-nlp/ChartQA . Single-chart reading/QA sanity checks only.

**Later-stage structured sources (not needed for the preliminary proof of concept):**

8. **Spider 1.0**: https://yale-lily.github.io/spider and official dataset ZIP https://drive.google.com/file/d/1403EGqzIDoHMdQF4c9Bkyl7dZLZ5Wt6J/view . Contains SQL and SQLite relational databases useful for bridge cases. Its documented distribution license is CC BY-SA 4.0; verify attribution/share-alike obligations before chart redistribution.
9. **BIRD SQL**: https://bird-bench.github.io/ (official train/dev downloads and Mini-Dev link). Large databases increase schema complexity; first evaluate feasibility with Mini-Dev: https://github.com/bird-bench/mini_dev . Full BIRD is roughly 33 GB of databases, unsuitable as a day-one dependency.
10. **BEAVER**: https://github.com/beaverbench/beaver ; dataset pages https://huggingface.co/datasets/beaverbench/beaver-table and https://huggingface.co/datasets/beaverbench/beaver-query . **Hugging Face gated acknowledgement/login is required** for these resources, and full executable databases may need separate setup. Consider for later join-heavy scenarios.
11. **MultiModalQA**: https://github.com/allenai/multimodalqa . Includes text, tables, and diverse images, *not automatically chart-to-chart examples*; it is lower-priority than the above.

Use pinned snapshots with SHA-256 manifests; never have each of four jobs download independent unpinned copies. Record source URL, retrieval date, source license, original publication, dataset/indicator ID, and transformations. Validate whether individual sources permit derivative chart redistribution.

## 4. Implementation steps and exact interfaces

### Step 0 — Repository, cluster and reproducibility bootstrap (days 1–2)

1. Create a private shared Git repository, issue board, and dataset registry. Suggested tree:

```
chord/
  configs/{sources,render,training,eval}/
  src/{ingest,normalize,render,provenance,twins,questions,validate}/
  src/{retrieval,facets,compatibility,selection,metrics,reader}/
  scripts/{download,generate,index,train,evaluate}/
  tests/{fixtures,unit,integration}/
  data/{raw,normalized,charts,questions,manifests}/
  artifacts/{indexes,checkpoints,predictions,reports}/
  demos/
  pyproject.toml
  README.md
```

2. Verify scheduler type (`sinfo`, `squeue`, `sbatch` if Slurm) and account-specific quotas; verify A100 type/memory (`nvidia-smi`), filesystem paths, memory, network, batch walltimes and preemption. Write the actual capacity in `configs/cluster.yaml`.
3. Pin a tested environment (Python 3.11, PyTorch with cluster-supported CUDA, transformers, accelerate, datasets, huggingface_hub, peft, bitsandbytes if used, numpy, pandas, pyarrow, matplotlib, plotly, Pillow, scipy, scikit-learn, faiss-cpu, sentence-transformers, pytest, MLflow or Weights & Biases). Use a lock file or conda environment export; do not indiscriminately `pip install -U` on shared jobs.
4. Agree that raw source data is read-only, generated artifacts use content-hash/version keys, random seeds are recorded, and GPUs are not used to generate simple plots.
5. Create a 100-chart deterministic fixture and tests in CI/local CPU. Freeze the data schema *before* large-scale rendering.

### Step 1 — Lock the operational taxonomy (days 1–4)

Define compatibility **conditional on operation and query**, rather than treating it as generic chart similarity. For preliminary experiments, implement: 

- `aligned_comparison`: same entity keys and matching time point/window, measure units compatible with requested comparison.
- `change_comparison`: endpoints available for both charts; both represent compatible changes (e.g., percentage-point differences if percentages, percent changes if specified).
- `difference_ratio`: matching entity/time keys; explicit dimensional constraints on ratio or difference; known unit-conversion semantics.
- `trend_alignment`: matching enough overlapping timestamps, with an explicit aggregation/interpolation policy.
- `bridge`: a third chart supplies a verified key mapping (later milestone).

Distinguish **alignment validity** from **numerical extractability**: two charts can be mathematically alignable but too low-resolution to answer accurately. Maintain a `composability_status` (valid/invalid/ambiguous), reason code, required facets, and machine-readable alignment plan. A negative must break a *required* property for the actual question. Merely switching a linear axis to log may not invalidate underlying data comparability; convertible currencies are not necessarily incompatible; monthly/quarterly series may be compatible if aggregation is specified. Do not automatically declare every visual twin negative.

### Step 2 — Normalize and register source tables (days 2–7)

Write adapters returning a common long-form layout: `source_id`, `dataset_id`, `entity_id`, `entity_label`, `timestamp`, `measure_id`, `value`, `unit`, `unit_dimension`, `aggregation`, `denominator`, and `provenance_uri`. Normalize years and dates in UTC or explicit calendar/year type. Preserve metadata and distinguish `percent`, `percentage_point`, and `fraction`. Canonicalize country codes, but retain original aliases and original source labels. Exclude non-country aggregates when a question says "country". Enforce duplicate-key policy, NaN handling, and sensible minimum overlap (e.g., 5 contiguous annual observations for a trend task).

Write normalization tests for duplicates, conversions, time ordering, metadata completeness, out-of-range values, and numerical join consistency. Keep the unmodified source snapshots.

### Step 3 — Build a deterministic provenance-preserving renderer (days 3–10)

Use Matplotlib first; introduce Plotly/Vega-Lite only after reliable provenance. Render line and grouped-bar charts, at 768–1024 px wide, with legible ticks, axis/legend annotations and labels. Randomize line styles, font families, canvas ratios, palette, date formats, legend locations, tick density, and title/caption presence. Store PNG/WebP and `render_spec.json`. Create `chart_id` as a hash of source table, filter, measure, transform, rendering seed and renderer version.

A chart record should include, at minimum:

```json
{
  "chart_id": "c_0000123",
  "image_path": "charts/c_0000123.png",
  "split_group": "source_family_04",
  "source_id": "world_bank",
  "table_id": "indicator_SP_DYN_LE00_FE_IN",
  "measure_id": "female_life_expectancy",
  "unit": "year",
  "unit_dimension": "duration",
  "entities": ["FRA", "DEU", "ESP"],
  "time_start": 2000,
  "time_end": 2020,
  "granularity": "year",
  "transform": "none",
  "normalization": "none",
  "render_seed": 142,
  "data_ref": "tables/c_0000123.parquet"
}
```

The record's provenance fields are training labels and an oracle evaluator only. The *main vision retriever* receives the rendered image and optional caption, **not hidden source IDs or perfect metadata** at test time. Explicitly report any OCR, metadata, or title inputs supplied to any individual baseline.

### Step 4 — Produce controlled twins with sound labels (days 6–12)

For each chart create 1–2 initial counterfactual variants, increasing toward 1–4 only after inspection. Single-facet mutations: shifted/non-overlapping time window; disjoint entity subset; percent vs fraction with **no provided conversion** when query demands particular units; per-capita vs absolute with no population denominator available; cumulative vs interval flow when no differencing can be performed; mismatched measurement definitions; different currency/year basis when the query requires strict like-for-like amounts.

Treat log-axis changes as a visual-domain stressor, **not automatically a non-composability negative**; likewise, a simple scaling may be convertible. Use a machine validator to compare each original/twin against the same query and operation. Accept a twin as a hard negative only if the validator says the gold program becomes undefined or changes semantics; log its reason. Some valid twin variants should be retained as **hard positives** to prevent the model from learning simplistic keyword rules.

Keep original and all twins in the same train/dev/test fold. Generate both positive and negative pairs from different source rendering templates to avoid learning accidental style identity.

### Step 5 — Generate executable queries and alignment plans (days 7–15)

Represent each question by a structured program first, then verbalize it. Start with deterministic templates and 10–20 paraphrases, not expensive VLM question generation. Generate two-chart tasks with 2–5 entities and one common time range. For each program:

1. choose a source family and two distinct measures of the correct type;
2. verify matching entity and time availability with exact underlying data;
3. compute the numerical target in pandas/SQL;
4. generate a precise question that requires both measures and exactly the intended evidence;
5. record the two gold chart IDs, relation type and join attributes;
6. rescore with the independent oracle interpreter and reject non-unique/ambiguous answers;
7. plant one or more hard twins and unrelated topical distractors in the corpus.

Example record:

```json
{
  "question_id": "q_000042",
  "question": "Which country has the largest female-minus-male life-expectancy difference in 2020?",
  "operation": "difference_ratio",
  "requested_measures": ["female_life_expectancy", "male_life_expectancy"],
  "gold_chart_ids": ["c_female", "c_male"],
  "alignment": {
    "entity_key": "ISO3",
    "time_key": "year",
    "year": 2020,
    "unit": "year",
    "expression": "female - male"
  },
  "gold_answer": "<calculated and stored by executor>",
  "adversarial_chart_ids": ["c_male_bad_window"],
  "split": "train"
}
```

Do not assume that every question uniquely requires both charts: another chart may already contain the difference. The benchmark generator must avoid such alternate shortcuts in the initial controlled pool, or store multiple minimal sufficient evidence sets. The answer is computed from source data, not from a generated explanation.

### Step 6 — Make leakage-resistant splits (days 10–15)

Split by underlying source tables / indicator families / domain groups, not randomly by image. All style variants, windows, subsets and twins of a source lineage must remain in the same split. Proposed target 70%/15%/15% groups where enough independent groups exist. For a stronger additional holdout, train on one public-data source family and test on a different one; separate zero-shot and adapted experiments. Reserve new rendering styles and chart types for an additional generalization suite; this is distinct from source-domain holdout.

Do not split after seeing results. Version the manifest and publish leakage checks with hashes of source rows, chart specs, and lineage groups.

### Step 7 — Implement evaluation BEFORE the learned retriever (days 10–16)

Implement `evaluate.py` once, used for all methods. Two-stage evaluation: first candidate-pool retrieval `K ∈ {10,20,50}`; second final set budget `B ∈ {2,3,4}`. Never attribute a poor result to the selector if the needed gold chart is absent from top-K.

Required metrics:

- Gold chart recall@K of initial retriever; **oracle selector ceiling** = fraction of queries for which all gold charts are in top-K.
- Perfect gold-set recall@B = fraction with every gold evidence chart in the selected B.
- Set precision, recall and F1 (report when redundant extras are returned).
- **Strict Composable Recall@B** = gold evidence coverage plus *correct operation-typed edges and alignment keys* verified from provenance. Mere predicted graph connectivity is insufficient.
- Alignment precision/recall/F1 per `entity_key`, `time_key`, `unit`, and required transform/operation facets. Separate edge existence and edge correctness.
- Twin-confusion rate = fraction of trap queries whose selected set includes an invalid planted twin instead of necessary valid evidence.
- Paired bootstrap 95% confidence intervals across source groups (cluster bootstrap if enough groups) and per-operation stratification.
- Latency after warm-up, throughput, GPU-hours to train/index and index disk size.

Gold set comparison is only a proxy for true answerability if alternative evidence is possible. Document this limitation and add a held-out real case review.

### Step 8 — Establish strong but feasible baselines (days 10–21)

1. **Random and lexical**: random top-B, BM25 over visible chart titles/captions, and OCR text for image-only settings. Use the same metadata policy in methods being compared.
2. **Image–text model**: zero-shot SigLIP2 Base 256 (https://huggingface.co/google/siglip2-base-patch16-256), frozen; compute chart embeddings once and query embeddings on demand. This is the recommended visual MVP starting point.
3. **Hybrid**: normalized SigLIP2 similarity plus normalized BM25/OCR similarity; fit interpolation on validation only.
4. **Late-interaction visual**: frozen ColQwen2 (https://huggingface.co/vidore/colqwen2-v1.0-hf) as a strong later baseline and option for better visual tokens. This is more storage- and memory-intensive than SigLIP2; do not block the MVP on it.
5. **Oracle structural compatibility**: calculate selection from complete provenance. Label prominently as *upper bound*, never as a deployable image-only baseline.
6. **Derendering**: DePlot (https://huggingface.co/google/deplot) or equivalent chart-to-table plus explicit join checking as a later benchmark; extraction fidelity may dominate.
7. **Downstream visual QA**: Qwen2.5-VL-3B-Instruct (https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct) for limited same-reader comparisons on 100–200 questions, with generation temperature 0. Keep the executable data oracle distinct from the reader.

Cache `topk_{method}_{split}_{indexhash}.parquet` records. Use exact search for 20k charts if fast enough, otherwise FAISS. Run each method with identical pool and final budgets. Important: SigLIP2's low native image resolution can make axis text unreadable; freeze this limitation and compare OCR or higher-resolution alternatives rather than attributing all errors to composability.

### Step 9 — Train the first compatibility model (days 14–25)

Start small and use cached features. Input `(q_feature, chart_i_feature, chart_j_feature, optional OCR_feature)` where chart features come from a frozen encoder. Predict a probability for each operation and alignment label, using explicit pair-order symmetry where appropriate. A practical model is an MLP on `[e_i, e_j, |e_i-e_j|, e_i*e_j, q, op_embedding]` with a 256-dimensional hidden layer and dropout. Or use a bilinear compatibility head on projected embeddings. A binary cross-entropy objective with balanced hard negatives is adequate for the first experiment.

Sample positives matched by valid operation and intended query; negatives should include (a) invalid one-facet twin, (b) unrelated easy pair, (c) same-topic wrong entities/time, (d) confusing but still valid hard positive. Split by lineage before sampling pairs. Balance source domain and negative categories. Evaluate AUROC/AUPRC, macro-F1 per operation, and expected calibration error. Tune the decision threshold on validation only. **Do not train on hidden provenance fields** if claiming a vision-only model.

If frozen pooled embeddings fail to encode units/time, add OCR-derived *visible* fields or train a small facet prediction adapter. If results remain limited, LoRA-train a 2–3B class VLM/ColQwen architecture on an A100. On 40 GB cards, attempt 4-bit QLoRA with gradient checkpointing and batch 1–2 first; measure actual VRAM and image tokens before increasing. Do not assume a reader and retriever can jointly fit one GPU.

### Step 10 — Build the retrieval graph and selector (days 18–28)

Given query `q`, initial candidates `T_K`, and final cardinality limit `B`:

1. Compute individual relevance `r(q,c)` and keep top-K (e.g., K=50).
2. Parse question operation and facet requirements; in the MVP the verified template generator can provide deterministic parsing rules from *question text*, without passing hidden gold IDs/answers.
3. Score each of the `K(K-1)/2` unordered pairs (1,225 pairs at K=50) using the learned head. Apply a type-conditioned validity threshold.
4. Seed with high-relevance charts and construct candidate 2-chart sets. For 2-chart problems, enumerate all candidate pairs (at most 1,225): this is simpler, exactly optimal under a pair score, and better than greedy. For 3–4-chart problems, use beam search or greedy marginal gain plus a restoration pass.
5. Score a set using weighted relevance, operation-specific coverage, verified/predicted edge strength, a redundancy penalty and a cardinality penalty. Tune weights on validation; report sensitivity.
6. Emit `(chart_ids, typed alignment edges, uncertainty)` and a debugging trace of score components.

For a pair, an explicit first baseline is:

`score(i,j|q) = alpha*(r(q,i)+r(q,j)) + beta*logit(p_valid(i,j|q)) - gamma*redundancy(i,j)`.

Compare **independent top-2**, **relevance plus random edges**, **relevance plus oracle compatibility**, and **relevance plus learned compatibility**. The oracle gap localizes how much performance is lost to the learned compatibility estimator rather than the selection algorithm. For `B>=3` test whether all *required* plan edges are valid, not just one spanning-tree edge between topical charts.

### Step 11 — Reader and human check (days 22–34)

Evaluate a frozen VLM reader on exactly the same held-out questions and selected chart images. Use the same prompt, image budget, image resolution and decoder configuration for all retrievers. Compare oracle gold charts, baseline top-B, learned CHORD-B and oracle compatibility-B. On purely synthetic tasks, an executable gold-answer checker can grade numbers with documented tolerances; do not let the reader see gold answer, provenance, underlying tables, or generator template IDs. Report failure to extract values separately from failure to retrieve necessary charts.

Human-audit at least 50 generated samples covering every operation and twin class. Prefer 2 annotators on a subset to capture ambiguous composability judgments and revise taxonomy before scaling. For initial real transfer, assemble 30–100 licensed or internally evaluated naturally occurring chart pairs and annotate validity and type; call this a pilot, not a comprehensive real benchmark.

### Step 12 — Freeze a reproducible preliminary result (days 28–42)

Deliver a Git commit, environment lock, source snapshot manifest, dataset split IDs, evaluation scripts, fixed input queries, baseline model IDs, learned checkpoint and a `reproduce_preliminary.sh` pipeline. Export figures: pipeline, one pair of visually similar valid/invalid evidence sets, recall-vs-traps curve, performance table, 6–10 success/failure cases and processing-time chart. Save predictions for every example and inspect errors rather than showing only cherry-picked wins. Test the entire demo on a clean clone and one authorized node.

## 5. Six-week sprint calendar

| Dates (2026) | Primary work | Gate / artifact |
|---|---|---|
| **W1: Oct 22–28** | Confirm the 16-hour *per-user* accounting and ability to rotate; cluster checks, taxonomy, World Bank/OWID ingestion, 100-chart fixture, pipeline contracts, minimum reader demo | Verified schema, data provenance, unit tests, one end-to-end numerical question |
| **W2: Oct 29–Nov 4** | Renderer, counterfactual families, deterministic question factory, normalization | 500–1,000 vetted chart records, 200–400 valid executable questions |
| **W3: Nov 5–11** | Scale generator, leak-free splits, metric implementation, begin 16-hour Slots 1–2 for frozen embedding and text/OCR baselines | Frozen ChartLake-Lite v0.1 + baseline metric report |
| **W4: Nov 12–18** | Pair supervision and 16-hour Slot 3 training; compatibility audit; candidate-k ceiling | Valid vs invalid pair classifier, calibration, comparison with oracle compatibility |
| **W5: Nov 19–25** | CPU-ready set selector, 16-hour Slot 4 for targeted ablations/optional reader test, trap suite | CHORD-Lite results, error analysis, image demonstrations |
| **W6: Nov 26–Dec 3** | Robustness repeats, bootstrap intervals, integration, presentation and report | Reproducible preliminary deliverable and presentation-ready figures |

The November foundational gate described in `main.tex` becomes a concrete **Nov 4–11 chart-record/taxonomy/dataset version freeze**. If external deadline is earlier, use the fallback in Section 9.

## 6. Four rotating 16-hour A100 access windows: budget and execution policy

### 6.1 Correct compute interpretation

**Hard user clarification:** each of the four members has a **16-hour access window** to a node with one A100 and 32 CPU cores. The conservative planning envelope for **one rotation** is therefore **4 × 16 = 64 A100 GPU-hours / node-hours maximum** (and at most **2,048 allocated CPU-core-hours** if all 32 cores are actually used throughout; this is a capacity ceiling, not a usage estimate). Account windows are not assumed to renew automatically. The cluster's permitted concurrency, user-specific scheduling limits, precise billing granularity, whether queued time counts, A100 VRAM (40/80 GB), storage access and permitted checkpoint resumption must be checked before running any jobs.

**Elapsed time is different from allocation:** if all four accounts may execute in parallel, 64 GPU-hours could theoretically be consumed in about 16 elapsed hours, excluding wait and handoffs. If one node is available at a time and members rotate sequentially, using all four 16-hour windows takes 64 elapsed execution hours before queueing and transfers. Because dependencies mean later training needs earlier cached embeddings, schedule the four windows **by artifact readiness**; do not assume perfect concurrency. No shared login credentials, fictitious additional accounts, quota evasion or bypass of scheduler policy.

Treat **16 hours as the total budget for the account until an administrator confirms otherwise**, even if jobs are split into multiple shorter allocations. Running one 12-hour and one 4-hour job still uses the entire user's 16 hours. On each owner account, aim for at most **14 hours of deliberately scheduled compute** and reserve roughly **2 hours for startup variance, validation, safe checkpoint termination or a necessary restart**. For a single scheduled job, choose walltime under the site's strict cap (for example `--time=14:00:00` **only if explicitly permitted**); no sample job requests the full 16 hours.

### 6.2 Recommended first-rotation slot allocation

Roles describe software ownership; **slot owners are the authorized cluster-account holders**. They can run a teammate's published code and share the resulting artifacts, as permitted by local policy; they should not share credentials. Adjust the order if the cluster grants simultaneous slots, but satisfy the input readiness gate for each slot.

| Access owner / slot | Prerequisite | Planned productive node time | Output and handoff | Reserved buffer |
|---|---|---:|---|---:|
| **Member A — Slot 1, baseline encoding** | Chart fixture and frozen manifest | ~14 h (environment/profile 2 h; SigLIP2 batch embedding/index 10 h; integrity checks 2 h) | Versioned train/dev/test image and query embeddings, retrieval scores, speed profile | ~2 h |
| **Member B — Slot 2, complementary baseline** | Same manifest plus Slot 1 formats | ~14 h (profile 1 h; OCR/hybrid or higher-resolution baseline 10 h; evaluation 3 h) | Second baseline, frozen top-K pools, modality comparison | ~2 h |
| **Member C — Slot 3, compatibility training** | Cached embeddings, gold pair labels, held-out splits | ~14 h (profile 2 h; train short pair-model/seed sweep 9 h; calibration and export 3 h) | Pair checkpoint, per-operation probabilities, validation curves | ~2 h |
| **Member D — Slot 4, ablations/reader pilot** | Baselines, trained pair scores, CPU-complete selector | ~14 h (profile 1 h; no-twin and other targeted ablations 9 h; optional frozen-reader pilot and validation 4 h) | Locked ablation report and frozen-reader predictions where feasible | ~2 h |

**Important:** these rows are planning ceilings, not assumed runtimes. For a 2,000–4,000-chart preliminary dataset, frozen image embedding may finish sooner; transfer unused allocation to a useful preregistered test **on the same account and within its 16-hour budget**. Do not keep a GPU node running just to exhaust the quota. Conversely, if rendering/normalization is the bottleneck, use CPU-only resources outside GPU windows if legitimately available; otherwise account for those CPU tasks within the same 16 hours.

**Fallback if only 64 GPU-hours are ever available:** remain with 2,000–4,000 charts, a frozen SigLIP2 representation, cached features, a small pair MLP, simple exact pair selection and up to 800 verified two-chart questions. Drop ColQwen, large VLM fine-tuning, repeated multi-seed runs, costly reader QA and RL. A smaller fully verifiable experiment is better than an interrupted training run.

### 6.3 Account-window preparation, execution and handoff

**Before a slot starts (preferably off-GPU):** freeze the manifest and code commit, ensure all input artifacts are readable by its authorized owner, validate `--dry-run` on a CPU fixture, pre-stage model weights when access and license allow, inspect available disk space, and fill in `configs/cluster.yaml`. Create a task-specific `runs/<id>/` with `run.json` containing owner, source commit, dataset hash, input hashes, planned max hours, checkpoint interval and expected output paths. Confirm the next slot's owner can actually read shared artifacts.

**During the slot:** run a 200–500 chart or 100–300 batch profile first. Calculate `estimated_hours = remaining_examples / observed_examples_per_hour`, and reduce workload if the estimate exceeds remaining quota. Save resumable checkpoints **every 15–30 minutes or at most 500 optimizer steps, whichever happens first**, plus after completed embedding shards. Capture optimizer, scheduler, random-number-generator states and current shard/step cursor where applicable. Stage completed shards atomically (`.partial` then rename); skip verified shard hashes on restart. Collect VRAM, achieved throughput, elapsed time, node utilization, actual consumed allocation, output hashes and errors in a machine-readable ledger.

**Safe stop:** trap `SIGTERM`/the site's preemption signal if supported, stop starting new large shards with **at least 30–60 minutes before the access limit**, flush checkpoints, run manifest/hash validation and write a handoff note. Never assume a job continues after the user's 16-hour window ends; no promises about automatic renewal or requeue. Handoff comprises code SHA, dataset hash, last successful shard/checkpoint, exact resume command, observed consumption and remaining expected work.

**Between slots:** use workstation or legally authorized CPU-only processing for question program generation, oracle compatibility, exact pair enumeration, metrics, statistics, plots and documentation. Never occupy an A100 allocation solely for tasks not needing an A100 unless that is the only allowed compute route.

### 6.4 Job template: one node, maximum 14 hours planned

This is a **site-dependent example**, not a statement that the specific cluster uses Slurm or these partition flags. Set the shorter site walltime if it is below 14 hours. The `chord.jobs` entry point will be implemented in the accompanying engineering prompt.

```bash
#!/usr/bin/env bash
#SBATCH --job-name=chord_encode
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=14:00:00
#SBATCH --signal=B:TERM@600
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
mkdir -p logs
export OMP_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false
# Load only the locally approved Python/CUDA environment.
# Execute this as the actual authorized account owner, not by impersonation.
python -m chord.jobs encode \
  --config configs/baselines/siglip2.yaml \
  --manifest data/manifests/chartlake_lite_v1.jsonl \
  --run-dir runs/encode_member_a
```

`#SBATCH --signal` behavior varies by Slurm version and local policy. The job must still checkpoint periodically and work without this directive. Create `logs/` **before submitting `sbatch`**; the scheduler opens the output file before the script body runs. Preserve an equivalent non-Slurm shell/interactive command if the site does not support Slurm.

### 6.5 Throughput and storage estimation

Measure real throughput on the intended A100 image resolution. For encoding, use `remaining_images / (images_per_second × 3600)` to estimate hours, adding I/O and batching overhead. For training, time 100–500 actual optimizer steps and multiply by remaining steps; do not rely on raw parameter counts or brand-name GPU estimates. If the budget cannot accommodate encoding **and** evaluation, prioritize the frozen low-resolution baseline, then pair training, then ablations, then higher-resolution/VLM experiments.

For a 20,000-image corpus with ~100–500 KB/image, PNG/WebP storage alone is roughly 2–10 GB. Raw tables, rendered variants, cached embeddings and multiple model checkpoints add to this. High-dimensional visual token caches can be orders of magnitude larger than pooled SigLIP2 embeddings. These figures are dimensional planning estimates, not measured storage.

## 7. Stage A / B / C progression after the preliminary demonstration

**Stage A (December–January)**

1. Run a frozen ColQwen2 baseline and log candidate recall, representation cache footprint, and error by facet.
2. Add learned facet query slots from backbone feature maps: `entity`, `measure/unit`, `time`, `transform`, and `chart_type`.
3. Train provenance-derived facet heads only on training folds (categorical losses for units, transformations and granularity; set representation/pooling or multilabel heads for entities; span regression/classification for time) alongside pair losses.
4. Train `L_rel` (image–query InfoNCE), `L_facet`, and `L_pair`; first tune each weight using small pilot runs and compare to frozen embeddings + head. Beware in-batch negatives drawn from the same operation that might also be valid evidence.
5. Probe facet disentanglement, synthetic-to-real accuracy, and visual text legibility; ablate titles/captions, OCR and color/style shortcuts.
6. Only if necessary, LoRA or QLoRA the visual retriever; checkpoint aggressively. Two- or three-billion-parameter full VLM fine-tuning is not assumed feasible on a single A100.

**Stage B (January–March)**

1. Expand to 3–4-chart programs and explicit bridge needs.
2. Improve question-conditioned alignment parser (lightweight learned text classifier rather than gold generator metadata).
3. Add set-level listwise margin ranking: rank gold evidence set ahead of independent top-B and gold-with-twin replacement; enumerate corrupted candidate sets.
4. Use frozen/cached visual representations initially; train only set scorer. Compare learned listwise selector, greedy, beam, and exact enumeration for small B. Only then consider differentiable Gumbel top-k to backpropagate to the encoder.
5. Test a restoration step that can recover bridge charts absent from an initially selected set but **present in candidate pool**. If bridge charts fail top-K retrieval, modify candidate expansion (e.g., graph neighbors) and report expanded candidate budget fairly.
6. Evaluate on all held-out operations and a small verified real benchmark.

**Broader experiment package (March–May)**

1. Scale dataset once tests show no leakage/label noise; revisit 50k–150k-chart ChartLake target and disk/compute budget.
2. Add real-harvested evaluation with attributable licenses, annotator agreement and an independent blind holdout. 1–2k questions is a proposal aspiration, not prerequisite for reporting preliminary results.
3. Add full DePlot/UniChart chart-to-table -> join baseline, stronger agentic/listwise re-ranking comparison and downstream frozen reader(s).
4. Run a factorial ablation matrix: no twins; no facet head; no set loss; no restoration; no OCR/caption; image-only; ideal oracle facets; trained vs frozen encoder. Report total training GPU-hours/online latency on the same hardware.
5. **Optional Stage C**: after calculating the cost of repeated reader rollouts, experiment with answer-reward fine-tuning only on a smaller candidate selector. Keep frozen reader on a separate sequential run or precompute reader rewards if live joint-resident 7B+retriever inference exceeds one A100. GRPO is a stretch, not assumed to be computable in parallel across account boundaries.
6. Prepare manuscript sections and artifacts, including the negative finding if extraction-based retrieval dominates.

## 8. Research validity checks / easy ways to invalidate the experiment

1. **Twin mislabeling**: a log scale or compatible unit conversion is not intrinsically a broken chart. Labels must be derived for the exact question operation.
2. **Unintended oracle access**: provenance and source IDs may be used to train/grade but not fed into an image-only evaluation method. If using OCR, it must read the image actually retrieved.
3. **Leakage through rendering**: train/test twins, overlapping time windows, and slightly changed styles of the same source series in different splits inflate transfer.
4. **Single-chart shortcut**: if a chart already contains both needed measures, gold two-chart requirement is not justified. Detect or store alternative gold sets.
5. **Weak initial retrieval**: pairwise selection cannot recover a missing gold chart without explicit expansion; report candidate-level ceiling.
6. **Confusing correctness levels**: a correct chart set can still yield wrong answer because readers misread pixels; report structural retrieval and answer accuracy separately.
7. **Inadequate baseline**: compare under identical budgets, inputs and candidate pools. A plain zero-shot small SigLIP vs a tuned CHORD is informative but not sufficient for a publication claim.
8. **Non-independent held-out images**: chart themes and random splits alone do not establish source-domain generalization.
9. **Small real-chart subset**: report as qualitative/pilot with confidence intervals, not a general-purpose real-chart benchmark.
10. **Infrastructure promises**: four potential A100 nodes do not imply four reliably available GPUs; preserve a single-node fallback and resumption path.

## 9. Contingency ladder, in descending priority

If the preliminary deadline is accelerated or jobs are repeatedly queued:

- **Tier 1 — irrevocable core:** renderer + questions/provenance + oracle validation + image retriever + top-2 baseline + graph selection with *hand-scored/oracle* pair compatibility + strict composable metrics. This demonstrates the problem and an algorithmic solution but **does not yet establish learned compatibility**.
- **Tier 2 — recommended minimum research claim:** add trained cached-feature pair classifier and swap-twin ablation. This establishes **learning** and creates a substantial defensible preliminary result.
- **Tier 3:** learned facet slots and some adapter tuning.
- **Tier 4:** learned listwise set loss and bridges.
- **Tier 5:** full benchmark scale, real-harvested track, agent/derendering comparisons, GRPO.

If the model cannot reliably decode axes from SigLIP pooled embeddings, prioritize a calibrated OCR + visual hybrid and report the modality bottleneck; do **not** spend all remaining time searching for a larger model. If pair classifier improves pair AUROC but not end-to-end set recall, test candidate recall ceilings, thresholds, redundancy penalty and query parser before training again. If a simple metadata-assisted baseline wins, frame it as evidence about the value of visible text and the limits of chart-only representation.

## 10. Suggested ablation and experiment ledger

Run a locked experiment table with `run_id`, git commit, data/split hash, model checkpoint, random seed, chart input modality, number of training pairs, training GPU hours, memory peak, candidate K, selected B, all metrics and predictions file. Each run must be replicable without external paid calls.

Minimum comparison rows:

| ID | Method | Uses learned compatibility? | Uses truth provenance online? |
|---|---|---|---|
| B0 | random B charts | no | no |
| B1 | BM25/OCR or caption top-B | no | no |
| B2 | frozen SigLIP2 independent top-B | no | no |
| B3 | frozen SigLIP2 + learned pair compatibility + selector | **yes** | no |
| B4 | B3 trained without counterfactual twins | **yes** | no |
| B5 | SigLIP2 + oracle provenance compatibility | no | **yes — upper bound only** |
| B6 | ColQwen2 independent top-B | no | no; later |
| B7 | chart-to-table extraction + join-aware selection | method-dependent | no; later |

At minimum report B1–B5 at B=2, K=10/20/50, broken down by four negative classes, with absolute metric differences and bootstrap intervals. Report the oracle candidate ceiling separately.

**Strong preliminary claim (conditional on measured results):** "When the corpus contains visual near-duplicates that violate requested alignments, relevance-only retrieval fails in ways captured by our operation-typed ChartLake-Lite evaluation. A lightweight learned compatibility head improves correct evidence-set selection under matched candidate and set budgets." If measured results do not support the second sentence, retain the benchmark and error analysis as the demonstrated contributions; do not force the claim.

## 11. Required presentation outputs

1. One slide defining relevance vs composability vs answerability (with a concrete valid pair and a hard negative twin).
2. One architecture slide displaying offline rendering / indexing, online top-K, pair scoring, and set selection.
3. One table explaining provenance schema, program validation and leak-resistant splits; include corpus counts by source and split.
4. A baseline table: Recall@50; perfect gold-set recall@2; strict Composable Recall@2; twin confusion; selection latency. Show paired intervals.
5. Two plots: number of planted twins versus strict composable retrieval, and per-negative-type performance.
6. A live or recorded example with query, baseline chart set, CHORD chart set, compatibility scores and a verified answer.
7. Failure analysis (low-resolution labels, wrong time extraction, valid-but-rejected transformations, missing candidate chart, reader error).
8. Work completed per team member and cumulative GPU-hours/CPU-hours, storage and code reproducibility.
9. Clear distinction between measured preliminary outcomes and longer-term research aspirations.

## 12. Immediate first 48-hour work plan

**Owner A:** download two World Bank life-expectancy measures and one additional paired indicator; normalize 2000–2020 for country ISO3 keys; generate 50 matched 2-chart examples with data lineage. **Owner B:** finalize `valid / invalid / ambiguous` semantics for first three operations and write a program executor to calculate gold answers. **Owner C:** load SigLIP2, encode 20 chart images, run image–text similarity and save exact numerical scores. **Owner D:** implement oracle-pair enumeration over a 20-chart corpus, return chart IDs and reasons, and write unit tests on positive/invalid twins. At 48 hours, integrate into one executable script: input question -> retrieve chart candidates -> select pair -> check against gold -> print error category. This integration test is more valuable than prematurely starting a large training run.

## Model sources and key implementation references

- SigLIP2 Base: https://huggingface.co/google/siglip2-base-patch16-256
- ColQwen2: https://huggingface.co/vidore/colqwen2-v1.0-hf
- Qwen2.5-VL-3B: https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct
- DePlot: https://huggingface.co/google/deplot
- ChartFinder/CRBench: https://github.com/Evanwu1125/CRBench
- OWID Grapher: https://docs.owid.io/projects/etl/api/chart-api/
- World Bank API: https://datahelpdesk.worldbank.org/knowledgebase/articles/898581-api-basic-call-structures
- Spider 1.0: https://yale-lily.github.io/spider
- BIRD: https://bird-bench.github.io/
- BEAVER: https://github.com/beaverbench/beaver
- MultiChartQA-R: https://github.com/tomatoyuan/MultiChartQA-R

**What is established vs proposed:** Dataset availability and public model pages above were checked on 22 October 2026. The 16-hour-per-user window is supplied by the user; its renewal and concurrency policy, and the A100 VRAM, remain unverified. Counts, milestones, architecture sequence, hyperparameters and compute-slot divisions are **engineering recommendations and targets**, not measured runtimes or results. The initial ceiling is **64 allocated GPU-hours total for one four-account rotation**, not 64 hours of guaranteed wall-clock access.

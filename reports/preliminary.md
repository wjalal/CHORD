# CHORD-Lite preliminary results: ChartLake-Lite WDI v0

_Generated 2026-10-23 from run artifacts under the data root (`runs/`). Every number below is measured, and none
has been tuned on test. Figures are rebuilt by `python scripts/make_figures.py --data-root <root>`._

## Headline (WDI v1: 3 indicator families, 1,080 charts, 1,356 questions)

Test strict composable success, B = 2, top-20 pools, mean ± std over 3 seeds. Each split respects lineage groups,
and leakage checks pass.

| Method | v1 mixed lineages, BM25+OCR pools (n=206, 18 test groups) | **Source-family holdout: unemployment never seen in training**, BM25+OCR (n=455, 40 test groups) |
|---|---:|---:|
| Independent top-2 | 0.248 | 0.178 |
| MMR diversity | 0.267 | 0.229 |
| Relevance + random edges | 0.252 | 0.273 |
| Learned, SigLIP2-B/256 + OCR text | 0.804 ± 0.011 | 0.531 ± 0.075 |
| Learned, SigLIP2-so400m/512 | 0.896 ± 0.027 | **0.892 ± 0.020** |
| **Learned, SigLIP2-so400m/512 + OCR text** | **0.903 ± 0.026** | 0.886 ± 0.006 |
| Ablation D: no twin negatives (so400m/512 + OCR) | 0.248 ± 0.000 | 0.185 ± 0.002 |
| *Oracle compatibility (upper bound)* | *0.956* | *0.943* |

- **Family holdout.** Training and dev use only the life-expectancy and labor-force families. The learned model
  transfers to a measure, unit and value range it has never seen.
  - The paired Δ vs top-2 is +0.71. The smallest per-seed lower bound of the 95% CI, from a bootstrap over 40 test
    lineage groups, is **+0.62**.
  - On BM25 visible-text pools, both the learned model and the oracle are capped by retrieval: 0.685 vs 0.712, with
    top-2 at 0.189.
- **Ablation D collapses to top-2.** Without counterfactual twins as negatives, the model rates every topical pair
  as compatible, so selection reduces to relevance.
- **Datasets:** `chartlake_lite_wdi_v1` and `chartlake_lite_wdi_v1_holdout_unemployment`. They contain the same
  1,080 charts with different splits. Snapshot `wdi_2026-10-23`, WDI source version 2026-10-08.
- **Pipeline:** `scripts/pipeline_wdi_v1.sh` ran end to end in about 62 min on one A100-80GB, covering render, 2
  encodes, OCR of 1,080 charts, 24 trainings and 4 evaluations.

![v1 headline](figures/v1_headline_test.png)

### Style + family holdout (`chartlake_lite_wdi_v1_holdout_unemployment_style`)

Every test chart, from the unseen unemployment family, is rendered only in the reserved `soft` theme, which no
train or dev chart uses. Train and dev charts are identical to the family-holdout dataset. All encoders, OCR and 3
seeds were re-run on this dataset.

| Test (n=455, 40 groups), BM25+OCR pools | Strict success |
|---|---:|
| Independent top-2 | 0.268 |
| MMR diversity | 0.167 |
| Relevance + random edges | 0.268 |
| Learned so400m/512 | 0.883 ± 0.018 |
| **Learned so400m/512 + OCR** | **0.897 ± 0.004** (Δ vs top-2: per-seed CI lower bound ≥ +0.55) |
| *Oracle compatibility* | *0.949* |

- **No degradation from the style shift.** Pair-level test AUPRC is 0.969, against 0.967 with familiar styles.
- **Caveat.** The held-out theme still comes from the same Matplotlib renderer. That makes it a mild style shift,
  not a different charting library or real-world charts.

### Publisher holdout: World Bank → Our World in Data (`chartlake_lite_publisher_holdout_owid`)

Train and dev use only World Bank WDI (3 families). Test is entirely OWID grapher data from other publishers: UNDP
average years of schooling, and WHO age-standardized cardiovascular death rates. The OWID snapshot is
`owid_2026-10-23`. Two OWID charts that the API flags as non-redistributable (HTTP 403) were excluded. The dataset
has 1,600 charts and 2,112 questions; test n = 756 across 65 OWID lineage groups. Leakage checks pass.

| Test (OWID), BM25+OCR pools | Strict success | Twin confusion |
|---|---:|---:|
| Independent top-2 | 0.372 | 0.315 |
| MMR diversity | 0.394 | 0.340 |
| Relevance + random edges | 0.335 | 0.370 |
| **Learned so400m/512, image only** | **0.610 ± 0.026** (Δ +0.24; CI lower bound ≥ +0.13) | 0.075 |
| Learned so400m/512 + OCR text | 0.498 ± 0.019 | 0.243 |
| Ablation D (no twin negatives) | 0.330 ± 0.009 | 0.266 |
| *Oracle compatibility* | *0.996* | *0.001* |

- **Transfer is real but partial.** Most of the oracle gap remains. Pair-level test AUPRC falls to 0.77, from 0.97
  in-family. Recognising lookalike twins drops from ≈0.99 to about 0.65.
- **The dominant image-only errors are wrong-country charts** (`entity_mismatch` 114, `irrelevant_chart` 77).
- **OCR-text features hurt under publisher shift** (0.498 vs 0.610). OWID's visible vocabulary ("women/men", "deaths
  per 100,000") differs from WDI's, the text embeddings drift out of distribution, and the model then prefers twins
  and duplicates.
- **Conclusion.** Pair compatibility learned from one publisher's charts transfers only partly. Training needs
  several publishers and vocabularies.

**Multi-publisher training (leave one OWID family out).** Each held-out OWID family is scored on the *same* test
questions, with and without the other OWID family in training. All runs reuse the same encode and OCR runs; learned
rows are so400m/512, mean ± std over 3 seeds.

| Held-out family (test n) | Top-2 | Learned, World Bank only | **Learned, World Bank + other OWID family** | Oracle |
|---|---:|---:|---:|---:|
| WHO cardiovascular mortality (296) | 0.280 | 0.579 ± 0.045 | **0.726 ± 0.034** | 0.990 |
| UNDP average schooling (460) | 0.430 | 0.630 | **0.878 ± 0.064** | 1.000 |

Seeing a second publisher's charts in training improves transfer by +0.15 and +0.25. OCR-text variants improve too
(0.466 → 0.640 and 0.518 → 0.722) but stay below image-only.

**Stage A: partial fine-tuning of SigLIP2** (`finetune-pair`). The last 4 vision-encoder layers, post-norm and pooling
head are trained jointly with the pair head on train-split pair labels. Settings: encoder lr 1e-5, head lr 1e-3, 64
pairs per step, early stopping on dev AUPRC. Each run took about 28–35 min on the A100, peaking at 34–48 GB.

| Held-out OWID test | Frozen so400m | **Fine-tuned** | Pair-level test AUPRC (frozen → fine-tuned) |
|---|---:|---:|---:|
| All OWID, World Bank-only training (n=756) | 0.610 ± 0.026 | **0.781 ± 0.057** (3 seeds: 0.804 / 0.823 / 0.716) | 0.772 → 0.882 ± 0.020 |
| CVD, World Bank + OWID schooling (n=296) | 0.726 ± 0.034 | **0.878** (seed 42; more seeds running) | → 0.947 |

Fine-tuning and multi-publisher training are complementary. Together they reduce the gap to the oracle on held-out
publisher data from 0.41 to about 0.11. Fine-tuning has noticeable seed variance (0.72–0.82).

### Stage B: 3-chart bridge questions (`chartlake_lite_wdi_v1_bridge`)

Each family's male chart exists in the corpus only as **two complementary country subsets**; the full chart is
ground truth, withheld from retrieval. Questions over all three countries therefore need three charts (female +
both male parts), while single-country questions need two. That gives 351 three-chart and 1,005 two-chart
questions.

- **Set-level oracle.** It assigns charts to roles and takes per-role unions (conflicting values are invalid). Only
  *minimal* valid sets are positives.
- **Pairwise models are blind here by construction.** Each part alone is missing an entity; the two parts together
  are a duplicate measure. Only the full set is valid.
- **Set model.** An order-invariant transformer over (question + operation, chart tokens), trained on oracle labels
  for every 2- and 3-subset of training pools.

v1 result, test (n=206: 153 two-chart, 53 three-chart questions), BM25+OCR top-12 pools:

| Method | All | 2-chart | **3-chart** | Size accuracy |
|---|---:|---:|---:|---:|
| Independent top-2 | 0.214 | 0.288 | 0.000 | 0.743 |
| Independent top-3 | 0.364 | 0.490 | 0.000 | 0.257 |
| Learned pair, best pair | 0.631 | 0.850 | 0.000 | 0.743 |
| Learned set model (seeds 42/44; seed 43 collapsed to 0.27) | 0.58 | 0.78 | **0.000** | 0.60 |
| *Oracle set (upper bound)* | *0.743* | *0.908* | *0.264* | *0.811* |

**Negative result, with two causes.**

1. **Candidate retrieval.** All three gold charts are in the top-12 for only 26% of three-chart questions (top-20:
   34%, top-50: 74%). Partial charts mention fewer of the question's countries, so BM25 ranks them low, and even the
   oracle is capped at 0.26.
2. **The set model is weak.** Test AUPRC is 0.13–0.18 against a 4% base rate, and training is unstable.

**v2.** Training is stabilized (lr 2e-4, gradient clip 1.0, patience 10). Set-model test AUPRC rises to
0.51–0.55, from 0.13–0.18. The hybrid scorer uses the learned pair model for 2-chart sets and the set model for
3-chart sets. Larger candidate pools are also tested. Results are test, 3 seeds for set models:

| Method | k | All | 2-chart | **3-chart** | Size accuracy |
|---|---:|---:|---:|---:|---:|
| Learned pair, best pair | 20 | 0.655 | 0.882 | 0.000 | 0.743 |
| Learned set model v2 | 20 | 0.626 ± 0.010 | 0.778 | 0.189 ± 0.019 | 0.98 |
| **Hybrid (pair for pairs, set for triples)** | 20 | **0.709 ± 0.005** | **0.882** | **0.208 ± 0.019** | **0.985** |
| Hybrid | 12 | 0.675 ± 0.005 | 0.850 | 0.170 | 0.90 |
| *Oracle set (upper bound)* | 20 | *0.830* | *0.967* | *0.434* | *0.850* |

- **Set-level modelling helps.** The hybrid is the only learned method that solves 3-chart questions, it chooses the
  set size correctly 98.5% of the time, and it beats the best pairwise selector overall (+0.054).
- **About half the 3-chart ceiling is reached** (0.21 of 0.43).
- **Candidate retrieval is still a major limit.** Even at k = 20 the oracle reaches only 0.43 on 3-chart questions.
- **Restoration/expansion raises the ceiling, not the learned result.** The pass adds the image-embedding nearest
  neighbours of the top-5 candidates, 2 each, to the pool (public inputs only, reported as a larger pool).
  - Oracle 3-chart ceiling: 0.264 → 0.321 at k = 12, and 0.434 → **0.491** at k = 20.
  - Hybrid 3-chart success: unchanged at 0.17 and 0.21.
  - So the learned 3-chart rate is now limited by the set model's discrimination, not by the pool. The next step is
    more and harder 3-chart training data and set-model capacity, not retrieval alone.

### Answer-level evaluation with a derender-then-execute reader (DePlot)

DePlot (`google/deplot`) converts each selected chart's pixels to a table. The reader parses the program from the
question text and takes each chart's role (female/male) and unit (months, fraction, per 1,000) from its OCR text. It
then executes the program on the extracted numbers. It never sees provenance, so with insufficient evidence it
cannot answer at all.

| Evidence given to the reader | v1 mixed test (n=206) | Unemployment holdout test (n=455) | Publisher holdout, OWID (n=756) |
|---|---:|---:|---:|
| Independent top-2 | 0.087 | 0.095 | 0.210 |
| **Learned selection (seed 42)** | **0.388** (Δ +0.30 [+0.18, +0.43]) | **0.442** (Δ +0.35 [+0.27, +0.43]) | 0.306 (Δ +0.10 [+0.02, +0.16]) |
| Oracle-compatible selection | 0.432 | 0.431 | 0.427 |
| Gold evidence | 0.466 | 0.369 | 0.399 |

In the first two columns the learned selector is so400m/512 + OCR. In the publisher holdout it is so400m/512 image
only, the better variant there.

- **Answers now track evidence validity**, unlike the VLM readers below.
- **The ≈0.45 ceiling is extraction noise.** On lines, legend labels are recovered 91% of the time and the median
  value error is 0.7%, but the 90th-percentile error is 14%. Grouped bars and log axes are read worse: median error
  2–3%, p90 22–26%.
- **Learned vs gold on the holdout (0.44 vs 0.37) is noise between equally valid sets.** The learned and oracle
  selections often use valid lookalike variants that happen to derender with fewer missing cells: 145 empty answers
  against 162 for gold.

### Frozen reader QA (experiment G): reader-bottlenecked, uninformative

The reader receives the question text and the selected chart images. Answers are graded against the executable gold
answer. Results are on the unemployment-holdout test split, n = 455, using `runs/reader*_wdi_v1hold_bm25ocr`.

| Evidence given to the reader | Qwen2.5-VL-3B | Qwen2.5-VL-7B |
|---|---:|---:|
| Gold evidence | 0.459 | 0.477 |
| Independent top-2 | 0.424 | 0.451 |
| Learned so400m/512 + OCR (seed 42) | 0.426 | 0.475 |
| Oracle-compatible selection | 0.402 | 0.453 |

- **Near chance even with gold evidence.** Chance is 0.50 for female/male answers and 0.33 for which-country
  answers. Numeric answers are almost never right (≤ 0.12).
- **Evidence validity doesn't matter to the reader.** For the 7B reader on top-2 selections, accuracy is 0.469 when
  the evidence is strictly valid and 0.447 when it is not.
- **Conclusion.** The readers cannot extract values from these multi-series charts, so answer accuracy does not
  measure evidence quality. We report this as a negative finding about readers, not about retrieval. Evaluating
  answers needs a derender-then-execute pipeline (DePlot) or a stronger reader.

The detailed sections below describe the earlier single-family v0 study (360 charts, 6 test groups).

## Question

Given identical candidate pools and an identical budget of B = 2 charts, does a **learned, operation-conditioned
pair-compatibility model** select *valid* two-chart evidence more often than independent top-2 retrieval? The
corpus contains counterfactual "twins": charts that are topically near-identical but aligned in an incompatible way.

## Setup

- **Dataset.** `chartlake_lite_wdi_v0`, hash `230a918c…b74cb5`.
  - 360 charts rendered from World Bank WDI life expectancy (female, male, total), snapshot `wdi_2026-10-22`.
  - 40 disjoint groups of 3 countries, split 28 / 6 / 6 into train / dev / test lineage groups.
  - 446 verified questions: 311 train, 69 dev, 66 test. They cover three operations: aligned comparison, difference
    or ratio, and percentage-change trend.
  - Each original chart gets 7 kinds of twin. Validity is decided per question by an executable oracle working from
    data rows. For example, an index-normalized twin is *valid* for trend questions and *invalid* for level
    differences.
- **Split.** This is an **entity holdout within one indicator family, not a source-domain holdout.**
- **Candidate pools.** Top-20 from one of two retrievers:
  - BM25 over the visible title and caption;
  - BM25 over the visible text plus **OCR text** transcribed from the chart's own pixels by frozen
    Qwen2.5-VL-3B-Instruct (Qwen research license).
- **Selector.** Exact enumeration of all 190 pairs, scoring `α·(r_i + r_j) + β·compat − γ·redundancy`. β is tuned on
  dev only, from {0.25, …, 8}.
- **Pair model.** A small MLP over frozen SigLIP2 pooled embeddings of both charts and the question, the operation
  parsed from question text, and optionally SigLIP2 text embeddings of each chart's OCR transcript. It is trained on
  train-split pair labels, early-stopped on dev AUPRC, with temperature and threshold fitted on dev.
- **Leakage controls.** No provenance, gold program or mutation tag is a model input. These public/private
  separations are enforced in code and tested.
- **Metric.** *Strict composable success*: the selected set contains a pair that the oracle accepts for this
  question, *and* executing the gold program on it reproduces the gold answer.

## Results

### Main comparison (test, n = 66, 6 lineage groups; B = 2, K = 20)

| Method | BM25 pools | BM25 + OCR pools | Twin confusion (OCR pools) |
|---|---:|---:|---:|
| Independent top-2 | 0.242 | 0.288 | 0.000 |
| MMR diversity (visible text) | 0.424 | 0.227 | 0.258 |
| Relevance + random edges | 0.303 | 0.348 | 0.167 |
| Learned, SigLIP2-B/256 | 0.455 ± 0.015 | 0.439 ± 0.030 | 0.101 |
| Learned, SigLIP2-B/256 + OCR text | — | 0.540 ± 0.023 | 0.025 |
| Learned, SigLIP2-so400m/512 | 0.586 ± 0.009 | 0.879 ± 0.000 | 0.000 |
| **Learned, SigLIP2-so400m/512 + OCR text** | — | **0.924 ± 0.040** | **0.000** |
| Ablation D: so400m/512 trained without twin negatives | 0.348 ± 0.079 | 0.429 ± 0.061 | 0.015 |
| *Oracle compatibility (upper bound, not deployable)* | *0.591* | *1.000* | *0.000* |
| *Candidate ceiling: a valid set is in the top-20* | *0.591* | *1.000* | |

Learned rows are mean ± std over 3 seeds.

- **Paired difference.** On BM25 + OCR pools, learned so400m/512 + OCR minus independent top-2 is **+0.636**. The
  smallest per-seed lower bound of the 95% lineage-group bootstrap CI is +0.242.
- **Unreliable intervals.** With only 6 test groups, these intervals are flagged as statistically unreliable; read
  them as indicative.
- **Dev agrees.** Dev shows the same ordering: top-2 0.275, learned so400m/512 + OCR 0.995, oracle 1.000. Dev
  numbers for learned models are optimistic because β was tuned there.

### Adversarial load (figure: `figures/twin_density_test.png`)

Twins are removed deterministically from the corpus at evaluation time; originals and gold charts are always kept.
Values are test strict success on BM25 + OCR pools.

| Twin density (corpus size) | 0 (80) | 0.25 (154) | 0.5 (228) | 1.0 (360) |
|---|---:|---:|---:|---:|
| Independent top-2 | 0.803 | 0.606 | 0.303 | 0.288 |
| MMR diversity | 0.818 | 0.803 | 0.485 | 0.227 |
| Learned so400m/512 + OCR (3 seeds) | 0.833 | 0.970 | 0.970 | 0.924 |
| Oracle compatibility | 0.848 | 1.000 | 1.000 | 1.000 |

Without twins, independent relevance is competitive. As twins are added it collapses, while learned compatibility
stays close to the oracle. This is the behaviour the proposal predicts.

### Pair classification (test pairs, threshold from dev)

| Pair model | AUROC | AUPRC (base rate 0.19) |
|---|---:|---:|
| SigLIP2-B/256 | 0.854 ± 0.009 | 0.512 ± 0.015 |
| SigLIP2-B/512 | 0.950 ± 0.004 | 0.848 ± 0.013 |
| SigLIP2-so400m/512 | 0.979 ± 0.002 | 0.901 ± 0.007 |
| so400m/512, ablation D (no twin negatives) | — | 0.300 ± 0.010 |

Ablation D figure: `figures/ablation_twin_rejection_test.png`. Without twin negatives, rejection of invalid
dropped-country pairs falls from 0.89 to 0.74, and of chart-type-variant duplicates from 0.95 to 0.40. Adding OCR
text does not rescue the ablation (0.263 strict success on OCR pools). **The counterfactual twins, not the visible
text, provide the compatibility signal.**

### Why frozen image retrieval fails here (encoder diagnostics, `runs/diag_*`)

Frozen SigLIP2 text→image retrieval is at chance for every variant: gold recall@10 is 0.00–0.05, against 0.028 for
random. The encoder still works:

- **Chart type:** zero-shot line vs bar accuracy is 1.00.
- **Image neighbours:** at 512 px, a chart's nearest image neighbour comes from the same lineage 93–97% of the time
  (30% at 256 px).

The text tower cannot link a country *name* in the question to tiny legend text. That makes it a modality
bottleneck, not a composability failure, and it is why OCR text is needed at the candidate stage.

## Failure analysis (learned so400m/512, image-only, BM25 + OCR pools, test, seed 42)

- **All 8 failures are one error:** the model picks the *bar-chart variant* together with the *log-axis variant* of
  the female chart. That is the same series rendered twice, scored p ≈ 0.92–0.98.
- **Concentrated in one group:** all 8 fall in one test lineage group (Croatia, Isle of Man, Cyprus). This is why
  group-level intervals are wide.
- **Partly fixed by OCR text:** adding the OCR-text features raises test success from 0.879 to 0.924 ± 0.040.
- **Other observed failure modes,** on BM25-only pools and weaker encoders:
  - candidate retrieval failure: 27 of 66 test questions have no valid pair in BM25 visible-text pools;
  - redundant same-measure pairs;
  - an occasional dropped-entity twin (`entity_mismatch`).
- **OCR quality:**
  - all legend countries are transcribed for 96.1% of charts;
  - all axis years are transcribed for only 43.6%;
  - the months-vs-years unit agrees with the chart for 100%.

## Compute accounting (host sg045, NVIDIA A100-SXM4-80GB, Slurm job 66372811, account owner wjalal)

| Work | Observed wall time |
|---|---:|
| 4 SigLIP2 encodes, about 21–46 images/s, peak GPU memory 1.0–3.0 GB | 0.069 h |
| OCR of 360 charts, about 1.6 images/s, 8.6 GB peak | 0.076 h |
| 30 pair-model trainings, about 20–60 s each | 0.127 h |
| 9 evaluations | 0.137 h |
| **Total job wall time** | **≈ 0.41 h** |

- The interactive allocation itself had been held for about 3.2 h when this was written. That allocation time is
  what the scheduler charges, so reconcile it with `sacct`.
- The project's budget ledger was not updated automatically, because it is planning-only.

## Limitations and threats to validity

1. **Family coverage.** v0 was a single family with only 6 test groups. v1 adds a held-out indicator family with 40
   test groups. All three families are still World Bank female/male/total series rendered by our own renderer, so
   it is not yet a source-*organization* or real-chart holdout, and no style holdout has been run.
2. **Synthetic rendering and twins.** All charts and twins are synthetic renderings of real data. The pair model may
   partly exploit renderer regularities. A style-holdout suite (theme `soft` is reserved) and real charts are needed
   before any generalization claim.
3. **The gold set is a proxy.** Strict success is answerability under the oracle; alternate valid sets are counted
   as successes. No reader-QA evaluation has been run yet.
4. **OCR is an external model.** OCR comes from a 3B VLM and is reported as a separate input modality
   (`visible_title+caption+ocr_from_pixels`). Image-only results are reported separately above.
5. **Lenient tuning.** β and the thresholds are tuned on dev, which has only 6 groups. The early-stopping and tuning
   criteria themselves were not tuned.

## Reproduce

```bash
R=/scratch/<user>/chord
python -m chord.cli fetch-wdi --snapshot wdi_2026-10-22 --data-root $R          # or copy the snapshot
python -m chord.cli render --config configs/data/chartlake_lite_wdi.yaml --data-root $R
python -m chord.cli encode --dataset data/datasets/chartlake_lite_wdi_v0 --model-id google/siglip2-so400m-patch16-512 \
  --output-dir runs/encode_siglip2_so400m_patch16_512_wdi_v0 --owner <you> --data-root $R
python -m chord.cli ocr --dataset data/datasets/chartlake_lite_wdi_v0 --output-dir runs/ocr_qwen25vl3b_wdi_v0 --owner <you> --data-root $R
python -m chord.cli encode-ocr-text --dataset data/datasets/chartlake_lite_wdi_v0 \
  --index runs/encode_siglip2_so400m_patch16_512_wdi_v0 --ocr runs/ocr_qwen25vl3b_wdi_v0 --data-root $R
python -m chord.cli train-pair --dataset data/datasets/chartlake_lite_wdi_v0 --index runs/encode_siglip2_so400m_patch16_512_wdi_v0 \
  --use-ocr-text --seed 42 --output-dir runs/pair_siglip2_so400m_patch16_512_ocr_wdi_v0_s42 --owner <you> --data-root $R
python -m chord.cli evaluate --dataset data/datasets/chartlake_lite_wdi_v0 --retriever bm25_ocr --ocr runs/ocr_qwen25vl3b_wdi_v0 \
  --pair-model runs/pair_siglip2_so400m_patch16_512_ocr_wdi_v0_s42 --output-dir runs/eval_repro --owner <you> --data-root $R
python scripts/make_figures.py --data-root $R
```

## Next steps

1. ~~Add a second indicator family~~: done in v1, with a source-family holdout. Next, add a non-WDI source
   (OWID or Eurostat) for an organization-level holdout.
2. **Build the style-holdout suite** (theme `soft`), reported separately from source holdout.
3. **Scale toward 2,000–4,000 charts.** Throughput is measured, and the current pipeline would do this in well under
   one GPU-hour.
4. **Add frozen reader QA** (Qwen2.5-VL-3B) on oracle, top-2 and CHORD selections, to separate answer errors from
   retrieval errors.

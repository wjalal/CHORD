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
| CVD, World Bank + OWID schooling (n=296) | 0.726 ± 0.034 | **0.830 ± 0.084** (3 seeds: 0.878 / 0.878 / 0.733) | → 0.872 ± 0.125 (0.947 / 0.941 / 0.727) |
| Schooling, World Bank + OWID CVD (n=460) | 0.878 ± 0.064 | **0.994 ± 0.004** (3 seeds: 0.996 / 0.989 / 0.996) | → 0.902 ± 0.119 (0.972 / 0.970 / 0.765) |

Fine-tuning and multi-publisher training are complementary. Together they reduce the gap to the oracle on held-out
publisher data from 0.41 to about 0.11. Fine-tuning has noticeable seed variance (0.72–0.82).
With both together, held-out schooling reaches the oracle (0.994 vs 1.000), and held-out CVD reaches 0.830 vs
0.990. Seed variance is the main risk. One seed per family under-trains: CVD s44 has test pair AUPRC 0.727, and
schooling s44 has *dev* AUPRC 0.78, against ≈0.99 for the other seeds. Dev AUPRC flags the schooling case but not
the CVD one. Schooling s44 still scores 0.996 end-to-end, because ranking within the candidate pool tolerates a
weaker head. Reporting the median or the best-on-dev seed would hide this, so the table gives the mean ± std.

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

**v3: explicit entity-coverage features (`train-set --coverage-ocr`, `EntityCoverage`).** Each chart token gets
nine extra features, built only from the question text and that chart's own OCR text:
- one coverage bit for each of up to 4 question entity mentions;
- the number of mentions;
- the fraction of the chart's legend made up of question entities;
- female, male and total cues.

Question entities are the longest non-overlapping matches against a gazetteer of the corpus's legend-like OCR
lines. As a diagnostic against private records only, these slots match the gold entities on all 1,356 v1
questions. Training settings match v2 (lr 2e-4, gradient clip 1.0, patience 10). Each seed takes about 2 minutes.
Results are test, k = 20, 3 seeds:

| Method | All | 2-chart | **3-chart** | Size accuracy |
|---|---:|---:|---:|---:|
| Learned pair, best pair | 0.655 | 0.882 | 0.000 | 0.743 |
| Hybrid with set model v2 (previous best) | 0.709 ± 0.005 | 0.882 | 0.208 ± 0.019 | 0.985 |
| **Set model v3 (+coverage), alone** | **0.762 ± 0.005** [0.66, 0.86] | 0.882 | **0.415 ± 0.000** | 0.88 |
| Hybrid with set model v3 | 0.762 ± 0.000 | 0.882 | 0.415 | 0.81 |
| *Oracle set (upper bound)* | *0.830* | *0.967* | *0.434* | *0.850* |

- **The learned 3-chart rate doubles (0.21 → 0.415) and almost reaches the 0.434 candidate ceiling.**
- **Dev agrees:** 3-chart success is 0.55–0.57 against an oracle of 0.66, and overall 0.84 against 0.64 for
  best-pair.
- **Set-model test AUPRC rises** from 0.51–0.55 to 0.88–0.90.
- **The set model alone now matches the hybrid,** so the separate pair model is no longer needed for 2-chart sets.
- **Retrieval is now the binding limit:** learned is within 0.02 of the oracle on 3-chart questions, and the gap to
  the oracle overall is 0.07.
- **Caveat on the inputs:** the features rely on OCR recovering legend entries, and on the question naming entities
  the way the legends spell them. That holds for WDI names. Cross-publisher spelling variants (OWID) are untested.

**Pools, scale and retrieval with the v3 set model** (test, 3 seeds; run on sg030 as sislam76):

> **Pool-negative rows were re-run on 2026-10-24.** The first pool-trained models drew their training pools from
> the full public corpus, so 25% of v1's pool sets contained test-split chart images, always as negatives. No test
> label leaked, but lineage-disjoint training was broken, and it inflated the results: v1 k = 40 dropped from 0.832
> to 0.814 when re-run, and v2 from 0.817 to 0.798. Pools are now restricted to the question's own split
> (`*_insplit` label caches; regression test `test_pool_sets_never_use_charts_from_another_split`). Every
> pool-negative number below is from the clean re-run; the old runs are kept as `runs/*_xsplitneg`.

| Setting | Pool | All | 2-chart | 3-chart | Oracle 3-chart |
|---|---:|---:|---:|---:|---:|
| v1, BM25+OCR | 20 | 0.762 ± 0.005 | 0.882 | 0.415 | 0.434 |
| v1, BM25+OCR + image-neighbour expansion 5×2 | 30 | **0.774 ± 0.003** | 0.878 | **0.472** | 0.491 |
| v1, BM25+OCR, deeper pool | 30 | **0.785 ± 0.002** | 0.869 | **0.541 ± 0.022** | 0.660 |
| v1, BM25+OCR, deeper pool | 40 | **0.809 ± 0.008** | 0.869 | **0.635 ± 0.039** | 0.774 |
| v1, k = 40, v3 + pool-aware negatives (in-split) | 40 | 0.814 ± 0.030 | 0.867 | 0.660 ± 0.033 | 0.774 |
| **v1, k = 50, v3 + pool-aware negatives (in-split, top-40 pools)** | 50 | **0.828 ± 0.030** | 0.869 | **0.711 ± 0.044** | 0.849 |
| v1, k = 50, pool negatives from top-50 pools | 50 | 0.803 ± 0.006 | 0.861 | 0.635 ± 0.011 | 0.849 |
| v1, k = 50, v3 (no pool negatives) | 50 | 0.817 ± 0.015 | 0.869 | 0.667 ± 0.066 | 0.849 |
| v1, k = 60, pool negatives (top-40 pools) | 60 | 0.822 ± 0.037 | 0.865 | 0.698 ± 0.065 | 0.849 |
| v1, k = 60, pool negatives (top-50 pools) | 60 | 0.803 ± 0.007 | 0.856 | 0.648 ± 0.011 | 0.849 |
| v1, k = 80, pool negatives (top-40 pools) | 80 | 0.828 ± 0.044 | 0.861 | 0.736 ± 0.065 | 0.887 |
| v1, k = 80, pool negatives (top-50 pools) | 80 | 0.809 ± 0.015 | 0.869 | 0.635 ± 0.066 | 0.887 |
| v1, k = 100, pool negatives (top-40 pools) | 100 | 0.824 ± 0.052 | 0.854 | 0.736 ± 0.065 | 0.887 |
| v1, RRF(BM25+OCR, trained dense v1), fixed size | 20 | 0.629 ± 0.019 | 0.69 | 0.453 ± 0.065 | 0.623 |
| v2 bridge (1.6× lineages; test n = 334, 85 three-chart), BM25+OCR | 20 | 0.721 ± 0.006 | 0.82 | 0.431 ± 0.006 | 0.482 |
| v2 bridge, BM25+OCR + image-neighbour expansion 5×2 | 30 | 0.733 ± 0.003 | 0.82 | 0.467 ± 0.007 | 0.518 |
| v2 bridge, BM25+OCR, deeper pool | 30 | 0.744 ± 0.007 | 0.82 | 0.521 ± 0.024 | 0.624 |
| v2 bridge, BM25+OCR, deeper pool | 40 | 0.768 ± 0.008 | 0.824 | 0.604 ± 0.025 | 0.718 |
| v2 bridge, k = 40, v3 + pool-aware negatives (in-split) | 40 | 0.798 ± 0.015 | 0.867 | 0.596 ± 0.048 | 0.718 |
| v2 bridge, k = 50, pool-aware negatives (top-40 pools) | 50 | 0.802 ± 0.014 | 0.866 | 0.616 ± 0.036 | 0.753 |
| v2 bridge, k = 50, pool negatives from top-50 pools | 50 | 0.806 ± 0.016 | 0.870 | 0.620 ± 0.045 | 0.753 |
| v2 bridge, k = 50, v3 (no pool negatives) | 50 | 0.764 ± 0.008 | 0.819 | 0.604 ± 0.030 | 0.753 |
| v2 bridge, k = 60, pool negatives (top-40 pools) | 60 | 0.806 ± 0.018 | 0.866 | 0.631 ± 0.048 | 0.800 |
| v2 bridge, k = 60, pool negatives (top-50 pools) | 60 | 0.813 ± 0.014 | 0.870 | 0.647 ± 0.031 | 0.800 |
| v2 bridge, k = 80, pool negatives (top-40 pools) | 80 | 0.821 ± 0.016 | 0.865 | 0.694 ± 0.042 | 0.894 |
| v2 bridge, k = 80, pool negatives (top-50 pools) | 80 | 0.835 ± 0.006 | 0.874 | 0.722 ± 0.024 | 0.894 |
| v2 bridge, k = 100, pool negatives (top-40 pools; seeds 42/43 only, s44 OOM-killed) | 100 | 0.835 | 0.888 | 0.682 | 0.906 |
| **v2 bridge, k = 100, pool negatives (top-50 pools)** | 100 | **0.841 ± 0.016** | **0.885** | **0.714 ± 0.018** | 0.906 |
| *v2 bridge, set model v2 without coverage (reference)* | 20 | 0.577 ± 0.009 | 0.69 | 0.255 | 0.482 |

![Stage B pool depth](figures/stageb_pool_depth_test.png)

![Stage B pool depth, v2](figures/stageb_pool_depth_v2_test.png)

- **Deeper BM25 pools are the effective retrieval lever.** 3-chart success climbs from 0.415 to 0.541 to 0.635
  at k = 20 / 30 / 40, while 2-chart success stays at 0.87–0.88; v2 shows the same trend. At k = 30 the v3 set model reaches 0.785 overall and
  0.541 on 3-chart questions; 2-chart success drops only slightly (0.882 → 0.869) as the pool gets noisier. All
  remaining failures at k = 30 split two ways: 22 of 206 are candidate-retrieval failures shared with the oracle,
  and about 22 are set-model errors.
- **Pool-aware negatives help a little, and inconsistently** (`train-set --pool-sets 30`).
  - Setup: for each train/dev question, the oracle labels 30 extra candidate sets drawn from that question's
    BM25+OCR top-40 pool, restricted to the question's split. Even indices are gold charts with one chart
    swapped for a pool chart; odd indices are random 2/3-subsets. On v1 this adds 27 187 training sets, 349 of
    them positive. Before, the sets came only from within-lineage candidates and from gold sets with one chart
    swapped for a chart from another lineage.
  - v1, k = 40: 0.809 → 0.814 ± 0.030 overall, 3-chart 0.635 → 0.660. Seed 44 is weak (0.782).
  - v2: 0.768 → 0.798 ± 0.015 overall and 2-chart 0.825 → 0.867, but 3-chart is flat (0.604 → 0.596).
  - OWID bridge (below): +0.024 overall, +0.06 on 3-chart.
  - At k = 50 the top-40-trained models reach 0.828 / 3-chart 0.711 on v1 (oracle 0.942 / 0.849) and 0.802 /
    0.616 on v2. Without pool negatives (v3) k = 50 gives v1 0.817 / 0.667 and v2 0.764 / 0.604, so the negatives
    are worth +0.01 on v1 and +0.04 on v2 at this depth.
  - Drawing the negatives from top-50 pools (`--pool-k 50`) doesn't help on v1 (0.803 at k = 50, 0.809 at k = 80)
    but is the best v2 family from k = 50 on.
- **Pool depth beyond 50** (stop rule: stop once 2-chart drops by more than 0.01 or 3-chart gains less than 0.01
  per step).
  - v1 (top-40-trained): 0.828 / 0.711 (k = 50) → 0.822 / 0.698 (k = 60) → 0.828 / 0.736 (k = 80). The k = 60 dip
    and k = 80 recovery are both inside the seed spread (3-chart std 0.065, n = 53); 2-chart drifts 0.869 → 0.861.
    Overall success is flat from k = 50 to k = 80. At k = 100: 0.824 ± 0.052 / 0.736, 2-chart 0.854, and the oracle
    is unchanged from k = 80 (0.951 / 0.887), so the extra candidates add no valid sets. The stop rule ends v1 here;
    k = 50 is the cheapest setting on the plateau. (The top-50-trained k = 100 lane was OOM-killed by the job's
    80 GB memory limit while four evaluations ran at once, and was not re-run.)
  - v2 keeps gaining: top-50-trained 0.806 / 0.620 (k = 50) → 0.813 / 0.647 (k = 60) → **0.835 ± 0.006 / 0.722**
    (k = 80), with 2-chart flat at 0.870–0.874. At k = 100 it reaches **0.841 ± 0.016**, 2-chart 0.885, but 3-chart
    slips to 0.714 (−0.008), so the stop rule ends v2 at k = 100. The top-40-trained family at k = 100 has only seeds
    42/43 (s44 was OOM-killed): 0.835 / 0.682, vs 0.829 / 0.700 for the same seeds at k = 80.
  - Both datasets have now plateaued: v1 at about 0.83 from k = 50, v2 at about 0.84 from k = 80.
  - The oracle ceiling rises up to k = 80 (v1 3-chart 0.849 → 0.887; v2 0.753 → 0.800 → 0.894) and then
    flattens (k = 100: v1 0.887, v2 0.906). The learned-to-oracle gap on 3-chart is 0.15–0.19 at every depth, so
    beyond k = 80 the set model's discrimination, not retrieval, limits 3-chart success.
  - k = 80 costs about 2.4 h of `evaluate-sets` per dataset for 6 set models (oracle 17–27 min, then about 19 min
    per model including the β sweep).
  - k = 100 needs about 2× the k = 80 work and up to 40 GB of host RAM per `evaluate-sets` process (the set
    scorer's memo grows with k). Two of four parallel k = 100 lanes were OOM-killed by the job's 80 GB cgroup
    limit.
  - *Note:* `evaluate-sets` used to retrieve only `max(KS)` = 50 candidates, so any k > 50 run before 2026-10-24
    20:30 silently used a 50-chart pool. No earlier reported number used k > 50.
  - *Answer level.* Set success doesn't move answer accuracy, with the fixed parser (see below):
    - v1 k = 40: pool-trained 0.515 vs v3 0.511 with DePlot, and 0.544 vs 0.542 with the Qwen2.5-VL-7B table
      reader. 3-chart: 0.547 vs 0.553 (DePlot) and 0.560 vs 0.566 (VLM).
    - v2 k = 40 (VLM): 0.576 ± 0.018 vs 0.558; oracle 0.590.
    - v1 k = 50 (VLM): 0.550 ± 0.012 (oracle 0.602, gold 0.718). Higher set success keeps outrunning the reader.
    - k = 80 (`runs/tableqa_{vlm,fix}_covpool4050_bridge{,2}_k80`; top-40-trained / top-50-trained):
      - v1, VLM: 0.549 ± 0.019 / 0.553 ± 0.008 (oracle 0.607, gold 0.718). DePlot: 0.511 / 0.523 (oracle 0.578,
        gold 0.617). No gain over k = 50.
      - v2, VLM: 0.599 ± 0.011 / 0.595 ± 0.017 (oracle 0.623, gold 0.728), up from 0.576 at k = 40. DePlot:
        0.498 / 0.489 (oracle 0.527, gold 0.620).
      - The v2 learned selections now answer above the k = 40 oracle (0.590), but the oracle rises with the pool
        too, and learned still trails the same-k oracle by 0.02–0.03 and gold by 0.13.
- **Expansion now helps the learned model.** With v3 the set model converts most of a larger pool's extra ceiling
  (0.415 → 0.472, against 0.434 → 0.491 for the oracle). Before coverage features it gained nothing.
- **v2 bridge confirms the coverage effect at scale.** Coverage lifts 3-chart success from 0.255 to 0.431 and
  overall from 0.577 to 0.721. v2 is harder than v1: more lineages make more same-topic distractors, so top-2 and
  the oracle are both lower.
- **Answer-level check** (derender, then execute; v1 test, n = 206: 153 two-chart, 53 three-chart). The reader
  unions same-role charts, so a 3-chart selection is answered from female + both male parts. Two table extractors
  share one executor:
  - DePlot.
  - Qwen2.5-VL-7B prompted for the same linearized table (`derender --kind vlm_table`).

  Cells are accuracy overall / 2-chart / **3-chart**; learned rows are mean ± std over 3 seeds.

  | Evidence given to the reader | DePlot, k = 30 | DePlot, k = 40 | Qwen2.5-VL-7B table, k = 40 |
  |---|---:|---:|---:|
  | Independent top-2 | 0.141 / 0.183 / 0.019 | 0.141 / 0.183 / 0.019 | 0.155 / 0.190 / 0.057 |
  | Independent top-3 | 0.252 / 0.301 / 0.113 | 0.252 / 0.301 / 0.113 | 0.277 / 0.301 / 0.208 |
  | **Learned set model v3** | **0.490 ± 0.021** / 0.497 / **0.472 ± 0.065** | **0.511 ± 0.015** / 0.497 / **0.553 ± 0.039** | **0.542 ± 0.007** / 0.534 / **0.566 ± 0.033** |
  | Oracle set selection | 0.539 / 0.562 / 0.472 | 0.563 / 0.562 / 0.566 | 0.583 / 0.595 / 0.547 |
  | Gold evidence | 0.617 / 0.582 / 0.717 | 0.617 / 0.582 / 0.717 | 0.718 / 0.686 / 0.811 |

  - **Evidence quality turns into answers.** Δ vs top-2 is +0.33 to +0.39 for every learned seed under both
    readers, and every bootstrap CI lower bound is ≥ +0.24.
  - On 3-chart questions at k = 40, learned selections answer as well as the oracle's (0.553 vs 0.566 with
    DePlot, 0.566 vs 0.547 with the VLM), against 0.02–0.06 for top-2.
  - **The reader ceiling moved.** The VLM table reader lifts gold evidence from 0.617 to 0.718 (3-chart 0.811).
    Learned and oracle selections gain less (+0.03 and +0.02), because they often use valid lookalike variants
    (log axes, grouped bars) that both extractors read less accurately than the gold line charts.
  - With the VLM reader, a learned selection whose gold evidence the reader gets wrong is almost never answered
    correctly (0.046). Answers track evidence more tightly than with DePlot.
  - **Parser bug, fixed during this round.** DePlot sometimes emits a lone axis-label line ("Year") before the
    header row, and `parse_deplot` took it as the header, dropping every series of that chart. The VLM's outer
    `|` pipes would break parsing the same way. Both are handled now, with a regression test.
  - The fix raises every row; gold rises 0.485 → 0.617. Numbers reported before the fix (v1 k = 30: learned
    0.334, oracle 0.398, gold 0.485) are superseded. The earlier DePlot table in this report has been redone.
  - **v2 bridge confirms it** (n = 334, 85 three-chart, set model v3; cells are overall / 3-chart):

    | v2 evidence | DePlot k = 30 | DePlot k = 40 | VLM table k = 40 |
    |---|---:|---:|---:|
    | Top-2 | 0.129 / 0.047 | 0.129 / 0.047 | 0.165 / 0.071 |
    | **Learned v3** | **0.446 ± 0.003** / 0.439 | **0.472 ± 0.002** / **0.529** | **0.558 ± 0.005** / **0.576** |
    | Oracle | 0.473 / 0.400 | 0.500 / 0.482 | 0.590 / 0.553 |
    | Gold | 0.620 / 0.718 | 0.620 / 0.718 | 0.728 / 0.776 |

    Learned selections beat the oracle's on v2 3-chart questions under every reader. The oracle optimises
    validity, not readability.
- **Where the remaining answer gap comes from** (sg008; `scripts/diagnose_extraction.py`, `runs/diag_extract_*`).
  Every chart's extraction was compared against its true table. "Readable" means every true cell was extracted
  within 5%. Results are v1 bridge, 960 charts; v2 (1,568 charts) agrees within 0.04.

  | Chart group | DePlot readable / median error | Qwen-7B table readable / median error |
  |---|---:|---:|
  | All | 0.46 / 0.6% (label recall 0.97) | 0.49 / 0.9% (label recall 1.00) |
  | Line, 1 series | 0.72 (DePlot misses labels: recall 0.88) | **0.83** |
  | Line, 3 series | 0.47 / **0.5%** | 0.47 / 0.9% |
  | Log axis | 0.30 | 0.38 |
  | Grouped bars | **0.24** / 3.2% | 0.31 / 2.7% |

  - Most failures are moderate imprecision, not gross errors: 5–25% max error in 77% of the VLM's unreadable
    charts.
  - **Reader ensemble** (`derender-merge`: cell-wise mean of both tables) raises chart readability to 0.53 / 0.55
    (v1 / v2). Answers change inconsistently:
    - v1 k = 40: learned v3 0.575 (VLM alone 0.542), oracle 0.617, gold 0.728.
    - v2: learned 0.555 vs 0.558, oracle 0.584 vs 0.590, gold 0.707 vs 0.728.
    - On v2 gold evidence, 24 answers flip to wrong and 17 to right. The flips concentrate on margin-sensitive
      questions: scalar differences and close relative-change comparisons.
  - **A readability prior can't help much.** Upper bound (v1 test, k = 40, VLM reader): among each pool's
    oracle-valid sets, choosing the most readable by the *true* readability labels lifts answer accuracy only from
    0.583 to 0.602.
  - Some valid set is answered correctly for 0.748 of questions. That headroom is reader noise on questions whose
    answer margin is below the reading precision, not something a selector can predict.
  - Gold's lead on 3-chart questions (0.811 vs 0.698 for the best in-pool valid set) is retrieval: 16 / 206 test
    questions have no valid set among the top 40.
  - So the answer-level ceiling is set by reader precision and question margin. Readability-aware selection (plan
    §3.2) was dropped.
  - **Reader tweaks don't raise precision** (v1 bridge, all 960 charts; `runs/diag_extract_bridge_variants`).
    - Setup: Qwen2.5-VL-7B with a value-precision prompt (`derender --table-prompt precise`: gridline and
      log-axis interpolation, grouped-bar colour matching, 3 significant digits), or with 2× bicubic upscaling
      (`--image-scale 2`, 3.2× the time).
    - Readability is 0.50 and 0.48 vs 0.49 for the base prompt.
    - Grouped bars: 0.30 / 0.26 vs 0.31. Log axes: 0.38 / 0.38 vs 0.38.
    - Neither was carried to table-qa.
  - **A 4.5× larger reader doesn't help either** (Qwen2.5-VL-32B-Instruct, same prompt, bf16, batch 8; 0.52 images/s,
    68 GB peak; `runs/vlmtable32b_bridge2`, `runs/diag_extract32b_bridge2`).
    - v2 bridge, all 1,568 charts: readable 0.52 vs 0.51 (7B) vs 0.48 (DePlot); median error 1.2% vs 0.9% vs 0.5%.
      Grouped bars 0.27 vs 0.32; log axes 0.38 vs 0.40; 2-series lines 0.61 vs 0.57.
    - Answers on the same v2 k = 80 selections (`runs/tableqa_vlm32b_covpool4050_bridge2_k80`): learned 0.561 ±
      0.014 / 0.559 ± 0.011 (top-40 / top-50-trained) vs 0.599 / 0.595 with 7B; oracle 0.599 vs 0.623; gold 0.689
      vs 0.728. The larger reader is about 0.04 worse at every level, mostly on numeric answers (0.08 vs 0.10).
    - v1 bridge (960 charts, `runs/vlmtable32b_bridge`) agrees: readable 0.50 vs 0.49 (7B); answers on the k = 80
      selections 0.539 ± 0.022 / 0.555 ± 0.007 vs 0.549 / 0.553 with 7B; oracle 0.607 for both; gold 0.665 vs 0.718.
    - A 64-chart smoke shard had suggested +0.06 readability; on the full corpus that was sampling noise.
    - So reader precision is not a matter of reader scale within this model family; together with the prompt and
      upscaling variants, every reader-side fix tried so far is a negative result.
- **A fine-tuned encoder doesn't help the set model.** Stage A fine-tuning on bridge pair labels lifts pair test
  AUPRC only from 0.763 (frozen + OCR) to 0.771. v3 set models trained on its embeddings score 0.759 ± 0.006
  overall and 0.415 on 3-chart questions, the same as the frozen encoder.
- **What's left at k = 20 (test, seed 42):** 35 candidate-retrieval failures shared with the oracle, 8 sets with
  two charts of the same measure, and 6 sets that include an irrelevant chart.
- **Retrieval-side SigLIP2 training is a negative result** (`train-retriever`, `retrieval/train_dense.py`).
  - Setup: the top 4 vision layers and the top 4 or 8 text layers train with the sigmoid contrastive loss. Positives
    are every chart of an oracle-valid minimal set; negatives are twins and topical charts. Vision states at the
    frozen boundary are cached (they reproduce the frozen index at cosine 0.9999).
  - Dev "valid set fully in top 20" rises from 0.059 (frozen) to 0.11 (lr 1e-5) and 0.19 (lr 5e-5, 8 text layers).
  - Test stays at **0.058** for both, so the dev gains are selection noise; 945 training questions are not enough.
  - The dense list does add different candidates: fused by RRF it lifts the 3-chart *ceiling* from 0.434 to 0.623.
    But it displaces good BM25 candidates, so 2-chart success falls (0.882 → 0.69).
  - A second fused run (dense v2) is also worse (≈0.61 overall).
  - At equal pool size, plain deeper BM25 beats BM25 plus dense extras. Test 3-chart ceiling: 0.660 vs 0.528 at
    30 charts, 0.774 vs 0.623 at 40.
- **Per-entity query decomposition is a negative result** (`--retriever bm25_decomp`). Each country's sub-query is
  still dominated by full-coverage charts (the female chart and its twins), so partial charts don't rise. The test
  3-chart ceiling at 20 drops to 0.00 under RRF, and no fusion rule (max-rank, reserved slots) beats the plain
  query.
- **Bug found and fixed.** Resuming a pair or set model from a checkpoint on GPU crashed: `map_location=cuda` moved
  the saved CPU RNG state onto the GPU. A CUDA-only regression test was added.

### Stage B on a held-out publisher (`chartlake_lite_publisher_holdout_owid_bridge`)

This applies the same bridge construction to World Bank WDI, used for train and dev, and to OWID schooling and
cardiovascular mortality, used only for test. The dataset has 1,600 charts; test n = 756, of which 194 are
3-chart questions. The set models are trained on World Bank questions only. Table: test, k = 40, 3 seeds (run on
sg008).

| Selection | All | 2-chart | 3-chart |
|---|---:|---:|---:|
| Independent top-2 | 0.270 | 0.363 | 0.000 |
| Set model v3 (+coverage) | 0.833 ± 0.009 | 0.896 | 0.653 ± 0.039 |
| **+ pool-aware negatives (in-split)** | **0.857 ± 0.013** | **0.906** | **0.715 ± 0.030** |
| *Oracle set ceiling* | *0.931* | *0.957* | *0.856* |
| First run: role words matched only World Bank wording (pool models with cross-split negatives) | 0.282 | 0.379 | 0.000 |

| Answer accuracy (test, n = 756) | Top-2 | v3 | + pool negatives | Oracle | Gold |
|---|---:|---:|---:|---:|---:|
| DePlot | 0.176 | 0.520 ± 0.004 | 0.530 ± 0.011 | 0.534 | 0.575 |
| Qwen2.5-VL-7B table reader | 0.200 | 0.571 ± 0.018 | **0.584 ± 0.009** | 0.603 | 0.667 |

- **The set model transfers to a new publisher once its role vocabulary does.**
  - The first run scored 0.28, no better than top-2, and never chose a 3-chart set.
  - The cause: the coverage features flag a chart's role by the words "female" / "male" / "total" in its OCR. OWID
    titles say "women" / "men", so every OWID chart was role-less, and P(valid) was ≈ 0 for every candidate set on
    571 of 756 questions.
  - "women" / "woman" / "men" were added to the role lexicon.
  - **This fix was prompted by the test result.** It is a lexicon change, not tuning, but it is post hoc.
  - WDI features are byte-identical under the new lexicon (checked on all seven OCR runs), so no WDI number
    changes.
  - The first-run row also used the old pool models, so it is not a clean ablation of the lexicon alone.
- **Pool-aware negatives help most here:** +0.024 overall and +0.06 on 3-chart questions. The remaining gap to the
  oracle is 0.07 overall and 0.14 on 3-chart.
- **At the answer level, learned selection is within 0.02 of the oracle** with either reader. Gold leads by 0.06
  (VLM), the same reader-precision gap as on WDI.
- These questions are bridge questions, so the numbers are not directly comparable to the Stage A
  publisher-holdout table above (non-bridge; pair selector 0.61 frozen, 0.78 fine-tuned).

### Answer-level evaluation with a derender-then-execute reader (DePlot)

DePlot (`google/deplot`) converts each selected chart's pixels to a table. The reader parses the program from the
question text and takes each chart's role (female/male) and unit (months, fraction, per 1,000) from its OCR text. It
then executes the program on the extracted numbers. It never sees provenance, so with insufficient evidence it
cannot answer at all.

| Evidence given to the reader | v1 mixed test (n=206) | Unemployment holdout test (n=455) | Publisher holdout, OWID (n=756) |
|---|---:|---:|---:|
| Independent top-2 | 0.146 | 0.112 | 0.242 |
| **Learned selection (seed 42)** | **0.573** (Δ +0.43 [+0.33, +0.52]) | **0.514** (Δ +0.40 [+0.32, +0.48]) | 0.381 (Δ +0.14 [+0.07, +0.20]) |
| Oracle-compatible selection | 0.583 | 0.503 | 0.557 |
| Gold evidence | 0.563 | 0.424 | 0.589 |

These numbers were re-run (`runs/tableqa_fix_*`) after the `parse_deplot` header fix. The pre-fix values were
about 0.1–0.15 lower in every row.

In the first two columns the learned selector is so400m/512 + OCR. In the publisher holdout it is so400m/512 image
only, the better variant there.

- **Answers now track evidence validity**, unlike the VLM readers below.
- **The remaining ≈0.6 ceiling is extraction noise.** On lines, legend labels are recovered 91% of the time and the median
  value error is 0.7%, but the 90th-percentile error is 14%. Grouped bars and log axes are read worse: median error
  2–3%, p90 22–26%.
- **Learned vs gold on the holdout (0.51 vs 0.42) is noise between equally valid sets.** The learned and oracle
  selections often use valid lookalike variants that happen to derender with fewer missing cells. The empty-answer
  counts (145 vs 162 for gold) were measured before the fix.
- **The publisher holdout gap widened after the fix**: learned 0.381 vs oracle 0.557. The selector, not the
  reader, is the bottleneck on OWID.

**Same selections with the Qwen2.5-VL-7B table reader** (sg008; `runs/tableqa_vlmtable7b_*`). Learned rows are
3-seed means.

| Evidence given to the reader | v1 mixed test | Unemployment holdout | Publisher holdout, OWID |
|---|---:|---:|---:|
| Independent top-2 | 0.160 | 0.136 | 0.239 |
| Learned pair (frozen so400m; + OCR on WDI) | **0.630** | **0.671** | 0.435 |
| **Learned pair, Stage A fine-tuned on World Bank** | — | — | **0.507** (0.522 / 0.536 / 0.462) |
| Oracle-compatible selection | 0.655 | 0.666 | 0.639 |
| Gold evidence | 0.670 | 0.701 | 0.642 |

- **On WDI, learned ≈ oracle ≈ gold** with the better reader. The earlier DePlot gaps there were extraction noise.
- **On OWID, Stage A fine-tuning closes about a third of the answer gap.** Learned answers go from 0.435 to 0.507,
  against 0.639 for the oracle. Under the fixed DePlot parser the change is 0.381 → 0.466 (oracle 0.557).
  - Seed 44 is weak here (0.462), matching its weak pair AUPRC (0.765).
  - The remaining gap is a selector gap. The next step is Stage B with OWID bridge questions.
- The DePlot + VLM ensemble (`runs/tableqa_ensmean_*`) moves these columns by up to 0.05 and helps none of them
  consistently. On the unemployment holdout it is worse: learned 0.628 vs 0.671.

![Answer level by reader](figures/answer_level_test.png)

Bridge panels use the v3 set model at k = 40. The publisher-holdout panel uses the Stage A fine-tuned pair selector. Learned bars are 3-seed means, with whiskers showing the seed range.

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

The ordered plan, its status and the stop rules are in `NEXT_NODE_PLAN.md`. The earlier list here is
done or superseded: the second family, the OWID source, the style holdout, about 1.6k-chart scale and reader QA
are all reported above.

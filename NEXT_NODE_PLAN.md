# Plan for the next node (updated 2026-11-30 by sachinde on sg001, Slurm 2764045; previous node sg032 / sislam76)

The state, results and evidence are in `reports/preliminary.md` and in `IMPLEMENTATION_STATUS.md`, sections "Round 5"
to "Round 8". This file covers only what to do next, in order. The status of every item is in the tables below.

## 0. Node startup (≈10 min, before any GPU work)

1. **Identity and paths.**
   - Pass `--owner <account>` for whichever account holds the allocation.
   - Data root stays at `/scratch/wjalal/chord` (shared scratch). Check that it is writable:
     `touch /scratch/wjalal/chord/runs/.w && rm $_`.
   - Python: each account needs its own 3.10 env (torch 2.12.1+cu130, transformers 5.12.1).
     - sislam76: `/home/sislam76/.conda/envs/wasif`.
     - sachinde: `/home/sachinde/.conda/envs/chord`.
     - mdalwai: `/home/mdalwai/.conda/envs/chord` (also needs torchvision; see Gotchas).
     - wjalal: `/home/wjalal/.conda/envs/wasif` (torchvision included; also has rapidocr-onnxruntime).
2. **tmux.** Every background job runs in tmux session `claude`, one window per queue. Queue scripts and logs go in
   `/scratch/wjalal/chord/runs/logs/q_<X>_<name>.{sh,log}`; source `q_common_clean.sh` for `cli`, `step`, `tr`, `ev`,
   `tq`, `seeds`. Create windows with `tmux new-window -d -t claude: -n <name> …` (a bare `-t claude` targets the
   active window's index and fails). Run `squeue -j $SLURM_JOB_ID -o %L` first, and don't start a job that can't
   finish before the allocation ends.
3. **Sanity checks.**
   - `CUDA_VISIBLE_DEVICES= python -m pytest -q` should give 216 passed, 2 skipped (sg001, 2026-11-30).
   - Run `nvidia-smi`, and check the job's memory limit: `sacct -j $SLURM_JOB_ID --format=ReqMem`. sg008 had
     80 GB, far below the node's 503 GB (see Gotchas).
4. **Bookkeeping.** `ledger/allocations.jsonl` is absent from this repo copy, so no window's hours have been
   recorded (sg045 wjalal, sg030 sislam76, sg008 sachinde). Ask the user where the ledger lives before running
   `chord budget record …`.

## Status of the previous plan

| Item | Status | Where |
|---|---|---|
| §1 Parallel oracle, `--pool-k` flag | Done: v1 k = 40 eval 42 min → 7 min, byte-identical | Round 5 |
| §2 Deeper pools, matched negatives | Done: depth sweep k = 40 → 100 on v1 and v2; both plateau | Report "Pool depth beyond 50" |
| §3 Readability-aware selection | Closed: upper bound +0.02; prompt / 2× scale variants negative; DePlot + VLM ensemble inconsistent; Qwen2.5-VL-32B reader no better than 7B (answers −0.04) | Report "Where the remaining answer gap comes from" |
| §4 Publisher-holdout selector gap | Done: Stage A fine-tune closes about a third of the answer gap; OWID Stage B bridge reaches 0.857 / 3-chart 0.715 | Report "Stage B on a held-out publisher" |
| §5 Consistency and figures | Done | `reports/figures/` |
| New §1.1 `reproduce_preliminary.sh` | Done (sg016): `scripts/report_tables.py` + `make_figures.py` | Round 6 |
| New §2.1 Derender-then-join | Done (sg016): **solves the synthetic benchmark** (Stage A 0.998–1.000, v1 bridge 0.922 / 3-chart 0.811 vs learned 0.828 / 0.711) | Report "Strong baselines" |
| New §2.2 LLM listwise reranker | Done (sg016): 7B v1 0.23–0.40; 7B v2 0.66–0.73; **32B v2 0.89–0.93 on Stage A (beats the learned pair)** but 3-chart 0.21 / 0.16 on the v1 / OWID bridges | Report "Strong baselines" |
| T1 paraphrased questions | Done (sg031): the rule join collapses, but the **7B-parsed join reaches the pool ceiling** (WDI A 0.709 / 0.714, OWID A 0.996, v1 bridge 0.718 / 0.733, OWID bridge 0.886 / 0.925); given clean pools the learned pair models are paraphrase-invariant (WDI A 0.895 vs 0.903) but the set models lose 0.08–0.09 (question-text coverage features); all stay below the parsed join | Report "Track T1" |
| Visual first stage, answer parse (sg236) | BM25 + ColQwen2 pools, cascade at the ceiling on 10 of 12 sets; LLM question parse for the reader | Report "Extraction with a learned fallback" |
| Dense real charts (sg025, sg040) | OWID, 8 countries × 10 years: fused-pool cascade 0.997 / 0.968 over three reader seeds (ceiling 0.999 / 1.000); answers 0.557 / 0.573 on reference charts. Paraphrased: cascade 0.992 / 0.963 | Report "Dense charts" |
| Dense value reading (sg040) | LoRA on dense charts 0.545 / 0.579, 32B tables 0.470 / 0.489, 1.5x resolution, 'precise' prompt, direct VLM answering: none beats the 15-value reader (0.557 / 0.573) | Report "Dense value reading" |
| Question-conditioned reading (sg002) | Base 7B reads only the needed cells: dense 0.571 / 0.604 vs bar 0.551 / 0.568 (cells 0.64–0.68 → 0.80–0.85 within 5%); **bar met on B only**. Costs 0.03–0.07 on clean tracks (dense-specific) | Report "Question-conditioned reading of dense charts" |
| Second renderer, N = 2 (sg040) | Learned alone 0.415 → 0.770 / 0.205 → 0.775 with two labelled lineages; cascade unchanged 0.964 / 0.970 | Report "Second renderer with two labelled lineages" |
| Composable Recall@k, Alignment-F1 (sg035) | Built (`composable-metrics`), 24 runs: twins cut relevance-only CR to ≤ 0.11 with the reference set in the pool for 0.94–1.00; candidate join / cascade at or near the ceiling; learned models' calibrated acceptance fails off-domain | Report "Composable Recall@k and Alignment-F1" |
| Stage B / C of main.tex (sg045, sg236) | Listwise: small gain, 0.716 vs 0.471 at N = 2; caption dropout: none; GRPO: negative | Report, same section |
| Hybrid: join + learned fallback | Done (sg033, analysis): T4a zero labels A 0.961 / B 0.841–0.864; 2 lineages 0.971 / 0.975 | Report "Extraction with a learned fallback" |
| Cascade, 32B schema reader (sg015) | Rule → VLM-schema → learned; `--hybrid-cascade`. 7B reader: T4a A 0.961 / B 0.864; 32B reader: **0.982 / 0.986 with any learned model** (learned adds ≤ 0.03); clean bridges 0.922; T1 below the parsed join | Report "Extraction with a learned fallback" |
| Density sweep, matched concepts (sg035) | Done: 2 / 4 / 8 countries per chart, frozen readers; reference answers (n8-mix standardized) 0.684 / 0.615 / 0.557, **pre-registered P1 holds** (n2 − n8 +0.12 to +0.14, CIs exclude 0); n2 ≈ T4a (0.686), so the dense drop is density. Cells within 5% 0.72–0.75 / 0.66–0.71 / 0.54–0.57. Gap questions 0.03–0.14 at every n, even with 98.7% of needed cells within 5% (the 2% grade). n12 (1,536-token re-read, 3 seeds) 0.477. Our renderer (dev split) replicates, more steeply: 0.810 / 0.662 / 0.468 / 0.372. Targeted − full +0.02–0.03 at every n (n12 +0.017): no series-count router. **Stage B replicates** (0.689 / 0.652 / 0.573; n2 − n8 +0.142 [+0.081, +0.204]) | Report "Matched-concept density sweep" |
| Selection across density (sg032) | Done: cascade 0.958 / 0.955 / 0.996 / 0.926 (n2 / n4 / n8 / n12) under the frozen dev-tuned β; S1 fails at n12, S2 (learned ≥ 0.90) fails at n2 / n4 / n12, S3 holds. Post hoc: the dev split saturates and picks low β; with β fixed at 2.0 the cascade is 0.996–1.000 at every n and learned falls only at n12 (0.793). Reading degrades with density; extraction-based selection does not | Report "Selection across density" |
| phi-4 reranker, second LLM family (sg032) | Done on the clean bridges (original v2 prompt, no tuning): 0.743 / 0.716 / 0.669, 3-chart 0.415 / 0.306 / 0.299; beats Qwen-32B everywhere, but the learned set models keep the 3-chart lead (+0.30 / +0.42 / +0.42 > CI half-widths). Stage A (lane PHA): 0.956 / 0.921 / 0.906, above Qwen-32B and the learned pair everywhere. Real-renderer tracks (lane PHB): beats 32B on 5 / 6, 0.23–0.44 below the cascade on the bridges, and beats the zero-shot learned set models there (T4a B 0.652 vs 0.243). Paraphrased tracks (sg001, lane PHP): ≥ 32B on 7 / 8; P2 / P3 fail (house B 3-chart 0.442; shallow paraphrase pools) | Report "A second LLM family" |
| 32B reranker 3-chart diagnosis (sg035) | Done, negative for the reranker: v2 names 3 charts on 12 / 53, 9 / 85, 38 / 194 three-chart questions (right on 11 / 12, 9 / 9, 31 / 38). Size-neutral v3 (dev 3-chart 0.151) and coverage-rule v4 (dev 0.264, 2-chart 0.796) both fail their dev gates, so no test runs; the learned set models' 3-chart advantage (0.71) stands. Caveat: v2 on dev scores 2-chart 0.770, so the 0.80 floor was miscalibrated; v4 is +0.035 over v2 on dev | Report "Why the 32B reranker fails on 3-chart questions" |
| Dense value reading: pixel line tracer (sg001) | **Fixed for line charts.** `scripts/line_tracer.py` (gridline lattice + exact line colours + end-label colours; LoRA table fallback), built on train charts only. Pre-registered (lane TR): dense n8 A 0.551 → 0.733, B 0.568 → 0.644, both CIs exclude 0 (sg040's bar met); P3 failed (T4a A −0.043). Post-hoc v2 (lane TR2, block capped at gridlines): dense A / B 0.779 / 0.798, n2 / n4 / n12 0.886 / 0.843 / 0.627, T4a 0.793 / 0.827; cascade answers dense 0.73 / 0.75 | Report "Pixel line tracer" |
| Gap-question grade (sg001) | Sensitivity done (post hoc): tolerance carried through the subtraction lifts gap questions 0.11 → 0.79 at n2; density effect grows (n2 − n8 +0.19 to +0.22). Recommend strict primary + propagated alongside | Report "Gap-question grade, sensitivity analysis" |
| β sensitivity across density (sg001) | Done (post hoc, lane SDS): cascade 0.989–1.000 for every β ≥ 1 at n2–n12; S1's failure was the dev tie rule picking β < 1. Learned pair best at β 2–4 (n12 0.876 at β 8) | Report "β sensitivity curve" |
| Renderer-diverse training (sg001) | Done (lanes MR / MRL / MRA / MRG, all bars held): training on our + the house renderer (no OWID) lifts zero-shot learned sets on OWID's grapher 0.356 → 0.698 (caption dropout 0.873), house B 0.205 → 0.806, house A 0.415 → 0.810; dense B 0.186 → 0.329 with 3-country training (3-chart 0), **0.752 with 8-country mixed training** (lane MRD; cascade 0.964 → 0.981). No more variants on these test splits | Report "Renderer-diverse training" |
| Composable metrics across density (sg001) | Done (lane CM): join / cascade CR 0.96–0.99 at every n; learned acceptance 0.65–0.68 at n4 / n12 | Report "Composable Recall@k" table |
| T4a OWID grapher (real renderer) | Done (sg031). Stage A: **zero-shot learned image-only pair 0.925 vs frozen parsed join 0.373** (pre-registered rule: learned wins); small train split 0.968; post-hoc "Change in" rule → join 0.968. Stage B: **zero-shot set model collapses (0.243 ± 0.226; image-only set 0.352 ± 0.066)**, frozen parsed join 0.327, small train split 0.915 (image-only 0.811), post-hoc join 0.986. 32B reranker 0.700 (A) / 0.600, 3-chart 0.124 (B) | Report "Track T4a" |

## Where things stand (test split, 3 seeds)

| | v1 bridge | v2 bridge |
|---|---|---|
| Best set selection (strict / 3-chart) | **0.828 / 0.711** at k = 50 (pool-trained, top-40 pools); flat to k = 100 (oracle 0.951 / 0.887) | **0.841 ± 0.016 / 0.714** at k = 100 (top-50 pools); k = 80 0.835 / 0.722 (oracle 0.964 / 0.906) |
| Answer accuracy, Qwen-7B table reader | learned 0.550 (k = 50), 0.549–0.553 (k = 80); oracle 0.607; gold 0.718 | learned 0.599 ± 0.011 (k = 80); oracle 0.623; gold 0.728 |
| Answer accuracy, Qwen-32B table reader | learned 0.539 / 0.555, oracle 0.607, gold 0.665: no better than 7B (negative result) | learned 0.56, oracle 0.599, gold 0.689: about 0.04 *worse* than 7B (negative result) |
| OWID bridge, k = 40 (World Bank-only training) | 0.857 ± 0.013 / 0.715 (oracle 0.931 / 0.856); answers 0.584 vs oracle 0.603 vs gold 0.667 | |
| Derender-then-join (7B tables), same pools | 0.922 / 0.811 at k = 50; Stage A WDI v1 1.000, OWID 0.999 | 0.946 / 0.859 at k = 80 |
| LLM listwise, Qwen2.5-VL-32B with reasoning | 0.709 / 2-chart 0.882 / 3-chart 0.208 at k = 50; Stage A 0.927 / 0.914 / 0.886; OWID bridge 0.649 / 0.818 / 0.160 | 0.680 / 0.876 / 0.106 at k = 80 |

What limits the system now:

- **The benchmark no longer separates learned compatibility from explicit extraction.**
  - A hand-written schema matcher over pixel-derived tables matches or beats every learned model on every dataset.
  - The learned model is only level where OCR drops a facet: OWID schooling titles whose role word the 3B OCR
    missed.
  - A 32B zero-shot reranker with reasoning also beats the learned pair model on two-chart questions.
  - What the learned models still do better than the strong zero-shot reranker is assembling 3-chart
    complementary sets (learned set 0.711 vs 32B 0.208 on the v1 bridge).
  - Deciding how the project positions itself is the user's call (§2 below).

- **Set selection has plateaued.** Beyond k = 80 the oracle stops rising, and the learned-to-oracle gap on 3-chart
  questions (0.15–0.19) is the set model's discrimination, not retrieval. Seed spread (3-chart std up to 0.065 on
  v1, n = 53) is as large as most depth effects.
- **Answers are reader-bound.** Learned ≈ oracle; both trail gold by about 0.10–0.13. Selection can't fix this.

## Roadmap beyond the course (sg027, from main.tex and the evidence so far)

User direction (2026-10-30): do the course packaging, *and* keep the project moving past the course plan toward
main.tex. What main.tex proposes, what exists, and what the evidence says to build next:

| main.tex component | Status | Evidence so far |
|---|---|---|
| Virtual schema F(c): 5 facet slots, facet loss from provenance | **Not built.** Linear probe only (`scripts/facet_probe.py`) | Probe reads index axes in-domain (18 / 18, where VLM readers get ≤ 35 / 120); role transfers zero-shot to OWID (275 / 275); transform does not (9–25 / 38) |
| Typed compatibility heads s_ω (compare, ratio, trend, part-of-whole, bridge) | Untyped pair and set models | Pair model is robust on real + paraphrased charts (0.90); set models collapse zero-shot on real charts |
| Query-conditioned alignment requirements | Question parse (7B) for the join only | The parser fixes T1 for the join |
| Late-interaction retrieval (ColPali / ColQwen) | Built (sg236): frozen ColQwen2, fused with BM25 | Paraphrased WDI pool ceiling 0.714 → 1.000; see "Visual first stage" |
| Composable Recall@k, Alignment-F1 | Built post hoc (sg035, `composable-metrics`; the join's `alignment_plan`); `SelectionRecord.predicted_alignment` is still None at selection time | RQ1: relevance-only CR ≤ 0.11 vs reference set in pool 0.94–1.00 |
| Stage C (GRPO with a frozen reader) | Not built (stretch) | Answers are reader-bound; table-qa exists as a reward |
| Scale (100k–500k charts), Plotly / Vega-Lite renderers | ~1k charts per dataset; our renderer, OWID's, and a second house renderer (sg236) | Renderer conventions (index axes) drive the extraction failures |
| Real-harvested track (1–2k human questions) | T4a (automatic GT) only; T4b unstarted | The decisive test of the claim |

**Start here (updated 2026-11-30 on sg001 / sachinde, Slurm 2764045).** Round 11 in IMPLEMENTATION_STATUS.
- **Done on sg001:**
  - *Dense value reading* (the open problem since sg025): the pixel line tracer clears sg040's pre-registered bar on both stages
    (lane TR); its no-harm-on-T4a prediction failed; the post-hoc v2 fixes that and lifts every track (lane TR2). **Team decision
    needed:** accept v2 as the frozen reader, or confirm it on a fresh dense split, before citing v2 numbers as confirmatory.
  - *Gap-question grade*: propagated-tolerance sensitivity; recommendation in the report. *β*: full sensitivity curve; the fix is the
    dev tie rule (largest β on ties) or a fixed β = 2. *Composable metrics* on the density runs.
  - *phi-4 on the paraphrased tracks* (lane PHP; confound: phi-4 wrote the paraphrases): ≥ Qwen-32B on 7 / 8 tracks (P1 holds);
    3-chart 0.442 on house B (P2 fails narrowly); drop ≤ 0.10 on 4 / 8 (P3 fails, mostly shallow BM25 paraphrase pools). Report
    "A second LLM family", paraphrased tracks.
  - *Renderer-diverse training* (lanes MR / MRL / MRA / MRG): the learned models' zero-shot collapse on new renderers was mostly a
    single-renderer training artefact (T4a B 0.356 → 0.698–0.873 with no OWID label); with density-matched mixed training the dense
    bridge goes 0.186 → 0.752 (lane MRD). **Next, if pursued:** confirm on a fresh split (needs new OWID grapher fetches; ask first) and
    try a third training renderer there, not on these test splits.
  - Tests 216 passed, 2 skipped (4 new in `tests/test_line_tracer.py`); `reproduce_preliminary.sh` exits 0, older figures byte-identical,
    new `figures/dense_tracer_test.png`.
- Previous start-here (sg032) follows.

**Start here (sg032, 2026-11-28 / sislam76, Slurm 2490089).** The course deliverable is due at the end of November.
- **Done on sg032 (report, IMPLEMENTATION_STATUS "Round 10", status table):**
  - *Density sweep completed*: n12 has three seeds at 1,536 tokens (0.477), and our renderer replicates the effect more steeply
    (dev split, 0.810 / 0.662 / 0.468 / 0.372; lane RD). Figure `figures/dense_series_count_test.png` now spans 2–12.
  - *Selection across density* (lanes SD / SDE / SDB): the cascade, join and pool ceiling hold at 2–12 countries once β is fixed
    (cascade 0.996–1.000). Under the frozen dev-tuned β, pre-registered S1 / S2 fail at some densities, because the dev split
    (our renderer) saturates and the tie rule picks a low β. The learned pair model is what density reaches first (0.793 at n12).
  - *phi-4 as a second LLM family* (lanes PH / PHA / PHB, original v2 prompt): beats Qwen-32B on 11 of 12 tracks, including
    every Stage A track (0.956 / 0.921 / 0.906, above the learned pair). On the clean bridges the learned set models keep the
    3-chart lead (0.71–0.72 vs 0.30–0.42). On real-renderer bridges phi-4 beats the *zero-shot* learned set models (T4a B 0.652
    vs 0.243), and the cascade is best everywhere.
  - Code: `evaluate --fixed-beta` (diagnostic); `llm-select` text-only path (`microsoft/phi-4`); `density_sweep.py --split dev`.
    Tests 212 passed, 2 skipped. `scripts/reproduce_preliminary.sh` exits 0, and every older figure is byte-identical.
  - Slide drafts for all of this: `reports/slides/draft_sg035_frames.tex` (the teammate's `chord_overview.tex` is untouched).
- **Done on sg035:** see IMPLEMENTATION_STATUS "Round 9" (density sweep, reranker 3-chart diagnosis, §1.1 / §1.3 packaging,
  `predicted_alignment`).
- **Waiting on the team. Don't decide these alone; ask, or work around them:**
  - **the gap-question tolerance** (`chord/evaluation/reader.py:54`, 2% strict). With 2 OWID countries and targeted reads,
    98.7% of needed cells are within 5% yet only 0.10 of gap questions pass; on our renderer at n2, where reading is near-exact,
    0.27–0.46 pass. The grade caps gap questions unless reading is near-exact;
  - **the series-count router**: not supported (targeted gain +0.02–0.03 at 2, 4, 8 and 12 series). Recommend dropping it;
  - **β tuning for zero-shot transfer** (new, sg032): `evaluate` tunes the compatibility weight on the track's own dev split,
    which saturates on easy in-renderer dev questions and then picks a low β that hurts OWID test. Options: fix β in advance
    (e.g. 2.0, n8's choice), tune on a harder or held-out-renderer dev split, or report β sensitivity. Existing reported numbers
    use the frozen protocol and are unchanged;
  - **how to scope the learned-model claim**: learned set compatibility beats two zero-shot LLM families on 3-chart sets
    in-renderer, but zero-shot on new renderers it loses to phi-4, and the extraction cascade beats everything everywhere;
  - the Composable Recall@k / Alignment-F1 definitions; legend placement in the renderer (needs new datasets); slides
    content (§1.6), GPU-hour accounting (no ledger), T4b.
- **Safe to do without asking (CPU):** `scripts/reproduce_preliminary.sh` after new runs; `composable-metrics` on the
  `eval_dense_n*_rrf_k20` runs if the definitions are accepted; merging nothing into `chord_overview.tex`.
- **GPU.** No GPU experiment is pending. Don't run more dense-reader variants on the current dense test split, or more
  reranker prompt variants on the bridges. Possible next lines, each needing a header bar first: phi-4 on the paraphrased
  tracks (T1, T4a × paraphrase; the 32B rows exist); the selection-across-density sweep with a β rule fixed in advance
  (would turn the post-hoc `_beta2` diagnosis into a pre-registered result).
- **Gotchas (sg035):** never insert text into a running queue script (bash reads by byte offset; append or same-length edits
  only). The sg035 `left()` helper misreads squeue's sub-hour `MM:SS`; the sg032 scripts use a fixed version.

**sg002 (read this first): question-conditioned reading fixes most dense cell reading but meets the bar on Stage B only.**
- **Tool.** `targeted-read` (`chord/evaluation/targeted_read.py`) asks the VLM for only the cells a question needs on one selected chart:
  the chart's own series labels that the question mentions (from its full-table transcript and OCR) × the years of the LLM answer parse.
  The reply becomes a table for the unchanged reader via `table-qa --targeted`; `--adapter` loads a table LoRA. Analysis:
  `scripts/targeted_cells.py` (needed-cell accuracy), `scripts/targeted_tracks.py --tag 7b|lora` (answers per track).
- **Dense.** Base 7B: needed cells within 5% 0.64 / 0.68 → 0.80 / 0.85; answers 0.571 / 0.604 vs the bar 0.551 / 0.568. The pre-registered
  rule (both stages) is **not met**: B +0.035 [0.004, 0.065], A +0.021 [−0.016, 0.058]. 32B targeted is worse (0.552 / 0.551), LoRA
  targeted similar (0.564 / 0.608). Paraphrased questions: 0.574 / 0.607. Three reader seeds: 0.572 / 0.604 (bar readers 0.557 / 0.573).
- **Not a general reader.** On clean WDI / publisher-holdout tracks base-7B targeting costs 0.04–0.07 (LoRA 0.01–0.05), T4a 0, house
  renderer 0 (prediction held). Every non-dense reference chart has ≤ 3 transcribed series, dense 4 or 8: a series-count router is the
  natural design (threshold seen post hoc; not built).
- **What caps dense answers.** Gap questions (196 / 679 per stage) under the strict 2% tolerance; lenient +0.05 on both stages (post hoc).
- **Next (none started).**
  - If the team wants the dense result as a method: build the router (`table-qa --targeted-min-series 4`) and pre-register it on a new
    dense split or renderer before running; do not tune on the current test split.
  - Decide whether the gap-question tolerance (2% of an 11-point gap ≈ ±0.23) is the intended grade for differences of two read values.
  - sg035's two small items still stand (`SelectionRecord.predicted_alignment`; metric definitions).
- **GPU left idle from 07:00 (about 2 h) on purpose.** Every planned question was answered; more dense-reader variants on the same test
  split would be tuning against the bar.
- **Handoff.** The sg002 work was committed as `40a81ad` ("MDalwai; cycle 4"); `/scratch/wjalal/chord/handoff_sg002` is obsolete.

**sg035 (read this first): main.tex's structural measures exist.**
- **Tool.** `composable-metrics --eval-dir runs/<eval run>` computes Composable Recall@k and Alignment-F1 post hoc for every method of an
  `evaluate` / `evaluate-sets` run (`chord/evaluation/composable.py`). The definitions are mine and are documented there for the team to
  accept or change. `scripts/composable_summary.py` tabulates the `runs/cm_*` runs, and the report has the results on 24 runs.
- **RQ1 holds by a wide margin.**
  - Relevance-only top-2 has a CR of at most 0.11, while the reference set is in the pool for 0.94–1.00 of questions.
  - On the WDI v0 twin-density sweep, ordinary Recall@20 stays at 0.924, while relevance-only CR@20 falls from 0.848 to 0.015
    (`figures/composable_recall_density_test.png`).
- **The candidate pipeline.** Its CR is at or near the pool ceiling, and its join's Alignment-F1 is 0.92–1.00.
- **The learned models (negative).** Off-domain, their CR falls far below their strict success: T4a A on fused pools has a CR of 0.515
  against a strict success of 0.998. Their dev-calibrated scores stop accepting gold sets and accept twin sets, though they still rank the
  gold set first. So main.tex's "calibrated scores as graph-edge weights" does not transfer across publishers zero-shot.
  - Two labelled lineages largely restore it for pairs: T4a A 0.483 → 0.857, house A 0.283 → 0.874.
  - They partly restore it for sets: T4a B 0.077 → 0.309, house B 0.000 → 0.569.
- **sg040's GPU item is done.** `llm32b_v2_denseb_rrf_k40` (the 32B reranker on the dense bridge's fused pools) finished on sg035: 0.582
  (3-chart 0.053) against the cascade's 0.968. No planned 32B run is left.
- **Next.** The open problem is still value reading on dense charts (about 60% of cells within 5%). Two smaller items:
  - Fill `SelectionRecord.predicted_alignment` at selection time from `DerenderJoinScorer.alignment_plan`; it is post hoc only now.
  - Decide with the team whether these metric definitions stand. The few-shot result suggests reporting calibrated acceptance alongside
    strict success for learned models.

**sg040 outcome: dense-chart value reading is not fixed by adaptation or size.** Fixed before any result: a reader must beat the 15-value LoRA
reader's reference-chart answers (0.551 / 0.568) by more than the CI on both stages. A LoRA table reader trained on dense charts gives 0.545 / 0.579 (3 seeds);
the 32B as a table reader 0.470 / 0.489. About 60% of cells are read within 5% by every reader. 1.5x resolution (0.480 / 0.524), the 'precise'
prompt (0.513 / 0.517) and direct VLM answering (32B 0.482 / 0.489) do not either. The 32B reranker on the cascade's fused pools
(`llm-select --ranks-run`): dense pairs 0.736 vs cascade 0.997. House track with two labelled lineages: learned alone 0.415 → 0.770 (pairs), 0.205 → 0.775
(sets), cascade unchanged 0.964 / 0.970.
(sg040's request to resume `llm32b_v2_denseb_rrf_k40` ran on sg035; see above.) The selection side is at the ceiling on every track; value reading on dense charts (about 60% of cells within 5%) is the open
problem, and no inference-time lever or adaptation tested so far moves it. The sg025 cut-off evaluations finished (lanes R*): three
reader seeds confirm sg025; paraphrased fused pools keep the ceiling.

**sg025 outcome: dense real-chart track** (`configs/data/chartlake_lite_dense{,_bridge}.yaml`; lanes DR, D, DE, D2, D2E).
main.tex's hypothesis that extraction is less reliable on visually dense charts, tested on OWID exports with 8 countries × 10 years, with
the comparison fixed before any result. **Selection holds, reading is lower:** fused pools, seed-42 readers, cascade 0.996 / 0.964 (ceiling 0.999 / 1.000), but answers about 0.55–0.58; reference charts
0.551 / 0.568 vs 0.686 / 0.691 on T4a (between tracks, concepts differ, so not attributable to density alone). The learned-side bar is narrowly not cleared: N = 2
fallback on sets 0.988 vs candidate 0.965 [0.937, 0.988], better on all three seeds. Reranker 0.760 / 0.624. Paraphrased pairs: cascade 0.992.
(The cut-off evaluations were finished on sg040 by `q_D2R_dense_resume.sh`, split into four lanes.) OWID's robots.txt has no disallow rule (checked 2026-11-05). `reports/progress_report.tex` (dated Nov 3) predates sg236 and sg025.

**sg236 outcome.** Two open weaknesses closed. (1) Retrieval: BM25 fused with frozen ColQwen2 lifts the pool
ceiling (T1 WDI A 0.714 → 1.000, T1 v1 bridge 0.733 → 0.956); the candidate pipeline's cascade reaches the ceiling on 10 of 12
sets. (2) Answers under paraphrase: an LLM question parse for the reader (dev: operation 1.000, program 0.985); with both fixes T1
WDI A answers go 0.453 → 0.762 (gold 0.748). Stage B / C of main.tex were evaluated: listwise helps a little, caption dropout does not,
GRPO does not help. Freeze for T4b: fused pools, 32B schema + LoRA y-axis, LoRA tables, cascade, LLM question parse.
Second-renderer track (`chord/data/house_renderer.py`, zero-shot): cascade within 0.015 of the ceiling on fused pools, while the learned
pair model alone falls to 0.415 (0.925 on OWID's charts), so its zero-shot transfer is renderer-specific, not general. The
progress report (`reports/progress_report.tex`, dated Nov 3) predates all of this.

**sg010 outcome.** The candidate frozen pipeline (32B schema reader + LoRA y-axis answer, LoRA
tables in the join, cascade with the zero-shot learned fallback; trained only on synthetic provenance) reaches the
oracle or the retrieval-pool ceiling on every track measured: clean Stage A (1.000 / 0.999), clean bridges (0.942 /
0.931), T4a (0.981 / 0.986, oracle 0.982 / 1.000), T1 (0.714 / 0.996 / 0.733 / 0.925, all ceilings), T4a × paraphrase
(0.930 / 0.923, oracle 0.932 / 0.955). OWID labels add nothing once the 32B reader is in. The open weakness is answers
under paraphrase on WDI v1 (0.471 vs gold 0.641). **Freeze this pipeline and pre-register it for T4b**; the learned
component's measured role is the fallback (T4a × paraphrase B: 32B join 0.920 → cascade 0.923; with the 7B reader it
carries far more). Seeds: schema LoRA 3 seeds (sg020, identical), table LoRA 3 seeds; sg010 retrained seed-42..44
replicates (`*_r42` .. `*_r44`) because sg020 adapter weights are owner-only (see Gotchas).

**sg020 outcome.** Roadmap item 1 is answered, and the answer is *provenance-trained VLM readers*,
not a learned encoder:
- Fine-tuning the SigLIP encoder (with or without a facet loss) destroys transfer to OWID (T4a A pair 0.925 → 0.20–0.43).
- A LoRA-trained 7B **schema reader** (`scripts/schema_lora.py`, 7 min of training on 612 synthetic charts) reads our
  renderer's relative axes perfectly (120 / 120, 185 / 185, 0 false) and keeps the frozen VLM's OWID reading; its
  VLM-schema join alone reaches the oracle on the clean v1 bridge (0.942) and beats the rule join on the OWID bridge
  (0.927 vs 0.894). Seeds 42 / 43 identical; seed 44 evaluated in lane E44.
- A LoRA-trained 7B **table reader** (`scripts/table_lora.py`) lifts our-renderer cells within 5% from 0.80 to 0.91
  and answers on the clean bridges by 0.05–0.13 (cascade 0.613 → 0.730 / 0.633 → 0.686); roughly neutral on OWID.
- Untuned combinations to finish evaluating: 32B schema + LoRA y-axis (`lora32schema_*`, lane L32: T4a A 0.927 /
  cascade 0.982), 32B + linear facet OR (`facetor32b_*`), and the facet OR under paraphrase (lane FOX).

Next, in order:
1. **Finish and freeze the extraction stage for T4b** (sg010: the candidate reaches the oracle on 3 of 4 sets and
   0.986 / 1.000 on T4a B; under paraphrase in lane C4): LoRA schema reader (y-axis) on top of the 32B reader, LoRA
   table reader for answers, cascade with the learned fallback. Both LoRA readers have 3 seeds (sg020).
2. **LoRA readers few-shot on OWID** (`--keep-lineages 2`): do two labelled lineages remove the OWID false positives
   and the small OWID cell-accuracy loss of the table reader?
3. **Answer accuracy with LoRA tables everywhere** (T1, T4a × paraphrase) and the LoRA tables inside the join
   (`--derender-join runs/loratable7b_*`), not only for answers.
4. Then the remaining roadmap items below (second renderer, metrics, ColQwen2, T4b, Stage C).
5. Reruns cut off at the end of sg020 (if `*_INVALID_cutoff` exists): `evalsets_lora32_pubbridge_k40` (lane L32's last
   step, 32B + LoRA y-axis on the clean OWID bridge) and `evalsets_loraschema_s44_pubbridge_k40` (lane E44's last step).
   Run CPU evaluations with `OMP_NUM_THREADS=1` and at most ~24 workers in total (sg020 load reached about 63).

Ordered next steps (GPU nodes):

1. **Facet heads as a method component.** Train facet slots (transform, role, time span, entity set, measure) on
   the synthetic provenance with a facet loss, jointly with the pair objective. Use them (a) as the extraction stage
   of the cascade in place of the VLM schema reader and (b) as auxiliary features of the pair / set models. Then
   few-shot facet adaptation on T4a train lineages (N = 2 / 5 / 10), since the transform facet does not transfer
   zero-shot. This is the method main.tex proposes, and the probe says it targets exactly the VLM readers' failure.
   Probe evidence (sg027): 2 labelled OWID lineages take the relative facet from 9 / 38 to 38 / 38 (2 false
   positives); the log facet needs a better signal on OWID (75 false positives).
   **sg020 results:** encoder fine-tuning (with or without the facet loss) destroys transfer (T4a A pair 0.925 →
   0.20–0.43), so keep the encoder frozen. A linear facet head on the frozen embedding *OR* the frozen VLM's answer
   (`facet_schema.py --combine or`) takes the cascade to the oracle on both clean bridges (0.942 / 0.931) without
   changing T4a; it is the current candidate extraction stage for the pre-registered cascade.
   **Started, not finished (sg027, stopped at the node switch):** `scripts/facet_schema.py` built
   `runs/facetschema7b_{bridge,pubbridge}` (the 7B VLM schema with its relative / level answer replaced by a linear
   facet head trained on each dataset's train charts; 114 / 960 and 138 / 1415 answers changed). The evaluation
   (lane FS, CPU, about 45 min each) was stopped; partial dirs are `evalsets_facetschema_*_INVALID_stopped`. First
   thing on the next node:
   `bash /scratch/wjalal/chord/runs/logs/q_FS_facetschema.sh bridge chartlake_lite_wdi_v1_bridge 50` and
   `... pubbridge chartlake_lite_publisher_holdout_owid_bridge 40` (tmux, one window each). Compare the VLM-schema
   join and cascade with `evalsets_hyvlm_*` (0.718 / 0.812) and the rule join (0.922 / 0.894).
2. **A second renderer** (Plotly or Vega-Lite) with different index / relative / log conventions. It gives a
   renderer-holdout track with exact ground truth and no scraping (FRED was abandoned over robots.txt).
3. **Composable Recall@k and Alignment-F1.** Once facet heads exist, `predicted_alignment` can be filled.
4. **ColQwen2 late-interaction retrieval** as the independent visual retriever (and to lift the T1 pool ceiling).
5. **T4b** (team annotation), with the cascade pre-registered; then Stage C if time allows.

## 1. Course deliverable (due late November): packaging, not new experiments

The preliminary deliverable in `PROMPT.md` §1 is met scientifically. What is missing is the Phase 4 packaging and
the presentation outputs in `CHORD_implementation_plan.md` §11. This is CPU work and needs no GPU node.

1. ~~**`scripts/reproduce_preliminary.sh`**~~ Done on sg016 (`bash scripts/reproduce_preliminary.sh <data-root>
   <python>` writes `reports/tables_generated.md`). Extend `scripts/report_tables.py` with the answer-level and
   depth tables.
2. **20–50 hand-reviewed edge cases.** The sheet is ready (sg016): `reports/edge_cases/edge_cases.{md,csv}` holds 51
   stratified sets (11 strata: twin type × oracle verdict, plus bridge unions) built by
   `scripts/edge_case_sheet.py`. **A team member has to fill `human_verdict` / `notes`**; then report the agreement
   and the disagreements.
   - 2026-11-23: handed to an outside reviewer as a blind pack (`scripts/edge_case_review_pack.py` →
     `/scratch/wjalal/chord/edge_case_review{,.zip}`): 45 unique items (6 duplicate cases merged), shuffled, no oracle
     labels. The item → case key is `reports/edge_cases/review_key.csv`. When the answers CSV comes back, run
     `scripts/edge_case_review_import.py --answers <file>`; it fills `edge_cases.csv` and prints the agreement.
   - **Done 2026-11-24.** Both reviewers' answers imported (all 51 cases; raw files in `reports/edge_cases/reviewer_answers/`). Agreement 39 / 45 items. The 6 disagreements:
     3 legend occlusions and 1 unreadable flat line (oracle right about the data, but not readable), 2 reviewer misses
     of "total" measure swaps. Report: "Human review of the oracle's edge cases". Open: whether to fix legend
     placement in the renderer.
3. ~~**Failure gallery.**~~ Done (sg016): `scripts/failure_gallery.py` → `reports/figures/gallery/01…09.png`
   (top-2 same-measure and twin errors, learned success, LLM same-measure, bridge success and twin error, retrieval
   miss, join OCR-role omission, join unit-in-title). A reader-misread panel is still missing.
4. ~~**Demo.**~~ Done (sg016): `scripts/demo_panel.py` → `reports/figures/demo_panel.png`. Top-2 takes a time-sliced
   twin and can't answer; CHORD and the join take the unit-converted twin and answer correctly.
5. ~~**Report clean-up.**~~ Done (sg016): title, Limitations and Compute accounting rewritten. Add sg016's row to
   the compute table (done, counted about 2 h before the job ended; the last 32B run is not in it).
6. **Slides**, per `CHORD_implementation_plan.md` §11, including per-member work and GPU hours (needs the ledger).

## 2. Publication: baselines and positioning

Items 1 and 2 ran on sg016. Their result changes what the paper can claim: on these clean synthetic charts,
explicit extraction plus hand-written rules reaches the oracle.

**Decision (user, 2026-10-25): method paper.** The claim to support is that learned compatibility beats explicit
extraction + rules when the conditions the rules rely on break. The current data can't show that, because every
condition the join needs holds by construction. The join relies on four things:

1. The role ("female", "male") and the concept are printed in the title, and OCR reads them.
2. Question wording matches the title words (the join requires the concept tokens to be a subset of the question
   tokens, so the questions come from the same templates as the titles).
3. The twin families are the eight the rules encode (index base, unit, year range, entity coverage).
4. The derendered tables are accurate enough to check (entity, year) coverage.

Each new test track breaks one of these, keeps the gold sets and the oracle, and needs no new training data
(train on the clean splits, test on the track). These are the "new data where extraction fails":

- **T1 paraphrased questions** (breaks 2): an LLM rewrites each test question, e.g. "jobless rate among women" for
  "unemployment, female". Cheapest track, text only, no re-rendering.
- **T2 degraded titles** (breaks 1): re-render the test charts with the role or concept moved to a legend or
  subtitle, abbreviated, or dropped from the title, so it is visible in the plot (line colours, legend) but not in
  the title line. This is the failure already seen on OWID, where 22 of 28 join misses are OCR omissions.
- **T3 unseen twin families** (breaks 3): per-capita vs absolute, a different index base year, smoothed vs raw,
  and cumulative vs per-period. No rule encodes these, but the oracle can still check them from provenance.
- **T4 real charts** (breaks 1, 2 and 4 together): a few hundred human-verified questions over real OWID, Pew or
  agency figures. This is the expensive one, and it is RQ2 anyway.

Order: T1, then T2, then T3 (all synthetic, about one node each), then T4. Report the join and the 32B reranker on
every track. If the learned model doesn't beat the join on T1 to T3, the method claim fails, and we should know
that before building T4. Fallback: write it as a benchmark paper, with derender-then-join as the strong structured
baseline that solves the clean track. `main.tex` (§Evaluation Plan, last paragraph) allows either framing.

### Outcome of T1 and the positioning discussion (sg031, 2026-10-26)

- **T1 ran** (report, "Track T1"). The rule join collapses on paraphrases (WDI Stage A 1.000 → 0.359, OWID 0.999 →
  0.393). But a 7B question parser (`join-parse`, `--join-parse`) restores it to the pool ceiling: 0.709 against
  a ceiling of 0.714 on WDI, 0.996 against 0.996 on OWID, ahead of the learned models by 0.18–0.41. T1 therefore
  breaks hand-written *question* rules only.
- **User decision:** the reference baseline is the join with the 7B question parser. The paper should compete on
  cost, option (b).
- **Cost measurements** (run records, A100):

  | Step | Cost |
  |---|---|
  | OCR, 3B VLM | 0.53 s/chart, needed by every method for the BM25 pools |
  | SigLIP so400m embedding | 0.044 s/chart |
  | Derender, 7B tables / DePlot | 0.78 / 0.60 s/chart |
  | Query: join | 1–79 ms, plus a 21 ms batched parse |
  | Query: learned pair / set model | 2.5 ms / 363 ms |

  - The learned path saves only the derender step: 0.58 against 1.31 GPU-s per chart (2.3×).
  - An OCR-free path is not viable. Frozen SigLIP text→image retrieval is at chance, and trained dense retrieval
    was negative in Round 5.
  - CPU OCR (`rapidocr-onnxruntime` 1.4.4, now installed in `envs/wasif`) is worse than the 3B VLM OCR:
    - country names found 62/72 vs 68/72 on WDI and 73/84 vs 84/84 on OWID;
    - role words 21/26 vs 26/26 and 16/29 vs 20/29;
    - spaces are often dropped ("Maleunemploymentrate");
    - it is slower: 3.3 s/chart per process.
  - So on this benchmark the measured cost case is weak.
- **Fallback hybrid** (post hoc, from existing rows): use the join, and fall back to the learned set model when the
  join finds no joinable set. It reaches the oracle on the v1 bridge (0.942) and v2 bridge (0.961), and 0.914–0.931
  on the OWID bridge (oracle 0.931). The learned model's wins are exactly the join's misses: 4–5 questions on WDI,
  15–28 on OWID, mostly 3-chart. On the synthetic tracks the headroom is 0.02–0.04, so the benchmark is saturated.
- **Consequence:** whether there is any method claim is decided by real charts (T4 below). T2 and T3 are deferred.
  Any rule they break is one a VLM schema reader could likely patch, as the parser did for T1.

### T4 pilot scope (decisive experiment for the method claim)

Pre-registered decision rule:

- Freeze the parsed join (rules + `join-parse` prompt), the learned models and the hybrid gate before building T4.
- The method claim survives only if the learned model or the hybrid beats the parsed join by more than the group
  bootstrap CI on T4a or T4b. Otherwise, write the benchmark-and-analysis paper.
- Report the 32B reranker and top-2 alongside, as everywhere else.

**T4a — real renderer, automatic ground truth (OWID grapher; about one node including code).**

- **Images.** OWID's own exported charts (CC BY 4.0), with the chart's CSV as ground truth and `metadata.json` for
  title, subtitle, unit and citation. Verified on sg031: `<slug>.png` / `.svg` honour these URL parameters:
  - `country=A~B~C` and `time=Y0..Y1` (entity and time slices);
  - `yScale=log`;
  - `stackMode=relative` (title becomes "Change in …": the relative-change / index twin);
  - `tab=discrete-bar` (single-year bars with value labels).

  The images have real conventions: subtitle, source and note lines, labels at line ends instead of a legend box,
  and a logo. Probe images are in the sg031 scratchpad; refetch as needed.
- **Twin families from URL parameters.**
  - time_slice: `time=`.
  - entity_drop: `country=`.
  - log_display: `yScale=log`.
  - Relative / index: `stackMode=relative`.
  - chart_type_variant: `tab=discrete-bar`.
  - measure_swap: the total or other-sex slug.
  - entity_split, for 3-chart bridges: the same slug with two country subsets.
  - unit_convert is not available.
- **Step 1 is the slug list.** We need single-role line charts with female, male and total versions for at least 4
  measure families. Slug naming is irregular:
  - `female-labor-force-participation-rates`, `labor-force-participation-rate`, `unemployment-rate` and
    `life-expectancy` exist;
  - `male-labor-force-participation-rates`, `unemployment-rate-men` and `life-expectancy-of-women` return 404;
  - `mean-years-of-schooling-female` returns 301.

  Search OWID's chart catalogue, follow redirects, and record each slug's title and columns. Drop families without a
  single-role male chart.
- **Gap filling.** OWID fills gaps in charts ("closest value within 10 years"; see the schooling note), so plotted
  values can differ from the CSV rows. Keep only series with no gaps in the window, or check the metadata
  tolerance, so the oracle stays exact.
- **Size.** About 6 families × 10 lineage groups × 8 renders = 500–1,000 images, and about 300 test questions from
  the templates, plus the T1 paraphrases. Fetch at 1 request/s, cached, with SHA-256 snapshots, as `owid.py` does:
  about 30 min.
- **Code.**
  - A new adapter `chord/data/owid_grapher.py` (fetch, snapshot, URL spec instead of `RenderSpec`).
  - A builder path that takes external images instead of rendering them.
  - Then the existing chain: `ocr` → derender → `encode` → `join-parse` → `evaluate` / `evaluate-sets`.

  GPU: about 1 h per 1,000 charts. Main condition: models trained on the synthetic splits, not retrained.
  Optional second condition: fine-tune on a T4a train split.
- **Human check.** One reviewer, a stratified sample of 150 questions. Is the gold set answerable from the images,
  and are the twins really invalid? About 3–4 person-hours.
- **Expected risk.** OWID titles are clean, so the parsed join may saturate again. The learned models face a
  renderer shift; the OWID publisher holdout already cost them 0.3 on Stage A. T4a alone may not separate the
  methods, which is why T4b exists.

**T4b — charts in the wild, human-annotated (team, 2–3 weeks, in parallel).**

- **Size.** 100–150 questions over heterogeneous real figures: statistics agencies, Eurostat, OECD, World Bank and
  Pew reports, and openly licensed papers. Dense layouts, small text and multi-panel figures are where OCR and
  derendering are actually noisy.
- **Per question.** 2–3 gold charts and 2–4 hard negatives (same topic; other year, group or definition), collected
  by one member, who transcribes by hand only the cells the answer needs. A second member verifies. Scoring: the
  selected set must equal a human-verified sufficient set. Hand labels replace the program oracle.
- **Effort.** About 10–15 min per question including verification: 20–35 person-hours across four members.
- **Licensing.** Keep only redistributable figures, or release URLs and SHA-256 hashes instead of images.
- **Open questions for the team:**
  - who annotates;
  - images or URLs in the release;
  - whether T4a may have a train split.

**Timeline.** T4a is one node (code, build, evaluation) and fits the course deadline. T4b annotation runs in
parallel and is evaluated on a later node; the paper needs both.

### T4a outcome (sg031) and what comes next

The user chose a small T4a train split: 10 of 48 grapher lineages. A zero-shot control was added on the same test
set. Results are in the report, "Track T4a".

- **Stage A.** The pre-registered claim holds: the zero-shot image-only learned pair model scores 0.925 against
  0.373 for the frozen parsed join.
- **Stage B.** It does not hold zero-shot:
  - the set model with OCR features scores 0.243 ± 0.226, and the image-only set model 0.352 ± 0.066;
  - the frozen parsed join scores 0.327.
- **Small split.** Ten in-domain lineages recover the learned models to 0.968 (A) and 0.915 (B).
- **Post-hoc rule.** One rule ("Change in" / "+N%" marks a relative series) recovers the join to 0.968 / 0.986.
- **Defensible claim:** the cost of adapting to a new publisher. The learned model needs a few labelled lineages,
  with no diagnosis. Extraction needs a person to find and encode each convention, and is then more accurate.

Next, in order:

1. **Finish the 32B runs.**
   - `llm32b_v2_t4a_owidg_k20` and `llm32b_v2_t4a_owidgb_k40` ran in lane T4Z at about 28 s/question.
   - The deferred T1 32B runs:
     - `llm32b_v2_t1para_wdi_v1_k20` finished: 0.646, against 0.927 clean;
     - `llm32b_v2_t1para_bridge_k50` finished: 0.549 / 3-chart 0.151, against 0.709 clean.
     - `llm32b_v2_t1para_pubhold_k20` finished (sg033): 0.893, against 0.886 clean.
     - `llm32b_v2_bridge2_k80` (v2 bridge clean) finished (sg033): 0.680 / 3-chart 0.106.
     - `llm32b_v2_t1para_pubbridge_k40` finished (sg033): 0.653 / 3-chart 0.149, against 0.649 / 0.160 clean.
     - All planned 32B runs are now done.
   - Replies are cached, so re-running the lane's `llm` commands resumes them.
2. ~~**Few-shot curve on T4a**~~ Done (sg031, `--keep-lineages N`).
   - Stage A pair model, N = 0 / 2 / 5 / 10: 0.925 / 0.944 / 0.946 / 0.968.
   - Stage B set model: 0.243 / 0.471 / 0.839 / 0.915.
   - About 55 labelled questions take Stage B from collapse to 0.84.
3. ~~**VLM schema reader as an extraction baseline**~~ Done (sg031, `derender --kind vlm_schema`,
   `--join-vlm-schema`). T4a A 0.784, B 0.798; clean WDI v1 A 0.913 (it misses our renderer's index axes).
   Zero-shot it beats the learned set model on B (0.80 vs 0.24–0.35) and trails the learned pair on A (0.78 vs
   0.93). Original note: A 7B VLM reads each chart image: role, relative/indexed or
   absolute, years shown. This is the "automatic adaptation" a reviewer will ask for instead of a hand-written
   rule. If it fixes T4a without examples, the adaptation-cost claim weakens.
4. **T4b** (team annotation, scoped above). It decides whether conventions in the wild are many (favouring
   learned adaptation) or few (favouring rules).
5. **Hybrid result (sg033, `scripts/hybrid_fallback.py`).** VLM-schema join with a learned fallback (used when the
   join finds no joinable set):
   - zero labels: T4a A 0.961, B 0.841–0.864, ahead of every single method;
   - with 2 labelled lineages: 0.971 / 0.975, level with the hand-repaired join.

   **Proposed paper claim:** complementarity. Learned set compatibility covers what extraction abstains on.

   **Pre-register it for T4b** as the method: VLM-schema join, learned fallback, gate = join score 0, fixed
   models. Freeze the VLM prompt, the parser prompt and the gate before any T4b chart is seen.

   Done (sg033): `--hybrid-fallback` on `evaluate` / `evaluate-sets` reports every join × learned model as
   `fallback__<join>__<learned>`. On T4a Stage A (`eval_t4a_owidg_hybrid_k20`, run on CPU) it reproduces the row
   analysis exactly: 0.952 / 0.970 / 0.961. Stage B (`evalsets_t4a_owidgb_hybrid_k40`) matches too.
   T1 v1 bridge (`evalsets_hy_t1para_bridge_k50`): rule join 0.354 → hybrid 0.576; parsed join 0.718 → 0.728.
   T1 OWID bridge (`evalsets_hy_t1para_pubbridge_k40`): rule join 0.329 → 0.818; parsed join 0.886 → 0.913
   (ceiling 0.925). The hybrid beats both parts under paraphrase too.

   **Caveat before pre-registering (sg033).** On the clean v1 bridge the VLM-schema join scores 0.718 (rule join
   0.922), with twin confusion 0.233 and only 11 / 206 abstentions, so the fallback cannot help
   (`evalsets_hyvlm_bridge_k50`). It reads our renderer's index axes as levels and doesn't abstain. The hybrid
   works only when extraction abstains where unsure. Decide, before seeing any T4b chart, which extraction stage to
   pre-register: the VLM-schema join (abstains on OWID, not on our renderer), or one with a stricter abstention
   rule. Any new rule must be fixed on the synthetic and T4a *train* charts only.
   - Done (sg015): the cut-off OWID bridge check, rerun as `evalsets_hyvlm_pubbridge_k40`: VLM join 0.812 (rule
     0.894), hybrid 0.816. Same failure as v1.
   - **Candidate (sg015): the cascade** rule join → VLM-schema join → learned (`scripts/hybrid_fallback.py`,
     second table). Within 0.02 of the better two-stage hybrid on every track (clean WDI A 1.000, bridges
     0.922 / 0.922, T4a A 0.961, T4a B 0.864 zero-shot / 0.975 at N = 2). Order chosen after seeing the sg033
     runs, so T4b is its first real test. Runnable as `--hybrid-cascade` (matches the rows on T4a A).
   - **sg015 results that change the picture:**
     - With a Qwen2.5-VL-32B schema reader (same frozen prompt), extraction closes T4a with zero labels:
       VLM join alone 0.927 / 0.957 (A / B), cascade 0.982 / 0.986 with *any* learned model. The learned
       component adds ≤ 0.03. A reviewer's strongest zero-label baseline is now this pipeline.
     - Neither reader handles our renderer's index axes (prompt semantics), so on the clean bridges only the rule
       join works; the cascade keeps 0.922.
     - Under paraphrase (T1) the 7B cascade trails the parsed join + learned by 0.04–0.07.
     - The 32B reader is worse than 7B on our renderer and under paraphrase (index axes); its gain is OWID-specific.
     - At the answer level the 32B cascade does *not* win on T4a with the frozen reader (0.559 / 0.591 vs the 7B
       cascade's 0.588 / 0.645 at N = 2), but that is a reader artifact (sg027): the frozen reader cannot read
       OWID "Change in" charts. With the post-hoc `--change-charts` reading the 32B cascade answers 0.673 / 0.705,
       level with the oracle set.
     - A second real publisher (FRED, T4c) was built but abandoned: robots.txt disallows the chart-image endpoint.
       Any new real-chart source must allow automated image access (check robots.txt and terms first).
     - **T4a × paraphrase (sg027), the closest proxy for T4b:** learned pair 0.902 vs frozen parsed join 0.332
       (Stage A), so the pre-registered rule is met on the proxy. But the 32B-schema join recovers (0.891 A,
       0.911 B) and zero-shot set models collapse on B (0.22–0.27). Learned compatibility helps on pairs and with
       a weak extraction reader; set assembly on real charts still needs labels.
   - **Decision needed (user / team):** what T4b must show. The method claim now needs learned compatibility to beat
     the 32B-schema cascade on charts in the wild, where conventions may be unlike OWID's. Otherwise the paper is
     the benchmark-and-analysis one, with the cascade as its strong baseline.

1. ~~**Derender-then-join**~~ Done (sg016): `chord/selection/derender_join.py`; runs `eval_djoin_*`,
   `evalsets_djoin_*`.
2. ~~**LLM listwise reranker over OCR text**~~ Done (sg016): `llm-select`; runs `llm7b_*`, `llm7b_v2_*`,
   `llm32b_v2_*`.
   - `llm32b_v2_pubbridge_k40` finished (0.649 / 3-chart 0.160). `llm32b_v2_bridge2_k80` finished on sg033
     (0.680 / 3-chart 0.106).
   - Replies are cached per question, so re-running the same command resumes. On sg016 the 7B prompts ran at
     about 2.5 s/question and 32B at about 10 s/question (k = 20); longer at k = 40/80.
   - Long lists also exhaust the 1024-token budget (28–29% fallbacks for 7B at k ≥ 40). A two-stage reranker
     (shortlist, then choose) is the obvious fix if this baseline matters for the paper.
3. **ColQwen2 / ColPali late interaction** (GPU) as the independent visual retriever.
4. **Real-chart pilot.** Scoped above as T4a (OWID grapher) and T4b (in the wild). This is the next GPU work.
5. **Benchmark diversity.** A second rendering library and LLM-paraphrased questions; the current questions come
   from templates and the rule parser reads them.

## Gotchas found so far

- **Login node.** If `$SLURM_JOB_ID` is empty (e.g. `sol-login01`), there is no GPU and no allocation: CPU edits and
  analysis only, and no tmux queues that need a node.
- **System `python3` is 3.6.** Queue scripts use it only for tiny `json` one-liners. Anything else (e.g.
  `datetime.fromisoformat`) needs the account's env Python.
- **`postprocess.sh` / `preprocess.sh`** (team scripts in the repo root) are the user's end- and start-of-cycle
  steps. `postprocess.sh` runs `git add .`, commits and pushes, so keep stray files out of the repo root. Don't run
  either yourself.

- **End guards must test `report.json` as well as `report.md`.** `table-qa` and `reader-qa` write only `report.json`, so
  sg040's guard (`q_ENDG_guard.sh`) renamed 32 *finished* answer runs to `*_INVALID_cutoff`, including the dense
  reference-chart baseline `tableqaap_*`. sg002 restored them: each had `status: completed`, a `report.json`, and an end
  time before the guard fired. The list is in `runs/logs/restore_mislabelled_cutoff_mdalwai.done.log`. A guard should
  rename only directories whose `run.json` status is not `completed`.
- **LoRA adapter weights are owner-only.** `safetensors` wrote every sg020 `adapter_model.safetensors` with mode 0600, so
  other accounts cannot load the adapters (sislam76 on sg010: "No such file"). Fix from the owning account:
  `chmod g+rw /scratch/wjalal/chord/runs/lora_*/adapter_model.safetensors`. `schema_lora.py` / `table_lora.py` now
  chmod 0660 after saving (sg010).
- **`peft`** was missing from sislam76's `envs/wasif`; installed on sg010 (0.21.2, with the user's approval). Check each
  account's env for it before the LoRA scripts run.

- **Lint baseline.** ruff 0.17.2 (`envs/wasif` on sislam76) reports about 113 findings over `chord/ tests/ scripts/`.
  They are mostly import order, unused `noqa` and regex aliases; wjalal's env has no ruff, so sg031 code was never
  linted. The two B023 sites in `run_evaluate_sets` (first commit) are benign: each lambda is called in the same
  loop iteration.
- **Stale untracked files block `git pull`.** sislam76's clone had an untracked sg030 `NEXT_NODE_PLAN.md`. Move such
  a file aside (don't delete it) and fast-forward.
- **OWID grapher CSVs carry region aggregates under non-ISO codes** (WB_LAC, UN_AFR, UNSDG_SSA, OWID_*). The
  first T4a build let 11 of 48 lineages include regions as "countries". It was renamed
  `chartlake_lite_owidgrapher_INVALID_regions` and rebuilt; `owid_grapher.py` now accepts ISO-3 codes only. The
  earlier OWID / WDI datasets contain only ISO-3 entities (checked on sg031).
- **Paraphrase setup is I/O-bound.** `paraphrase` reads every gold chart's private table on scratch, to know which
  country names a paraphrase must keep: about 10 min for 4 datasets before the GPU starts. One normalized parquet
  per lineage would be faster.
- **Join `requirements()` caches by question id.** Never score the clean and paraphrased versions of a question with
  the same `DerenderJoinScorer` instance. The evaluation runs never do; an analysis script did once.
- **GPU lane collisions.** 32B (about 68 GB) cannot run beside a 7B VLM step (about 17 GB) or `evaluate-sets` with
  set models (about 14.5 GB). Queue the 32B runs behind those lanes (wait on their `done` lines).
- **New account, existing env.** wjalal's env is `envs/wasif`; `q_common_clean.sh` now falls back to it when
  `envs/chord` is absent.
- **Fresh account, fresh clone.** Uncommitted work in another member's home directory is unreadable (homes are
  `drwx------`). sg016 started from a clean clone without Round 5 until the user pushed it (`fc2f677`). Commit or
  copy the working tree to shared scratch before a node ends.
- **New env needs torchvision.** The Qwen2.5-VL processor imports it; install it from the cu130 index with torch
  pinned (`runs/logs/q_E1_torchvision.sh`).
- **LLM reranker budget.** With the v2 prompt, models enumerate every candidate before answering. 384 new tokens cut
  off a quarter of 7B replies, so v2 uses 1024. Larger models ignore "numbers only" (v1) and reason anyway.
- **Shared HF cache warnings.** "Ignoring corrupted tree cache file … Permission denied" means a metadata file
  belongs to another account. It's harmless with `--offline`.
- **Job memory limit.** The Slurm job had `--mem=80G`. `evaluate-sets` at k = 100 needs up to 40 GB of host RAM
  per process, because the set scorer's memo grows with k. Two of four parallel k = 100 lanes were OOM-killed.
  Run at most two k ≥ 100 lanes at once, or request more memory. `echo 1000 > /proc/<pid>/oom_score_adj` picks
  which lane dies first.
- **GPU sharing.** The 32B reader needs about 68 GB (bf16, batch 8), and each `evaluate-sets` process takes about
  14.5 GB of GPU memory in its scoring phase. They can't share the GPU.
- **Slow imports under load.** With all 32 cores busy, Python imports from the NFS `/home` take 10+ minutes
  (transformers enumerates about 480 model packages), and a 32B model load took 13.6 min.
- **Buffered logs.** `ev` pipes through `grep`, so log lines appear only when the process ends. Track progress via
  `runs/<eval>/test/eval/*_rows.jsonl` and `nvidia-smi --query-compute-apps`.
- **Retrieval depth.** `evaluate-sets` retrieves `max(max(KS), k)`. Before that fix, k > 50 silently used 50
  candidates; those runs are kept as `*_capped50_INVALID`.
- **Training pools.** Pools are restricted to the question's split (`*_insplit.jsonl` label caches). Runs from
  before the fix are `*_xsplitneg`; don't cite them.
- **OWID role lexicon.** women/woman/men were added after seeing the test result. The report says so.
- **HF cache.** `cli` sets `HF_HOME=/scratch/wjalal/chord/cache/huggingface`. Blobs live in a shared
  content-addressed store (`hub/blobs/xx/…`), so `du` on a model dir shows only symlinks; use `du -shL`.
  Cached models: Qwen2.5-VL 3B / 7B / 32B, DePlot, SigLIP2 variants.

# Plan for the next node (written 2026-10-25 at the end of sg016, job 66590354, account mdalwai)

The state, results and evidence are in `reports/preliminary.md` and in `IMPLEMENTATION_STATUS.md`, sections "Round 5"
and "Round 6". This file covers only what to do next, in order. The status of every item is in the tables below.

## 0. Node startup (≈10 min, before any GPU work)

1. **Identity and paths.**
   - Pass `--owner <account>` for whichever account holds the allocation.
   - Data root stays at `/scratch/wjalal/chord` (shared scratch). Check that it is writable:
     `touch /scratch/wjalal/chord/runs/.w && rm $_`.
   - Python: each account needs its own 3.10 env (torch 2.12.1+cu130, transformers 5.12.1).
     - sislam76: `/home/sislam76/.conda/envs/wasif`.
     - sachinde: `/home/sachinde/.conda/envs/chord`.
     - mdalwai: `/home/mdalwai/.conda/envs/chord` (also needs torchvision; see Gotchas).
2. **tmux.** Every background job runs in tmux session `claude`, one window per queue. Queue scripts and logs go in
   `/scratch/wjalal/chord/runs/logs/q_<X>_<name>.{sh,log}`; source `q_common_clean.sh` for `cli`, `step`, `tr`, `ev`,
   `tq`, `seeds`. Create windows with `tmux new-window -d -t claude: -n <name> …` (a bare `-t claude` targets the
   active window's index and fails). Run `squeue -j $SLURM_JOB_ID -o %L` first, and don't start a job that can't
   finish before the allocation ends.
3. **Sanity checks.**
   - `CUDA_VISIBLE_DEVICES= python -m pytest -q` should give 154 passed, 2 skipped (sg016, 2026-10-25).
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
| New §2.2 LLM listwise reranker | Done (sg016): 7B v1 0.23–0.40; 7B v2 0.66–0.73; **32B v2 0.89–0.93 on Stage A (beats the learned pair)** but 3-chart 0.21 on the v1 bridge | Report "Strong baselines" |

## Where things stand (test split, 3 seeds)

| | v1 bridge | v2 bridge |
|---|---|---|
| Best set selection (strict / 3-chart) | **0.828 / 0.711** at k = 50 (pool-trained, top-40 pools); flat to k = 100 (oracle 0.951 / 0.887) | **0.841 ± 0.016 / 0.714** at k = 100 (top-50 pools); k = 80 0.835 / 0.722 (oracle 0.964 / 0.906) |
| Answer accuracy, Qwen-7B table reader | learned 0.550 (k = 50), 0.549–0.553 (k = 80); oracle 0.607; gold 0.718 | learned 0.599 ± 0.011 (k = 80); oracle 0.623; gold 0.728 |
| Answer accuracy, Qwen-32B table reader | learned 0.539 / 0.555, oracle 0.607, gold 0.665: no better than 7B (negative result) | learned 0.56, oracle 0.599, gold 0.689: about 0.04 *worse* than 7B (negative result) |
| OWID bridge, k = 40 (World Bank-only training) | 0.857 ± 0.013 / 0.715 (oracle 0.931 / 0.856); answers 0.584 vs oracle 0.603 vs gold 0.667 | |
| Derender-then-join (7B tables), same pools | 0.922 / 0.811 at k = 50; Stage A WDI v1 1.000, OWID 0.999 | 0.946 / 0.859 at k = 80 |
| LLM listwise, Qwen2.5-VL-32B with reasoning | 0.709 / 2-chart 0.882 / 3-chart 0.208 at k = 50; Stage A 0.927 / 0.914 / 0.886 | not run (time) |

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

1. ~~**Derender-then-join**~~ Done (sg016): `chord/selection/derender_join.py`; runs `eval_djoin_*`,
   `evalsets_djoin_*`.
2. ~~**LLM listwise reranker over OCR text**~~ Done (sg016): `llm-select`; runs `llm7b_*`, `llm7b_v2_*`,
   `llm32b_v2_*`.
   - Unfinished: `llm32b_v2_pubbridge_k40` was running when the allocation ended, and `llm32b_v2_bridge2_k80` was
     never started.
   - Replies are cached per question, so re-running the same command resumes. On sg016 the 7B prompts ran at
     about 2.5 s/question and 32B at about 10 s/question (k = 20); longer at k = 40/80.
   - Long lists also exhaust the 1024-token budget (28–29% fallbacks for 7B at k ≥ 40). A two-stage reranker
     (shortlist, then choose) is the obvious fix if this baseline matters for the paper.
3. **ColQwen2 / ColPali late interaction** (GPU) as the independent visual retriever.
4. **Real-chart pilot.** A few hundred human-verified questions over real OWID / Pew / agency figures (RQ2).
5. **Benchmark diversity.** A second rendering library and LLM-paraphrased questions; the current questions come
   from templates and the rule parser reads them.

## Gotchas found so far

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

# Plan for the next node (written 2026-10-25, end of sg008 job 66512059, account sachinde)

The state, results and evidence are in `reports/preliminary.md` and in `IMPLEMENTATION_STATUS.md`, section "Round 5".
This file covers only what to do next, in order. The previous plan's §1–§5 are done or closed (status table below).

## 0. Node startup (≈10 min, before any GPU work)

1. **Identity and paths.**
   - Pass `--owner <account>` for whichever account holds the allocation.
   - Data root stays at `/scratch/wjalal/chord` (shared scratch). Check that it is writable:
     `touch /scratch/wjalal/chord/runs/.w && rm $_`.
   - Python: each account needs its own 3.10 env (torch 2.12.1+cu130, transformers 5.12.1).
     - sislam76: `/home/sislam76/.conda/envs/wasif`.
     - sachinde: `/home/sachinde/.conda/envs/chord`.
2. **tmux.** Every background job runs in tmux session `claude`, one window per queue. Queue scripts and logs go in
   `/scratch/wjalal/chord/runs/logs/q_<X>_<name>.{sh,log}`; source `q_common_clean.sh` for `cli`, `step`, `tr`, `ev`,
   `tq`, `seeds`. Create windows with `tmux new-window -d -t claude: -n <name> …` (a bare `-t claude` targets the
   active window's index and fails). Run `squeue -j $SLURM_JOB_ID -o %L` first, and don't start a job that can't
   finish before the allocation ends.
3. **Sanity checks.**
   - `CUDA_VISIBLE_DEVICES= python -m pytest -q` should give 143 passed, 2 skipped (sg008, 2026-10-25).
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

## Where things stand (test split, 3 seeds)

| | v1 bridge | v2 bridge |
|---|---|---|
| Best set selection (strict / 3-chart) | **0.828 / 0.711** at k = 50 (pool-trained, top-40 pools); flat to k = 100 (oracle 0.951 / 0.887) | **0.841 ± 0.016 / 0.714** at k = 100 (top-50 pools); k = 80 0.835 / 0.722 (oracle 0.964 / 0.906) |
| Answer accuracy, Qwen-7B table reader | learned 0.550 (k = 50), 0.549–0.553 (k = 80); oracle 0.607; gold 0.718 | learned 0.599 ± 0.011 (k = 80); oracle 0.623; gold 0.728 |
| Answer accuracy, Qwen-32B table reader | learned 0.539 / 0.555, oracle 0.607, gold 0.665: no better than 7B (negative result) | learned 0.56, oracle 0.599, gold 0.689: about 0.04 *worse* than 7B (negative result) |
| OWID bridge, k = 40 (World Bank-only training) | 0.857 ± 0.013 / 0.715 (oracle 0.931 / 0.856); answers 0.584 vs oracle 0.603 vs gold 0.667 | |

What limits the system now:

- **Set selection has plateaued.** Beyond k = 80 the oracle stops rising, and the learned-to-oracle gap on 3-chart
  questions (0.15–0.19) is the set model's discrimination, not retrieval. Seed spread (3-chart std up to 0.065 on
  v1, n = 53) is as large as most depth effects.
- **Answers are reader-bound.** Learned ≈ oracle; both trail gold by about 0.10–0.13. Selection can't fix this.

## 1. Course deliverable (due late November): packaging, not new experiments

The preliminary deliverable in `PROMPT.md` §1 is met scientifically. What is missing is the Phase 4 packaging and
the presentation outputs in `CHORD_implementation_plan.md` §11. This is CPU work and needs no GPU node.

1. **`scripts/reproduce_preliminary.sh`** (Phase 4 gate). Rebuild every report table and figure from pinned run
   dirs, with no retraining and no network: call `make_figures.py` and print each table from `report.json`.
2. **20–50 hand-reviewed edge cases.** Sample valid and invalid sets across operations (log axes, convertible
   units, partial-year overlap, bridge parts) and record a human verdict next to the oracle's.
3. **Failure gallery.** 6–10 cases with images: retrieval miss, wrong twin, same-measure duplicate, reader misread.
4. **Demo.** One question with its top-2 set, the CHORD set, the compatibility scores and the executed answer.
5. **Report clean-up** (`reports/preliminary.md`).
   - The title still says "WDI v0".
   - "Limitations" still says no style holdout or reader QA was run; both have been run.
   - "Compute accounting" covers only the first job.
6. **Slides**, per `CHORD_implementation_plan.md` §11, including per-member work and GPU hours (needs the ledger).

## 2. Publication: baselines reviewers will ask for (after the course deliverable)

The current comparisons are BM25/OCR, frozen SigLIP2, top-2/3, MMR and the oracle. Independent top-2 is weak partly
because frozen SigLIP2 text→image retrieval is at chance on these charts. `main.tex` §Baselines promises stronger
ones; measure them before claiming learned compatibility is necessary.

1. **Derender-then-join** (CPU, cheapest). Use the cached DePlot / VLM tables
   (`runs/{deplot,vlmtable7b}_bridge{,2}`, `runs/vlmtable32b_bridge{,2}` where complete) as the only chart
   representation. Select sets by schema matching (entity, year, unit and role overlap with the parsed question),
   on the same pools and budgets. This tests the "extraction is enough" hypothesis directly.
2. **LLM listwise reranker over OCR text** (GPU). Give a cached Qwen2.5-VL-7B/32B (text-only prompt) the question plus the OCR text of
   the top-k candidates and ask for the evidence set. Same pools, same budget.
3. **ColQwen2 / ColPali late interaction** (GPU) as the independent visual retriever.
4. **Real-chart pilot.** A few hundred human-verified questions over real OWID / Pew / agency figures (RQ2).
5. **Benchmark diversity.** A second rendering library and LLM-paraphrased questions; the current questions come
   from templates and the rule parser reads them.

## Gotchas found so far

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

# CHORD / ChartLake-Lite — working rules for Claude

The spec is `PROMPT.md`, with `main.tex` and `CHORD_implementation_plan.md` as context.
- Results and evidence: `reports/preliminary.md` and `IMPLEMENTATION_STATUS.md` (rounds 1–5).
- What to do next, in order: `NEXT_NODE_PLAN.md`. Read it first on a new node.
- Live handoff state, when it exists: `HANDOFF.md`.

## Execution policy

- **Default: don't run anything.** That covers pytest, pipelines, installs and downloads. Write the code, then give the
  user exact copy-pasteable commands. Read-only inspection is fine (ls, cat, logs, `tmux capture-pane`).
- **Autonomy is granted per session.** The user may say something like "keep running … until I take back manual
  control". While that grant is active, run jobs and tests yourself. Revert immediately when the user takes control
  back.
- **Background work runs in tmux session `claude`.**
  - Each queue gets its own window: `tmux new-window -t claude -n <name> 'bash <script> 2>&1 | tee <log>'`.
  - Never use `run_in_background`, `setsid` or `nohup` for pipeline work.
  - Use Monitor or a short `until grep …` loop only to *wait* on logs.
- **Queue scripts and logs** live in `/scratch/wjalal/chord/runs/logs/q_<X>_<name>.{sh,log}`.
  - Source the helpers in `q_common_clean.sh`: `cli`, `step`, `tr` (train three seeds), `ev` (evaluate-sets),
    `tq` (table-qa), `seeds`.
  - Each queue ends with `step "<X> done"`.
- **Check the allocation first.** Run `squeue -j $SLURM_JOB_ID -o %L` and don't start a job that can't finish.
  The tmux session dies with the allocation.
- **Leave `load.py` and `load2.py` alone.** They are the user's GPU-memory scripts.
- **Git.** Commit only when asked. The user's `postprocess.sh` commits with `git add .`: keep stray or private files
  out of the repo root.

## Environment

- **Data root.** Every command takes `--data-root /scratch/wjalal/chord`; there is no default. Bulk data never goes
  in the repo. The `data`, `runs` and `cache` symlinks are cosmetic, and code must not resolve through them.
- **Accounts.**
  - Accounts rotate between team members. Pass `--owner <account holding the allocation>` (`$USER`).
  - Python is that account's own 3.10 env, e.g. `/home/$USER/.conda/envs/chord/bin/python`. Call it directly,
    because `conda activate` doesn't work in Claude's shell.
- **Python 3.10 only.** Avoid `tomllib`, `typing.Self`, `datetime.UTC`, `except*`, `StrEnum`, and 3.12 f-string
  quirks. Keep `from __future__ import annotations` in modules that use `X | Y`.
- **Tests.** Run `CUDA_VISIBLE_DEVICES= <python> -m pytest -q`; the last full run (sg001, 2026-11-30) gave 216 passed, 2 skipped.
- **Figures.** Run `<python> scripts/make_figures.py --data-root /scratch/wjalal/chord`, which writes to
  `reports/figures/`. Look at the PNGs after regenerating.

## Code conventions

- **Entry point.** Everything goes through `python -m chord.cli <subcommand>`; the job logic is in `chord/jobs.py`.
- **Provenance is private.** Oracle and upper-bound scorers need `i_understand_this_is_an_upper_bound=True`.
  Selectors may only see `PublicQuestion`, OCR text and embeddings. Never feed tables, render specs or provenance to
  a model.
- **Split hygiene.** Training labels and pool negatives use charts from the question's own split only. Runs
  contaminated by the earlier bug are kept as `runs/*_xsplitneg`; don't cite them.
- **Never overwrite a finished run dir.** Write new results to a new `runs/<name>`, and rename invalid runs with a
  suffix such as `_INVALID`.
- **Keep the reports in sync.** When a result changes, update the report table, IMPLEMENTATION_STATUS and the
  NEXT_NODE_PLAN status table together.
- **Report faithfully.** Give means over seeds 42/43/44, with the oracle and top-2 alongside, and include negative
  results.
- **Fix comparisons before results.** Write the bar or the prediction into the queue script header before a run,
  and judge by it. Once a bar is decided on a test split, don't keep trying variants on that split. Label anything
  chosen after seeing results as post hoc.
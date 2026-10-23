# CHORD-Lite / ChartLake-Lite

A preliminary implementation of **CHORD: Composable Multi-Chart Retrieval**. Its research question: given
identical candidate pools and an identical final budget, does operation-conditioned pair compatibility select
*valid* two-chart evidence more often than independent top-2 retrieval, when the corpus holds topical twins
that are incompatibly aligned?

- Research proposal: `main.tex`
- Staged plan and compute constraint: `CHORD_implementation_plan.md`
- Implementation spec: `PROMPT.md`
- Current progress: `IMPLEMENTATION_STATUS.md`

## Bulk storage: the per-node data root

Bulk files are never stored in the repository. This covers datasets, rendered charts, embeddings, run outputs and
model caches. Every command that touches them needs an **absolute data root on the current node**:

```bash
python -m chord.cli <command> --data-root /scratch/<user>/chord ...
# or: export CHORD_DATA_ROOT=/scratch/<user>/chord
```

There is no default, because each member's node has its own scratch path. On first use the data root gets this
layout:

```text
<data_root>/
  .chord_storage.json        layout marker
  data/raw/                  pinned source downloads (read-only after download)
  data/normalized/
  data/datasets/<name>/      immutable dataset versions (see chord/data/build.py)
  data/embeddings/
  runs/<run_id>/             run.json, resources.jsonl, metrics.json, handoff.md, logs/
  cache/huggingface/         HF_HOME (if not already set)
  cache/matplotlib/
  envs/chord/                venv created by scripts/prepare_environment.sh
```

The repository also gets convenience symlinks `data -> <data_root>/data`, `runs -> <data_root>/runs` and
`cache -> <data_root>/cache`. These are git-ignored.

- **Portable paths:** manifests store paths relative to the data root, such as
  `data/datasets/x/charts/c_ab12.png`. A dataset copied to another node's data root keeps working.
- **Symlinks are cosmetic:** code always joins paths onto the explicit `--data-root`, never onto the symlinks. Running
  on a different node re-points the symlinks with a warning, and this cannot disturb a running job.
- **Real directories are protected:** if a real `data/` directory already exists in the repo, the tool refuses to
  replace it. Move its contents yourself.

## Setup (CPU, no GPU or network needed)

Python 3.10 or newer is required. `PROMPT.md` suggests 3.11, but the code stays 3.10-compatible, which is what the
team's nodes have.

```bash
bash scripts/prepare_environment.sh /scratch/<user>/chord python3   # venv under the data root
source /scratch/<user>/chord/envs/chord/bin/activate
python -m pytest -q
python -m chord.cli smoke --offline --seed 42 --output-dir runs/fixture --data-root /scratch/<user>/chord
```

The smoke run builds a synthetic fixture: fictional entities with ISO user-assigned `X..` codes and *generated*
values, never real statistics. It then runs the whole pipeline:

1. Render about 25 charts with twins.
2. Generate verified questions.
3. Retrieve with BM25 and random baselines.
4. Select pairs (independent top-2, random edges, oracle compatibility).
5. Judge every selection with the oracle and write `runs/fixture/report.{json,md}`.

The command exits non-zero if any validation check fails.

To build a dataset of about 100 charts (Phase 1 fixture gate):

```bash
python -m chord.cli render --config configs/data/chartlake_lite_fixture.yaml --limit 100 --data-root /scratch/<user>/chord
python -m chord.cli verify-dataset --dataset data/datasets/chartlake_lite_fixture_v0 --data-root /scratch/<user>/chord
```

## GPU pipeline (real data)

`scripts/pipeline_wdi_v1.sh` runs every step below end to end. Results are in `reports/preliminary.md`; figures are
rebuilt by `python scripts/make_figures.py --data-root <root>`.

| Step | Command | Notes |
|---|---|---|
| Fetch World Bank snapshot | `fetch-wdi --snapshot wdi_2026-10-23` | Pinned; never re-downloaded |
| Build datasets | `render --config configs/data/chartlake_lite_wdi_v1*.yaml` | Mixed, family-holdout and style-holdout variants |
| Frozen SigLIP2 embeddings | `encode --model-id google/siglip2-so400m-patch16-512` | Resumable shards, dry-run plan, handoff |
| Probe the encoder | `diagnose-encoder` | What the encoder can and cannot see |
| Transcribe visible text | `ocr` | Qwen2.5-VL-3B reads text from pixels; its own input modality |
| Embed transcripts | `encode-ocr-text` | Uses the encoder's text tower |
| Pair-compatibility model | `train-pair [--use-ocr-text] [--exclude-twin-negatives]` | Checkpointed and resumable |
| Selection evaluation | `evaluate --retriever bm25\|bm25_ocr\|siglip2 --pair-model … [--twin-density]` | β is tuned on dev only |
| Frozen reader QA | `reader-qa --model-id Qwen/Qwen2.5-VL-7B-Instruct` | |
| Fetch OWID snapshot | `fetch-owid --snapshot owid_2026-10-23` | Publisher holdout; `source: multi` configs |
| Chart-to-table (DePlot) | `derender` | |
| Derender-then-execute reader | `table-qa` | Answer-level evaluation |
| Stage A fine-tuning | `finetune-pair` | Last-N SigLIP2 layers + pair head; writes a normal encode run |
| Stage B set model | `train-set` | 3-chart bridge questions (`chartlake_lite_wdi_v1_bridge`) |
| Stage B evaluation | `evaluate-sets [--expand 5x2 --expand-index …]` | Adaptive-size selection; hybrid pair/set scorer |

Generic pipelines: `scripts/pipeline_dataset.sh CONFIG TAG` and `scripts/pipeline_bridge.sh`.

## How leakage is prevented by structure

- **Private vs public records.** `ChartProvenance` and `QuestionRecord` are private ground truth.
  `RetrievalChart` (chart ID, image path, image hash, *rendered* title, accompanying caption) and `PublicQuestion`
  (ID and text) are the only inputs to retrievers and selectors. Touching a private field on a public record raises
  `HiddenProvenanceError`. `PublicCorpus`, the retrievers and `select_evidence` all reject private record types.
- **Labels come from rows.** The oracle (`chord/programs/oracle.py`) decides validity from the rows each chart
  actually displays, conditioned on the question's program. Provenance strings are not used.
- **Validity depends on the question.** An index-normalized twin is *invalid* for a level difference and *valid* for
  a relative-change trend. A log-axis twin or a percent↔fraction conversion stays valid.
- **Splits.** Splits are assigned per lineage group *before* twins are generated. The checker fails on any
  cross-split lineage, image hash, or `(concept, entity)` source series.
- **Oracle selector.** `OracleCompatibilityScorer` is labelled as an upper bound. It can only be built with an
  explicit flag, and it still only sees the top-K pool.

## Compute constraint

Each of the four members has one A100 node with 32 cores for a **16-hour window**. Until an administrator confirms
otherwise, that window is treated as the account's entire quota. The ledger enforces this:

```bash
python -m chord.cli budget check  --owner member_a --hours 4
python -m chord.cli budget record --owner member_a --hours 4 --job-id slot1_encode --status planned
python -m chord.cli budget report
```

- **Totals:** jobs are summed per owner. The tool warns at 14 h and refuses anything beyond 16 h.
- **No automatic reset:** the limit changes only through `budget renew --verified-by <name> --evidence <ticket>`.
- **Planning only:** the ledger is not a billing record. Reconcile it with scheduler accounting.
- **Ownership:** only the account owner submits their own jobs.

## Repository map vs `PROMPT.md` §3

The proposed layout is followed, with three differences:

- Dataset versions live under `data/datasets/<name>/` rather than flat `data/{charts,provenance,...}`, so that
  versions are immutable.
- Units and measures live in `chord/data/units.py`.
- The offline fixture lives in `chord/data/fixture.py`.

Phase 2–4 modules now exist:

- `retrieval/{siglip2,embed,ocr_optional,diagnostics}.py`
- `compatibility/*`
- `evaluation/{run,reader}.py`
- `jobs.py`
- `scripts/slurm_encode.sh`

A Slurm training script (`slurm_train_pair.sh`) is not needed yet, because training takes under a minute per run.

## Licenses

Fixture data is synthetic. Real sources will be added in Phase 1b, starting with World Bank WDI and then OWID. Each
source records its URL, access date, license and attribution. Redistribution rights for derived charts are checked
per indicator before any release.

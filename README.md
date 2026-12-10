# CHORD: Composable Multi-Chart Retrieval

Many questions over statistical reports need two or three charts, yet chart retrieval scores each chart on its own.
CHORD studies **composable** multi-chart retrieval: returning a small set of charts whose entities, years and units
actually line up for the question.

This repository contains:

- **ChartLake-Lite**, a benchmark of chart collections rendered from real World Bank WDI and Our World in Data (OWID)
  tables. It plants lookalike "twin" charts and labels every candidate set by executing the question's program.
- **The CHORD system**, which has these stages:
  1. OCR and image features for each chart.
  2. A BM25 + ColQwen2 candidate pool for each question.
  3. Learned pair and set compatibility models.
  4. An abstention-gated cascade: rule join → VLM-schema join → learned model.
  5. A derender-then-execute answer reader.
- **Every baseline and stress track** from the paper: top-k relevance, a 32B LLM reranker, reworded questions (T1),
  OWID's own published images (T4a), an unseen "house" renderer, and dense charts.

With twins present, relevance-only selection falls from 0.80 to 0.29. On fused pools the cascade reaches the
retrieval ceiling on 10 of the 12 clean, T1 and T4a test sets. Answer accuracy is then limited by chart reading.

## Contents

- [Repository layout](#repository-layout)
- [Dependencies](#dependencies)
- [Data access](#data-access)
- [Quick start (CPU, offline)](#quick-start-cpu-offline)
- [Reproducing the main results](#reproducing-the-main-results)
- [Leakage safeguards](#leakage-safeguards)
- [Copyright and license](#copyright-and-license)

## Repository layout

```text
chord/                 Python package; every command is `python -m chord.cli <subcommand>`
  cli.py, jobs.py      CLI entry point and job logic
  data/                source fetchers (WDI, OWID, OWID grapher, FRED), renderer, twins, question generation
  programs/            question programs and the oracle that labels candidate sets from displayed rows
  retrieval/           BM25, SigLIP2 embeddings, OCR, ColQwen2, diagnostics
  compatibility/       pair and set compatibility models
  selection/           evidence-set selection, joins and the cascade
  evaluation/          selection metrics, reader QA, table QA
configs/               default config and one YAML per dataset version (configs/data/)
scripts/               end-to-end pipelines, figure/table builders, LoRA reader training
tests/                 pytest suite (CPU, offline)
reports/               generated figures (reports/figures/), metric tables, review sheets, slides
env/                   pinned CPU dependency lock file
```

## Dependencies

- **Python 3.10 or newer.** The code is kept 3.10-compatible.
- **CPU path.** This covers rendering, the offline fixture, the oracle, BM25 and the test suite. It needs `numpy`,
  `pandas`, `pyarrow`, `matplotlib`, `Pillow` and `PyYAML`, as declared in `pyproject.toml`. Exact versions are
  pinned in `env/requirements-cpu.lock.txt`.
- **GPU path.** This covers encoding, OCR, training and VLM readers. It needs one NVIDIA A100 (40–80 GB) and the
  `gpu` extra: `torch`, `transformers`, `accelerate`, `huggingface_hub`, `safetensors`, `scikit-learn`, `scipy`
  and `peft`.
- **Downloads.** Fetching data needs the `download` extra (`requests`).

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"                 # CPU path + tests
pip install -e ".[dev,gpu,download]"    # full pipeline
```

`scripts/prepare_environment.sh <data_root> python3` creates the same CPU environment under the data root.

### Pretrained models

The following models are downloaded from the Hugging Face Hub on first use. None of them are redistributed here.

| Role | Model |
|---|---|
| Image / text embeddings | `google/siglip2-so400m-patch16-512` (ablation: `google/siglip2-base-patch16-256`) |
| OCR of visible chart text | `Qwen/Qwen2.5-VL-3B-Instruct` |
| Table and schema reader (+ our LoRA) | `Qwen/Qwen2.5-VL-7B-Instruct` |
| LLM reranker baseline, parsers | `Qwen/Qwen2.5-VL-32B-Instruct` |
| Visual late-interaction retrieval | `vidore/colqwen2-v1.0-hf` |
| Chart-to-table baseline | `google/deplot` |
| Question rewording (track T1) | `microsoft/phi-4` |

## Data access

**No bulk data is stored in this repository.** That covers datasets, rendered charts, embeddings, runs and model
caches. Every command takes an absolute **data root** on local or scratch storage:

```bash
python -m chord.cli <command> --data-root /path/to/chord_data ...
```

On first use the data root gets this layout:

```text
<data_root>/
  data/raw/                  pinned source snapshots (read-only after download)
  data/datasets/<name>/      immutable dataset versions (charts, public/private records, splits)
  runs/<run_id>/             run.json, metrics.json, report.json, logs/
  cache/huggingface/         HF_HOME (if not already set)
```

The repo also gets git-ignored convenience symlinks `data`, `runs` and `cache`. Manifests store paths relative to
the data root, so a data root can be copied between machines.

The real chart collections are built from public statistical tables. Each fetcher downloads its snapshot once,
records its URL, access date, license and file hashes, and never re-downloads it:

| Source | Command | Used by |
|---|---|---|
| World Bank WDI | `fetch-wdi --snapshot wdi_2026-10-23` | WDI v0/v1/v2, bridge, holdout, house, dense |
| Our World in Data | `fetch-owid --snapshot owid_2026-10-23` | OWID publisher-holdout sets |
| OWID grapher (published images) | `fetch-owid-grapher --snapshot owidg_2026-10-26` | Track T4a |
| FRED (OECD series) | `fetch-fred-graph --snapshot fredg_2026-10-28` | Track T4c (exploratory) |

Datasets are then rendered deterministically from a config:

```bash
python -m chord.cli render --config configs/data/chartlake_lite_wdi_v1.yaml --data-root $ROOT
python -m chord.cli verify-dataset --dataset data/datasets/chartlake_lite_wdi_v1 --data-root $ROOT
```

The snapshot name is only a label. Fetching it again today downloads the *current* upstream data, so the countries,
years and numbers can differ slightly from the paper. The rendering, question generation and splits are seeded and
deterministic given a snapshot.

## Quick start (CPU, offline)

No GPU, network or downloaded data is needed. The smoke test builds a synthetic fixture with fictional entities and
generated values, then runs the whole pipeline end to end.

```bash
export ROOT=/path/to/chord_data
python -m pytest -q
python -m chord.cli smoke --offline --seed 42 --output-dir runs/fixture --data-root $ROOT
```

The smoke run does five things:

1. Renders about 25 charts with twins.
2. Generates verified questions.
3. Retrieves with BM25 and random baselines.
4. Selects pairs (top-2, random, oracle upper bound).
5. Judges every selection and writes `runs/fixture/report.{json,md}`.

It exits non-zero if any validation check fails. `bash scripts/reproduce_fixture.sh` runs the same steps, using
`CHORD_DATA_ROOT` for the data root.

## Reproducing the main results

All GPU experiments ran on a single A100 per job. Every step is resumable and writes to a new `runs/<name>`
directory. The pipelines below are the main entry points; each takes `CHORD_DATA_ROOT`, `CHORD_OWNER` (an account
label for the compute-budget ledger) and optionally `PYTHON`.

```bash
export CHORD_DATA_ROOT=/path/to/chord_data CHORD_OWNER=$USER PYTHON=$(which python)

# 1. Fetch pinned sources (once)
python -m chord.cli fetch-wdi          --snapshot wdi_2026-10-23   --data-root $CHORD_DATA_ROOT
python -m chord.cli fetch-owid         --snapshot owid_2026-10-23  --data-root $CHORD_DATA_ROOT
python -m chord.cli fetch-owid-grapher --snapshot owidg_2026-10-26 --data-root $CHORD_DATA_ROOT

# 2. Clean WDI v1 pairs: render -> SigLIP2 encode -> OCR -> pair models (3 seeds) -> evaluation
bash scripts/pipeline_wdi_v1.sh

# 3. 3-chart bridge questions: set models (3 seeds) and adaptive-size set selection
bash scripts/pipeline_bridge.sh

# 4. Any other test set from the paper (OWID, T4a, house, dense, ...): one config + tag
bash scripts/pipeline_dataset.sh configs/data/chartlake_lite_owidgrapher.yaml owidg
bash scripts/pipeline_dataset.sh configs/data/chartlake_lite_house.yaml house
```

The pipelines call the individual subcommands listed below. Run `python -m chord.cli <subcommand> --help` for the
options of each.

| Stage | Subcommand(s) |
|---|---|
| Per-chart features | `encode`, `ocr`, `encode-ocr-text` |
| Candidate pools | `evaluate --retriever bm25_ocr`, `colqwen-rank` (fused pools) |
| Learned pair / set models | `train-pair`, `train-set`, `finetune-pair` (Stage A ablation) |
| Selection evaluation | `evaluate`, `evaluate-sets`, `composable-metrics` |
| Extraction and joins | `derender`, `join-parse`, `answer-parse` |
| Baselines | `llm-select` (32B reranker), `reader-qa` |
| Answer reader | `table-qa`, `targeted-read`; LoRA training in `scripts/table_lora.py` and `scripts/schema_lora.py` |
| Reworded questions (T1) | `paraphrase` |

### Tables and figures

Once the runs exist under the data root, one command rebuilds every reported figure and metric table. It needs no
GPU or model inference.

```bash
bash scripts/reproduce_preliminary.sh $CHORD_DATA_ROOT $PYTHON
```

This writes `reports/figures/*.png|json` and `reports/tables_{generated,hybrid_generated,composable_generated}.md`.
Learned-model numbers are means over seeds 42, 43 and 44. Oracle scorers are upper bounds and are labelled as such.

### Compute

Our runs fit in a 16-hour, one-A100 allocation per team member. `python -m chord.cli budget {check,record,report}`
keeps a planning ledger per account.

## Leakage safeguards

- **Private and public records are separate.** Each chart's displayed table, render spec and provenance are private.
  Retrievers and selectors only receive the chart image, its rendered title and caption, OCR text, embeddings and
  the question text. Reading a private field from a public record raises `HiddenProvenanceError`.
- **Labels come from rows.** The oracle (`chord/programs/oracle.py`) decides validity from the rows each chart
  actually displays, conditioned on the question's program. The same twin can be valid for one question and invalid
  for another.
- **Lineage splits.** Splits are assigned per lineage group *before* any twin is generated. Training labels and pool
  negatives come only from the question's own split. The dataset checker fails on any cross-split lineage, image
  hash or source series.

## Copyright and license

© 2026 Sachin Deb, Wasif Jalal, S M Nayeemul Islam, Mohammad Dalwai
Developed as a course project for **CSE 576: Topics in NLP, Fall 2026**, at **Arizona State University**.
Course instructor: **Dr. Vivek Gupta**.

### License

The source code in this repository is released under the **MIT License** (see [`LICENSE`](LICENSE)). It covers
these parts of the repository:

- the `chord` package, `scripts/`, `tests/` and `configs/`
- the generated figures and tables in `reports/`

### Third-party notices

The MIT License does **not** cover third-party data or models. They keep their own terms:

- **World Bank World Development Indicators**: [CC BY 4.0](https://datacatalog.worldbank.org/public-licenses).
  Source: The World Bank, World Development Indicators.
- **Our World in Data**: charts and data are [CC BY 4.0](https://ourworldindata.org/faqs#can-i-use-or-reproduce-your-data)
  unless stated otherwise. Some underlying series carry the terms of their original providers, which are recorded
  per snapshot.
- **FRED / OECD series** (exploratory track T4c only): subject to the
  [FRED terms of use](https://fred.stlouisfed.org/legal/) and the OECD's terms.
- **Pretrained models** are downloaded from the Hugging Face Hub and used under their own licenses. These are
  SigLIP2, DePlot, ColQwen2, Phi-4 and the Qwen2.5-VL models (3B, 7B and 32B); see each model card. Our LoRA
  adapters are derivatives of Qwen2.5-VL-7B and remain subject to its license. They are not distributed in this
  repository.

Charts rendered from these sources are derived works and must keep the source attribution above if redistributed.
The offline test fixture is fully synthetic.

# AGENTS.md

## Project

Research code for EnergyMem, an energy-based associative memory for agents. The central
claim is Proposition 1: dense top-k retrieval is the `T=1, β→∞, b=0, R=I` corner of the
energy formulation. `tests/test_reduction.py` asserts it, and it gates everything else.
Every reported number lives in a committed JSON under `experiments/results/`.

## Setup

```bash
make setup                      # python3 -m venv .venv && pip install -e ".[all]"
export SSL_CERT_FILE="$(python3 -c 'import certifi;print(certifi.where())')"  # if TLS fails
```

Not installed by `make setup`: `torchvision` (image experiments), `pyarrow` (HotpotQA and
SciFact drivers). `data/` is gitignored and empty in a fresh checkout.

## Commands

```bash
make test                               # .venv/bin/python -m pytest tests/ -q
make lint                               # .venv/bin/ruff check src/ scripts/ tests/
make demo                               # scripts/demo_review2.py, offline
python scripts/verify_paper_numbers.py  # exits 1 if a typed paper number disagrees with its JSON
python scripts/make_tables.py           # regenerates paper/generated/*.tex from results JSON
python scripts/check_data.py            # data inputs present / missing (--strict exits 1)
```

Experiment drivers (`make E1`..`make E6`, `experiments/*.py`, `scripts/exp_*.py`) need
data and can run for a long time. `bash scripts/rebuild_paper.sh` re-runs everything and
builds the PDFs. Do not run these unless asked.

## Layout

- `src/energymem/base.py`: `Retriever` protocol, `Memory`, `RetrievalResult`. Frozen.
- `src/energymem/memory/`: energy functional and descent (`energy.py`), adaptive β,
  lifecycle; `multibeta.py` is a documented dead end kept on purpose.
- `src/energymem/world/`: predictors; `knn_wm.py` works, `jepa.py` is a documented negative result.
- `src/energymem/baselines/`: dense top-k, BM25, hybrid.
- `src/energymem/eval/`: metrics, set metrics, cluster bootstrap, LoCoMo and corpus loaders.
- `experiments/`: drivers; `experiments/results/*.json` are the committed results.
- `experiments/PROTOCOL_CHANGES.md`: dated log of every protocol deviation.
- `experiment-backlog/`: queue of runnable experiments and `PREREG_*.md` preregistrations. No code here.
- `scripts/`: table generator, number and reference verifiers, data check, paper rebuild, docx build.
- `paper/`: TMLR manuscript; `paper/generated/` is generated; `.docx`/`.pdf` are build outputs.
- `docs/`: plan, protocol, ledger (`10_EXPERIMENT_LEDGER.md`), architecture spec, claim trace.
- `tests/`: pytest suite (reduction, mixture readout, set metrics).

## Conventions

- Python >= 3.10, `from __future__ import annotations`, type hints, NumPy-style arrays.
- Ruff, line length 95, target py310 (`pyproject.toml`).
- Core dependency is NumPy only; everything else is an optional extra in `pyproject.toml`.
- Tests are plain pytest functions; `pythonpath = ["src"]`. Tests needing the sentence
  encoder are marked `@pytest.mark.slow` and skip when the model is unavailable.
- Docstrings explain why a thing exists and what failed before it.

## Rules / don't

- Do not edit `src/energymem/base.py` without an issue; it is the shared interface.
- Do not break the reduction: every module needs a null setting that reproduces the
  configuration below it, and the reduction tests must stay exact.
- Never type a number into `paper/`. Tables come from `scripts/make_tables.py`; prose
  numbers are asserted by `scripts/verify_paper_numbers.py`.
- Do not edit `paper/` (including `.docx`, `.pdf`, `generated/`) or existing
  `experiments/results/*.json` unless the task is explicitly about them.
- Do not change preregistered analyses (`docs/04_EXPERIMENT_PROTOCOL.md`,
  `experiment-backlog/PREREG_*.md`). Deviations go in `experiments/PROTOCOL_CHANGES.md`.
- `docs/10_EXPERIMENT_LEDGER.md` is append-only.
- New experiment IDs must not reuse spent IDs (see `experiment-backlog/README.md`).
- One matched frozen encoder across all methods; no tuning on the evaluation split;
  bootstrap over clusters (conversations), never over (seed × question) rows.
- Never touch `VideoExplanation.mp4` (Git LFS, about 1 GB). Do not add large media.
- Do not commit `data/`, `.venv/`, `.cache/` or `experiments/cache/`.
- `make test` rewrites the timestamp in `experiments/results/reduction_check.json`;
  revert it unless the agreement counts changed.

## Before you finish

```bash
make test
make lint
python scripts/verify_paper_numbers.py
git status   # only the files you meant to change; reduction_check.json reverted if only the timestamp moved
```

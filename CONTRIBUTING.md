# Contributing to EnergyMem

EnergyMem is a research codebase that tests whether an agent's long-term memory should be
retrieved by energy-based associative recall rather than top-k embedding search. Dense
top-k is a special case of the energy formulation (Proposition 1), and every result in the
paper is traced to a committed JSON file under `experiments/results/`.

## What is welcome

- **Bug fixes** in `src/energymem/`, with a test that fails before the fix.
- **New tests**, especially for the design invariants listed in the README (every module
  has a null setting that reduces to the configuration below it).
- **Reproductions** of a committed result on other hardware, another encoder cache or other
  seeds. Open an issue with the command you ran, your environment and the JSON you got.
- **Backlog experiments.** `experiment-backlog/README.md` is a self-service queue: pick an
  ID, run it and report it the way that file describes.
- **Documentation fixes**, where a doc disagrees with the code or with a results file.

## Open an issue first for

- Anything under `paper/`. The manuscript is prepared for submission, the tables in
  `paper/generated/` are generated, and the `.docx` files are built by
  `scripts/docx/build_docx.sh`. Do not edit any of them by hand.
- Any change to a committed file in `experiments/results/`, or anything else that would
  change a reported number.
- Preregistered analyses: `docs/04_EXPERIMENT_PROTOCOL.md` and
  `experiment-backlog/PREREG_*.md`. A deviation after seeing results must be logged, with
  a date and a reason, in `experiments/PROTOCOL_CHANGES.md`.
- `src/energymem/base.py`, which is the frozen interface every retriever implements.
- New dependencies, changes to the reduction (Proposition 1), and large refactors.

## Setup

You need Python 3.10 or newer and `make`.

```bash
make setup     # creates .venv and runs pip install -e ".[all]"
```

`make setup` does not install `torchvision` (needed by the two image experiments) or
`pyarrow` (needed by the HotpotQA and SciFact drivers). If `torch.hub` or `urllib` fails
with `CERTIFICATE_VERIFY_FAILED`, point Python at the `certifi` bundle:

```bash
export SSL_CERT_FILE="$(python3 -c 'import certifi;print(certifi.where())')"
```

Data is not committed (`data/` is gitignored). The README gives the download commands for
LoCoMo and Imagenette; `python scripts/check_data.py` lists every other input, where it
goes and which drivers need it. You do not need any data to run the tests or the checks
below.

## Checks

```bash
make test                              # pytest suite; Proposition 1 gates everything
make lint                              # ruff over src/, scripts/, tests/
python scripts/verify_paper_numbers.py # typed numbers in the paper vs the result JSONs
python scripts/check_data.py           # which data inputs are present
```

Tests that need the sentence encoder are marked `slow` and skip when the model is not
available. `make test` rewrites `experiments/results/reduction_check.json` with a fresh
timestamp. Do not commit that file unless the agreement counts changed, and if they did,
that is a result change: open an issue.

## Making a change

1. Fork the repo and create a branch from `main`.
2. Keep the pull request small and focused on one thing.
3. In the description, say what changed, how you checked it (the commands above, plus any
   driver you ran) and link the issue.

Rules specific to this repo:

- **Generate, never type.** Tables come from `python scripts/make_tables.py` and prose
  numbers are checked by `scripts/verify_paper_numbers.py`. Never write a number by hand.
- **Commit a driver together with its output.** A new experiment's script goes in
  `experiments/`, its JSON in `experiments/results/`, in the same commit. An uncommitted
  script is not a result.
- **The experiment ledger is append-only.** A wrong entry in
  `docs/10_EXPERIMENT_LEDGER.md` is corrected by a new row that points back, never by
  editing the old one.
- **Follow the rules in the README**: one matched encoder for every method, no tuning on
  the evaluation split, clustered intervals, and negative results reported as such.
- **Do not touch `VideoExplanation.mp4`.** It is a large file stored with Git LFS. Do not
  move, re-encode or re-commit it, and do not add other large media.
- Do not commit anything under `data/`, `.venv/` or `experiments/cache/`.

## Reporting bugs

Open an issue with:

- your OS, Python version and the output of `.venv/bin/pip freeze` (or at least numpy,
  torch and sentence-transformers versions);
- the exact command you ran;
- the full output or traceback;
- for a result that does not reproduce, the JSON you got next to the committed one.

## License

By contributing, you agree that your contributions will be licensed under the same license as
this project (see [LICENSE](LICENSE)).

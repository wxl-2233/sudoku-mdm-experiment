# Conflict-Aware Decoding for Sudoku with Masked Diffusion Models

A course research project that compares eight decoding strategies (random/fixed order, confidence-based ordering, rule filtering, conflict-aware submission) on a **single** masked diffusion model and a **single** set of Sudoku puzzles, analyzing how decoding order, local constraint handling, and inference cost affect end-to-end solving performance.

[中文 README](README_zh.md)

## Overview

Masked Diffusion Models (MDMs) can fill masked tokens in essentially arbitrary order at inference time, yet the effect of decoding order and submission policy on generation quality has rarely been compared systematically on structured discrete tasks. Sudoku is a constraint satisfaction problem (CSP) whose constraints are fully explicit and cheap to verify — an ideal testbed for separating *neural confidence* from *explicit rule constraints* in the decoding process.

This project fixes the pretrained **Sudoku-DiT** model (~1.28M params, [model card](https://huggingface.co/tchauffi/sudoku-dit), Apache-2.0) — **no training or fine-tuning of any weights** — and compares eight decoding strategies (M0–M7) at four per-round submission sizes (k = 1/2/4/8) on 90 uniquely solvable puzzles, producing 1,260 formal run records. This project does **not** propose a new diffusion model.

**Key findings**:

- Confidence-based ordering (success rate 85.6%–86.7%) greatly outperforms random order (13.3%), fixed order (18.9%), and the pure rule-based Naked Single baseline (27.8%);
- Per-cell rule filtering and conflict-aware submission (M7) eliminate *all* same-round submission conflicts (zero violations), but do **not** significantly improve end-to-end success rate in this experiment (+2 puzzles at k=8 only; McNemar p=0.5, bootstrap CI contains 0);
- Doubling k roughly halves the number of model forward passes (NFE), at the cost of a lower success rate — a clear accuracy–calls trade-off.

## Research Questions

- **RQ1**: Under identical model weights, how do different confidence-based decoding orders (max confidence / min entropy / max margin) differ?
- **RQ2**: Do Sudoku rule constraints improve the success rate? What are the respective roles of per-cell rule filtering and same-round conflict-aware submission?
- **RQ3**: How does the per-round submission count k affect success rate and inference cost (NFE)?

## Methods M0–M7

| Method | Description |
|---|---|
| M0 | Pure rule baseline: Naked Single propagation only (no model, no backtracking; records `stalled` when stuck) |
| M1 | Random position order (fixed seed) |
| M2 | Fixed left-to-right position order |
| M3 | Descending by raw max confidence $\max_d P_i(d)$ |
| M4 | Ascending by predictive entropy $H_i=-\sum_d P_i(d)\ln P_i(d)$ |
| M5 | Descending by margin (top1 − top2 probability) |
| M6 | Per-cell rule filtering (zero out illegal candidates, renormalize) + ordering by max legal confidence |
| M7 | M6 + conflict-aware greedy submission (up to k cells; skip a position if it conflicts with this round's picks; no second candidate) |

**M6 vs M7**: M6 only guarantees that *each individual submission* is legal — selected positions within the same round are **not** checked against each other, so same-round conflicting digits can still be submitted. M7 greedily selects up to k positions on top of M6's ranking, forbidding conflicts with the current board and with positions already picked this round. Neither backtracks, remasks, or revises committed cells. M3–M5 use raw model probabilities; M6/M7 use filtered, renormalized probabilities.

## Results

Overall (k=1, n=90 uniquely solvable puzzles; success = complete board, valid rows/columns/boxes, givens preserved):

| Method | M0 | M1 | M2 | M3 | M4 | M5 | M6 | M7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Success rate | 27.8% | 13.3% | 18.9% | 86.7% | 86.7% | 85.6% | 86.7% | 86.7% |

M6/M7 across k (n=90 per setting):

| k | M6 | M7 | M6 violation records | M7 violation records |
|---|---:|---:|---:|---:|
| 1 | 86.7% | 86.7% | 0 | 0 |
| 2 | 85.6% | 85.6% | 6 | 0 |
| 4 | 80.0% | 80.0% | 10 | 0 |
| 8 | 67.8% | 70.0% | 18 | 0 |

Note: M7 does eliminate same-round conflicts at k=2/4/8 (violations = 0), but there is **no statistical evidence** that it improves end-to-end success rate (at k=8: McNemar exact p=0.5, paired bootstrap 95% CI [0, 0.0556] contains 0). Increasing k reduces NFE from ~49 to ~6 while success rate drops.

![Overall success rate](paper/figures/fig1_overall_success_rate.png)

![Success by clue density](paper/figures/fig2_success_by_clue_density.png)

![Success across k](paper/figures/fig3_success_by_k.png)

![Constraint violations](paper/figures/fig4_constraint_violations.png)

More figures in [`paper/figures/`](paper/figures/); statistical conventions in [`paper/experiment_statistics.md`](paper/experiment_statistics.md).

## Installation

Verified environment: Windows 11 + Conda, Python 3.10.20, PyTorch 2.14.1+cpu (CPU-only machine).

```bash
git clone <repository-url>
cd sudoku-mdm-experiment

python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

## Model Download

Model weights are **not** committed to this repository (see `.gitignore`). Download and place under `models/` before running:

- Model page: <https://huggingface.co/tchauffi/sudoku-dit> (Apache-2.0 license)
- Required files: `model.safetensors` and `config.json`
- If huggingface.co is unreachable, use the mirror:

```bash
mkdir -p models
curl -L -o models/model.safetensors https://hf-mirror.com/tchauffi/sudoku-dit/resolve/main/model.safetensors
curl -L -o models/config.json https://hf-mirror.com/tchauffi/sudoku-dit/resolve/main/config.json
```

`vendor/nonet/` contains the official model source (Apache-2.0) and is shipped with this repository.

## Usage

```bash
python scripts/check_environment.py     # environment check
python scripts/test_model.py            # model loading & forward verification (needs weights in models/)
python scripts/test_rules.py            # unit tests for rule utilities
python scripts/test_decoding.py         # unit tests for M0–M7 decoding logic
python scripts/generate_dataset.py debug   # 10 debug puzzles  -> data/debug/
python scripts/generate_dataset.py smoke   # 30 smoke puzzles  -> data/smoke/
python scripts/generate_dataset.py formal  # 90 formal puzzles -> data/formal/ (seed 20261225)
python scripts/run_one_puzzle.py        # one-puzzle M0–M7 demo
python scripts/run_formal_experiment.py  # formal experiment (90 puzzles x 14 settings, ~3 min on CPU)
python scripts/make_paper_outputs.py    # regenerate paper figures/tables from raw JSON
python scripts/build_docx.py            # build paper/main.docx from paper/main.md
```

**Note**: the formal experiment has already been completed; its results live in `results/raw/phase5_formal.json` (1,260 records). Re-running `run_formal_experiment.py` will produce *new* records using the same data/model/seeds and **overwrite** that JSON — back it up first if you need the original. `run_smoke_test.py` (smoke test) and `audit_phase5.py` (result audit) are also available.

## Reproducibility

| Item | Value |
|---|---|
| Python / PyTorch | 3.10.20 / 2.14.1+cpu |
| Model | tchauffi/sudoku-dit (1,282,185 params; hidden 128 / heads 4 / blocks 4) |
| Device | CPU (formal run took ~191s total; timings do not reflect GPU performance) |
| Dataset | 90 uniquely solvable puzzles (high 35×30 / mid 28×30 / low 24×30 givens), seed 20261225 |
| Decode seed | 42 (`config.yaml`) |
| Run volume | 14 settings × 90 puzzles = 1,260 records (M6/M7 at k=1 counted once) |
| Metrics | success rate (complete + valid + givens preserved), NFE, decoding rounds, violation records / conflict totals, runtime |
| Statistics | Wilson 95% CI; paired McNemar exact test and paired bootstrap (seed 42, 10,000 resamples) for M6 vs M7 |
| Raw results | `results/raw/phase5_formal.json`; summaries in `results/tables/phase5_*.csv` |

The debug set (`data/debug/`, 10 puzzles) and smoke set (`data/smoke/`, 30 puzzles) were used for development only — **all reported conclusions come from the formal set**; phase-4 smoke results are kept separately in `results/raw/phase4_smoke.json`.

## Paper & References

- Paper (Chinese draft): [`paper/main.md`](paper/main.md) / [`paper/main.docx`](paper/main.docx)
- References: [`paper/references.md`](paper/references.md) (GB/T 7714) / [`paper/references.bib`](paper/references.bib)
- Related work draft & literature audit log: [`paper/related_work.md`](paper/related_work.md) / [`paper/literature_review.md`](paper/literature_review.md)
- Figures & tables: [`paper/figures/`](paper/figures/), [`paper/tables/`](paper/tables/), [`paper/figure_captions.md`](paper/figure_captions.md)

## License

- Experiment code in this repository: license TBD (MIT suggested; a LICENSE file will be added upon confirmation).
- `vendor/nonet/` (official Sudoku-DiT source) and the model weights: Apache-2.0, copyright Thibaut Chauffier. This project claims no rights over the model weights or official code.

## Repository Layout

```text
├── README.md / README_zh.md
├── requirements.txt / config.yaml / .gitignore
├── src/            # rule utils, generator, model wrapper, M0–M7 strategies, evaluator
├── scripts/        # checks, tests, dataset generation, experiment runners, figure/doc builders
├── models/         # model weights (not committed) and model card
├── vendor/nonet/   # official Sudoku-DiT source (Apache-2.0)
├── data/           # debug / smoke / formal datasets
├── results/        # raw per-run records + summary tables
└── paper/          # paper, figures, tables, references
```

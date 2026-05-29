# Selective Inference After Adaptive Hypothesis Generation

This repository contains theory notes and simulation code for post-selection inference
after data-adaptive hypothesis generation. The central problem is that ordinary
p-values are not calibrated when the same evidence is used both to choose a hypothesis
and to test it.

The project studies workflows where an analyst or model chooses a hypothesis after
seeing a controlled randomized transcript of the data. The final p-value conditions on
the induced selection event, so inference targets the selected hypothesis rather than a
fixed hypothesis chosen in advance.

## Main Ideas

- Naive post-selection p-values can be severely anti-conservative.
- Sample splitting controls Type I error by separating selection from inference, but
  uses less information for the final test.
- Randomized transcript methods condition on the selection event and can recover power
  while preserving selected-hypothesis validity.
- The main implementation uses a rank-1 randomized transcript protocol, where the
  selection weight is known and the corrected p-value can be computed by quadrature.
- In correlated designs, selected-hypothesis rejection and planted-signal recovery are
  distinct endpoints. The stricter scientific endpoint is the joint event: select the
  planted signal and reject it.

## Repository Layout

```text
src/selective_inference_sim/   Core simulation and inference routines
scripts/                       Reproducible experiment entry points
tests/                         Unit tests for statistics, summaries, and CLIs
docs/theory/                   Theorem notes and derivations
docs/results/                  Curated simulation summaries and interpretation
```

Generated data, tables, figures, cache directories, and local environment files are
ignored by git.

## Installation

The package requires Python 3.10 or newer.

```bash
python -m pip install -e ".[dev]"
```

## Key Commands

Run the baseline sample-splitting experiment:

```bash
python scripts/run_baseline_simulation.py --reps 1000 --seed 20260526
```

Run the deterministic transcript grid:

```bash
python scripts/run_deterministic_final_grid_simulation.py \
  --reps 1000 \
  --robustness-reps 200 \
  --seed 20260527 \
  --outer-nodes 15 \
  --hermite-nodes 11 \
  --robust-outer-nodes 25 \
  --robust-hermite-nodes 17 \
  --jobs 4
```

Run the correlated Gaussian tuning grid:

```bash
python scripts/run_correlated_tuning_simulation.py \
  --reps 200 \
  --seed 20260529 \
  --p 50 \
  --outer-nodes 15 \
  --hermite-nodes 11 \
  --jobs 4 \
  --single-taus 0.25,0.5,1.0 \
  --repeated-taus 0.25,0.5,1.0 \
  --transcript-counts 3,5
```

Prepare a TCGA/GDC expression matrix after downloading the manifest, metadata TSV, and
STAR-Counts files:

```bash
python scripts/prepare_gdc_tcga_expression.py \
  --sample-sheet data/raw/gdc/tcga_brca_metadata.tsv \
  --download-dir data/raw/gdc/tcga_brca_star_counts \
  --output data/processed/tcga_brca_expression_top500.csv \
  --top-variable-genes 500 \
  --file-id-column file_id \
  --file-name-column file_name \
  --sample-id-column cases.0.samples.0.submitter_id \
  --duplicate-sample-policy first_file_id
```

Run a semi-synthetic TCGA/GDC experiment:

```bash
python scripts/run_gdc_semisynthetic_simulation.py \
  --expression-matrix data/processed/tcga_brca_expression_top500.csv \
  --output-dir outputs/tables/gdc_semisynthetic \
  --p 50 \
  --reps 1000 \
  --effect-sizes 0.0,2.0,3.0,4.0 \
  --shrinkage 0.2 \
  --seed 20260531 \
  --single-taus 0.5 \
  --repeated-configs 0.5:3,1.0:3 \
  --outer-nodes 15 \
  --hermite-nodes 11
```

## Current Findings

Across the reported simulation grids, naive post-selection inference is invalid.
Sample splitting and transcript corrections remain near the target Type I error. In
independent Gaussian settings, transcript corrections show a clear selected-hypothesis
power gain over sample splitting. In correlated and TCGA-derived settings, the power
comparison is more nuanced and should be interpreted using both selected-hypothesis
rejection and true-signal recovery metrics.

## Verification

```bash
python -m pytest -q
python -m ruff check .
```

## Status

This is a research codebase supporting manuscript development. The strongest current
claim is selected-hypothesis validity under controlled randomized transcript workflows.

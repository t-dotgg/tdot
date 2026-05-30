# Randomized Transcript Carving for Constrained LLM-Assisted Selection

This repository contains theory notes and simulation code for valid p-values after
constrained LLM-assisted hypothesis selection under a randomized transcript protocol.
The central problem is that ordinary p-values are not calibrated when the same
exploratory evidence is used both to choose a hypothesis and to test it.

The main manuscript spine is exact Randomized Transcript Carving (RTC): a constrained
LLM receives only transcript-visible randomized scores, selects according to a
pre-specified rank-1 transcript rule, and the final test conditions on that
transcript-induced selection event. The simulations compare naive selected p-values,
sample splitting, and exact RTC in Gaussian and TCGA-derived semi-synthetic panels.
Free-form black-box LLM selection is treated as a secondary extension because its
selection weights must be estimated or bounded before validity can be claimed.

## Main Ideas

- Naive selected p-values can be severely anti-conservative.
- Sample splitting controls Type I error by separating selection from inference, but
  uses only part of the data for the final test.
- Exact RTC conditions on the randomized-transcript selection event and can recover
  rejection efficiency while preserving selected-hypothesis validity.
- The main theorem is for constrained LLM-assisted hypothesis selection under a
  pre-specified randomized transcript protocol. Protocol violations are logged rather
  than treated as valid exact-weight selections.
- Black-box/free-form LLM selection is a sensitivity-analysis extension. It becomes
  defensible only when selection weights are known, sharply bounded, or otherwise
  represented with uncertainty accounted for.
- In correlated designs, selected-hypothesis rejection and recovery of the planted
  signal are different endpoints. The stricter scientific metric is the joint event:
  select the planted signal and reject it.

## Repository Layout

```text
src/selective_inference_sim/   Core simulation and inference routines
scripts/                       Reproducible experiment entry points
tests/                         Unit tests for statistics, summaries, and CLIs
docs/theory/                   Theorem notes and derivations
docs/results/                  Curated simulation summaries and interpretation
```

Generated data, tables, figures, and cache directories are ignored by git. The curated
results summary is tracked in `docs/results/simulation_results.md`.

## Installation

The package requires Python 3.10 or newer.

```bash
python -m pip install -e ".[dev]"
```

## Reproducing Experiments

The main theoretical statement is in
`docs/theory/main_llm_selective_inference_theorem.md`. The older theorem notes give the
holdout baseline and special randomized-transcript cases.

Baseline sample-splitting experiment:

```bash
python scripts/run_baseline_simulation.py --reps 1000 --seed 20260526
```

Deterministic transcript final grid:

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

Correlated Gaussian tuning grid:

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

## TCGA/GDC Semi-Synthetic Workflow

First create GDC query artifacts for TCGA-BRCA Primary Tumor STAR-Counts:

```bash
python scripts/prepare_gdc_tcga_expression.py \
  --project TCGA-BRCA \
  --sample-type "Primary Tumor" \
  --write-filter-json data/raw/gdc/tcga_brca_star_counts_filter.json \
  --write-manifest-url data/raw/gdc/tcga_brca_star_counts_manifest_url.txt \
  --write-metadata-url data/raw/gdc/tcga_brca_star_counts_metadata_url.txt
```

After downloading the manifest, metadata TSV, and STAR-Counts files from GDC, build a
log2(TPM + 1) expression matrix:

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

Run a semi-synthetic selective-inference experiment:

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

The runner writes raw results plus summaries for null rejection, selected-hypothesis
rejection, selection accuracy, and true-signal rejection. It also writes the historical
`gdc_semisynthetic_power_summary.csv` filename for compatibility; the clearer current
name is `gdc_semisynthetic_selected_rejection_summary.csv`.

Run the GDC robustness grid across candidate-set sizes, shrinkage levels, and seeds:

```bash
python scripts/run_gdc_robustness_grid.py \
  --expression-matrix data/processed/tcga_brca_expression_top500.csv \
  --output-dir outputs/tables/gdc_robustness \
  --p-values 25,50,100 \
  --shrinkages 0.1,0.2,0.5 \
  --seeds 20260601,20260602,20260603 \
  --reps 300 \
  --effect-sizes 0.0,2.0,3.0 \
  --single-taus 0.5 \
  --repeated-configs 0.5:3,1.0:3 \
  --outer-nodes 15 \
  --hermite-nodes 11 \
  --jobs 3
```

## Current Findings

The simulations consistently show that naive post-selection p-values are invalid after
constrained randomized-transcript hypothesis selection. Sample splitting and exact RTC
remain near the target Type I error in the reported grids.

The main theorem explains why this is the right target: validity is for the selected
hypothesis, conditional on the information exposed through the randomized transcript.
The independent Gaussian experiments show a clear selected-hypothesis power gain for
the transcript corrections over plain sample splitting. The correlated and GDC-based
experiments are more nuanced: transcript methods can raise selected-hypothesis
rejection rates, but the scientific interpretation depends on whether the selected
hypothesis is the planted signal. For those designs, the headline comparison should use
the joint true-signal rejection metric rather than selected-hypothesis rejection alone.

## Verification

Run the test suite:

```bash
python -m pytest -q
```

Run lint checks:

```bash
python -m ruff check .
```

## Status

This is a research codebase supporting manuscript development. The current results
support exact RTC for constrained LLM-assisted selection under a randomized transcript
protocol, with black-box/free-form LLM selection documented as an unresolved extension.
Claims about power are design-dependent and should distinguish selected-target
inference from planted-signal recovery.

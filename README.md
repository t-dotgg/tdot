# Selective Inference for LLM-Assisted Hypothesis Generation

This repository contains simulation code, tests, and theory notes for valid
post-selection inference after data-dependent hypothesis generation. The motivating
problem is simple: if a hypothesis is chosen after inspecting exploratory summaries, an
ordinary p-value for that selected hypothesis is generally not valid unless the
selection step is accounted for.

The project treats hypothesis generation as a black-box selection procedure and studies
when selected-hypothesis p-values remain calibrated. The current implementation compares
naive post-selection testing with sample splitting, randomized transcript corrections,
repeated randomized transcripts, deterministic quadrature p-values, and correlated
Gaussian robustness checks.

## Main Contributions

- A reproducible simulation framework for post-selection inference after adaptive
  hypothesis choice.
- Baseline experiments showing severe Type I error inflation for naive selected
  p-values.
- Holdout inference routines that restore validity for arbitrary black-box selection.
- Randomized transcript procedures that condition on the selection event and can recover
  power relative to plain sample splitting in independent Gaussian designs.
- Deterministic quadrature implementations for one-transcript and repeated-transcript
  selective p-values.
- Robustness experiments for correlated Gaussian test statistics with covariance-aware
  conditional corrections.

## Repository Layout

```text
src/selective_inference_sim/   Core simulation and inference library
scripts/                       Reproducible experiment entry points
tests/                         Unit tests for statistical and numerical routines
docs/theory/                   Theorem statements and derivations
docs/results/                  Curated simulation summaries
```

Generated tables and figures are written to `outputs/`, which is intentionally ignored
by git.

## Installation

```bash
python -m pip install -e ".[dev]"
```

The package requires Python 3.10 or newer.

## Reproducing Results

Baseline sample-splitting experiment:

```bash
python scripts/run_baseline_simulation.py --reps 1000 --seed 20260526
```

Deterministic transcript final grid:

```bash
python scripts/run_deterministic_final_grid_simulation.py --reps 1000 --robustness-reps 200 --seed 20260527 --outer-nodes 15 --hermite-nodes 11 --robust-outer-nodes 25 --robust-hermite-nodes 17 --jobs 4
```

Correlated Gaussian tuning and robustness experiment:

```bash
python scripts/run_correlated_tuning_simulation.py --reps 200 --seed 20260529 --p 50 --outer-nodes 15 --hermite-nodes 11 --jobs 4 --single-taus 0.25,0.5,1.0 --repeated-taus 0.25,0.5,1.0 --transcript-counts 3,5
```

The curated numerical summary is in `docs/results/simulation_results.md`.

## Current Findings

The strongest current result is the deterministic final-grid experiment. In an
independent Gaussian design with 50 candidate hypotheses, naive selected p-values reject
under the null more than 90% of the time at a nominal 5% level. The corrected transcript
methods remain near the intended Type I error level and recover substantial power
relative to plain sample splitting.

Correlated Gaussian experiments preserve Type I error control when the conditional
correction uses the covariance model. The power advantage over sample splitting is
design-dependent, which is an important limitation and a useful guide for the next
theoretical step.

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

This is a research codebase intended to support manuscript development. The current
results are promising for independent Gaussian settings and credible for covariance-aware
correlated settings, but the correlated-design power behavior still needs sharper theory
before the method should be presented as broadly dominant over sample splitting.

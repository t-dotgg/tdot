# Deterministic Runtime Optimization Design

## Goal

Make deterministic 2B/3B simulations fast enough for larger local runs without changing the statistical target, output schema, or public experiment runner behavior.

## Current Bottleneck

Profiling shows the main cost is `single_transcript_winner_probabilities`. Each deterministic selective p-value evaluates the transcript selection weight at many outer quadrature nodes. The current implementation loops over every candidate winner and every Hermite node in Python, so both one-transcript and repeated-transcript methods pay that cost repeatedly.

Measured baseline on a representative `p=50`, `outer_nodes=15`, `hermite_nodes=11`, `M=5` repeated p-value:

- Current repeated deterministic p-value: about `0.17s`.
- Prototype vectorized winner probability calculation: about `0.04s`.

## Design

1. Cache deterministic quadrature nodes with `functools.lru_cache` so repeated calls do not rebuild Hermite and Legendre grids.
2. Replace the Python winner loop with NumPy broadcasting:
   - Build the pairwise statistic difference matrix.
   - Evaluate all Hermite-node CDF products in one vectorized block.
   - Preserve the existing normalization and public function signature.
3. Add a selected-coordinate helper for option 2B:
   - The one-transcript p-value only needs \(w_j(t)\), the probability that the selected coordinate wins.
   - Compute this directly instead of calculating all `p` winner probabilities.
4. Keep option 3B using the full winner-probability vector, because plurality aggregation needs every candidate's one-transcript probability.

## Non-Goals

- No multiprocessing in this pass.
- No changes to the theorem statement or correction formula.
- No approximation change beyond algebraically equivalent vectorization.
- No timing assertions in unit tests, because they are brittle across machines.

## Verification

- Unit tests compare the new selected-coordinate helper against the corresponding coordinate from `single_transcript_winner_probabilities`.
- Existing deterministic p-value tests must keep passing.
- Full repository test suite must pass.
- Manual benchmark compares representative repeated and single deterministic p-value runtimes before/after the optimization.

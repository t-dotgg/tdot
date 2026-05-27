# Deterministic Runtime Optimization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Speed up deterministic 2B/3B p-value computation while preserving the same quadrature target and existing experiment interfaces.

**Architecture:** Cache quadrature nodes, vectorize all one-transcript winner probabilities, and add a direct selected-coordinate weight helper for one-transcript p-values. Repeated transcripts keep the existing plurality dynamic programming but consume the faster vectorized probability vector.

**Tech Stack:** Python 3.11, NumPy, SciPy, pytest.

---

## File Structure

- Modify `src/selective_inference_sim/deterministic_transcripts.py`
  - Cache Hermite and Legendre quadrature nodes.
  - Vectorize `single_transcript_winner_probabilities`.
  - Add `_single_transcript_selection_probability`.
  - Use the selected-coordinate helper inside `randomized_transcript_quadrature_p_value`.
- Modify `tests/test_deterministic_transcripts.py`
  - Add equivalence tests for `_single_transcript_selection_probability`.
  - Keep existing probability and p-value behavior tests.

---

### Task 1: Add Selected-Coordinate Equivalence Test

**Files:**
- Modify: `tests/test_deterministic_transcripts.py`

- [ ] **Step 1: Write the failing test**

Add `_single_transcript_selection_probability` to the import list and append:

```python
def test_single_transcript_selection_probability_matches_probability_vector():
    statistics = np.array([1.8, 0.7, -0.4, 0.1], dtype=np.float64)

    probabilities = single_transcript_winner_probabilities(
        statistics,
        tau=0.7,
        hermite_nodes=25,
    )
    selected_probability = _single_transcript_selection_probability(
        statistics,
        selected_index=0,
        tau=0.7,
        hermite_nodes=25,
    )

    assert selected_probability == pytest.approx(probabilities[0], abs=1e-10)
```

- [ ] **Step 2: Verify red**

Run:

```bash
/opt/homebrew/bin/python3.11 -m pytest tests/test_deterministic_transcripts.py::test_single_transcript_selection_probability_matches_probability_vector -q
```

Expected: fail because `_single_transcript_selection_probability` is not defined.

- [ ] **Step 3: Commit only the failing test is not required**

Do not commit the red state. Continue to Task 2.

---

### Task 2: Implement Vectorized Winner Probabilities And Selected Helper

**Files:**
- Modify: `src/selective_inference_sim/deterministic_transcripts.py`

- [ ] **Step 1: Cache quadrature nodes**

Import `lru_cache` from `functools`. Add caching to `_standard_normal_expectation_nodes` and create cached Legendre nodes:

```python
@lru_cache(maxsize=None)
def _standard_normal_expectation_nodes(
    node_count: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    nodes, weights = hermgauss(node_count)
    return (
        np.sqrt(2.0) * nodes.astype(np.float64),
        (weights / np.sqrt(np.pi)).astype(np.float64),
    )


@lru_cache(maxsize=None)
def _legendre_nodes(node_count: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    nodes, weights = leggauss(node_count)
    return nodes.astype(np.float64), weights.astype(np.float64)
```

Update `_integrate_standard_normal_weighted` to call `_legendre_nodes(node_count)`.

- [ ] **Step 2: Vectorize `single_transcript_winner_probabilities`**

Replace the nested winner/Hermite loops with:

```python
    noise_nodes, noise_weights = _standard_normal_expectation_nodes(hermite_nodes)
    p = int(statistics.shape[0])
    scaled_differences = (statistics[:, np.newaxis] - statistics[np.newaxis, :]) / tau
    log_terms = special.log_ndtr(
        noise_nodes[:, np.newaxis, np.newaxis] + scaled_differences[np.newaxis, :, :]
    )
    indices = np.arange(p)
    log_terms[:, indices, indices] = 0.0
    log_probability_terms = np.sum(log_terms, axis=2)
    probabilities = noise_weights @ np.exp(log_probability_terms)

    total = float(probabilities.sum())
    if total <= 0.0:
        raise RuntimeError("winner probability quadrature underflowed")
    return probabilities / total
```

- [ ] **Step 3: Add selected-coordinate helper**

Add:

```python
def _single_transcript_selection_probability(
    statistics: NDArray[np.float64],
    *,
    selected_index: int,
    tau: float,
    hermite_nodes: int = 31,
) -> float:
    _validate_statistics(statistics)
    if selected_index < 0 or selected_index >= statistics.shape[0]:
        raise ValueError("selected_index must be inside the statistic vector")
    if tau <= 0.0:
        raise ValueError("tau must be positive")
    if hermite_nodes < 5:
        raise ValueError("hermite_nodes must be at least 5")

    noise_nodes, noise_weights = _standard_normal_expectation_nodes(hermite_nodes)
    competitors = np.arange(statistics.shape[0]) != selected_index
    scaled_differences = (
        statistics[selected_index] - statistics[competitors]
    ) / tau
    log_probability_terms = np.sum(
        special.log_ndtr(noise_nodes[:, np.newaxis] + scaled_differences[np.newaxis, :]),
        axis=1,
    )
    return float(np.dot(noise_weights, np.exp(log_probability_terms)))
```

- [ ] **Step 4: Use helper in one-transcript p-value**

Inside `randomized_transcript_quadrature_p_value`, replace the call to `single_transcript_winner_probabilities` with `_single_transcript_selection_probability`.

- [ ] **Step 5: Verify green**

Run:

```bash
/opt/homebrew/bin/python3.11 -m pytest tests/test_deterministic_transcripts.py -q
```

Expected: all deterministic transcript tests pass.

- [ ] **Step 6: Commit**

```bash
git add src/selective_inference_sim/deterministic_transcripts.py tests/test_deterministic_transcripts.py
git commit -m "Optimize deterministic transcript quadrature core"
```

---

### Task 3: Verify Full Suite And Benchmark

**Files:**
- No source modifications expected.

- [ ] **Step 1: Run full tests**

```bash
/opt/homebrew/bin/python3.11 -m pytest -q
```

Expected: all tests pass.

- [ ] **Step 2: Run representative benchmark**

```bash
/opt/homebrew/bin/python3.11 -c 'import sys, time, numpy as np; from pathlib import Path; sys.path.insert(0, str(Path.cwd()/"src")); from selective_inference_sim.deterministic_transcripts import randomized_transcript_quadrature_p_value, repeated_transcript_quadrature_p_value, single_transcript_winner_probabilities; rng=np.random.default_rng(0); z=rng.normal(size=50); j=int(np.argmax(z)); tests=[("winner_probs", lambda: single_transcript_winner_probabilities(z, tau=0.5, hermite_nodes=11)), ("single_p", lambda: randomized_transcript_quadrature_p_value(z, selected_index=j, tau=0.5, outer_nodes=15, hermite_nodes=11)), ("repeated_p_m5", lambda: repeated_transcript_quadrature_p_value(z, selected_index=j, tau=0.5, transcript_count=5, outer_nodes=15, hermite_nodes=11))]; [print(name, round((lambda t0: (fn(), time.perf_counter()-t0)[1])(time.perf_counter()), 4)) for name, fn in tests]'
```

Expected: `repeated_p_m5` materially faster than the pre-optimization baseline around `0.17s`, and `single_p` faster than the pre-optimization baseline around `0.16s`.

- [ ] **Step 3: Commit benchmark note if docs are changed**

Only commit docs if a durable benchmark note is added. Otherwise leave no change.

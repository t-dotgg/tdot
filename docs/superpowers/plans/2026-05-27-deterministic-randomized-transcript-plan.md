# Deterministic Randomized Transcript Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add deterministic quadrature p-values for option 2B and option 3B, then run first simulations without Monte Carlo p-value estimation.

**Architecture:** Create a new deterministic module that computes one-transcript winner probabilities, plurality probabilities, and selective p-values by fixed quadrature. Add experiment runners and a script that compare `naive`, `sample_split`, `randomized_transcript_quadrature`, and `repeated_transcript_quadrature`. Keep existing Monte Carlo code for comparison, but do not use it in the new deterministic script.

**Tech Stack:** Python 3.11, NumPy, SciPy, pandas, matplotlib, pytest.

---

## File Structure

- Create `src/selective_inference_sim/deterministic_transcripts.py`
  - Deterministic Gauss-Hermite and Gauss-Legendre quadrature utilities.
  - Single-transcript winner probabilities.
  - Plurality dynamic programming.
  - Option 2B and 3B selective p-values and inference wrappers.
- Create `tests/test_deterministic_transcripts.py`
  - Tests probability bounds, symmetry, plurality DP behavior, and deterministic p-value wrappers.
- Create `src/selective_inference_sim/deterministic_experiments.py`
  - Null and power experiment runners for deterministic 2B/3B.
- Create `tests/test_deterministic_experiments.py`
  - Tests schema, deterministic output, and method coverage.
- Create `scripts/run_deterministic_transcript_simulation.py`
  - Writes deterministic 2B/3B output tables and figures.
- Create `docs/theory/deterministic_randomized_transcript_theorem.md`
  - Replaces Monte Carlo approximation language with deterministic quadrature target.
- Modify `docs/results/findings_so_far.md`
  - Add first deterministic 2B/3B results after running the script.

---

### Task 1: Deterministic Probability And P-Value Core

**Files:**
- Create: `src/selective_inference_sim/deterministic_transcripts.py`
- Create: `tests/test_deterministic_transcripts.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_deterministic_transcripts.py`:

```python
import numpy as np
import pytest

from selective_inference_sim.deterministic_transcripts import (
    DeterministicPValueResult,
    GaussianInferenceResult,
    plurality_selection_probability,
    repeated_transcript_quadrature_inference,
    repeated_transcript_quadrature_p_value,
    randomized_transcript_quadrature_inference,
    randomized_transcript_quadrature_p_value,
    single_transcript_winner_probabilities,
)


def test_single_transcript_winner_probabilities_are_symmetric():
    statistics = np.zeros(4, dtype=np.float64)

    probabilities = single_transcript_winner_probabilities(
        statistics,
        tau=1.0,
        hermite_nodes=25,
    )

    np.testing.assert_allclose(probabilities, np.full(4, 0.25), atol=2e-4)
    assert probabilities.sum() == pytest.approx(1.0, abs=2e-4)


def test_single_transcript_winner_probabilities_favor_larger_statistic():
    statistics = np.array([2.0, 0.0, -1.0], dtype=np.float64)

    probabilities = single_transcript_winner_probabilities(
        statistics,
        tau=0.8,
        hermite_nodes=31,
    )

    assert probabilities[0] > probabilities[1] > probabilities[2]
    assert probabilities.sum() == pytest.approx(1.0, abs=2e-4)


def test_plurality_selection_probability_matches_one_transcript_probability():
    probabilities = np.array([0.2, 0.5, 0.3], dtype=np.float64)

    assert plurality_selection_probability(
        probabilities,
        selected_index=1,
        transcript_count=1,
    ) == pytest.approx(0.5)


def test_plurality_selection_probability_uses_smallest_index_tie_break():
    probabilities = np.array([0.5, 0.5], dtype=np.float64)

    first = plurality_selection_probability(probabilities, selected_index=0, transcript_count=2)
    second = plurality_selection_probability(probabilities, selected_index=1, transcript_count=2)

    assert first == pytest.approx(0.75)
    assert second == pytest.approx(0.25)


def test_randomized_transcript_quadrature_p_value_is_bounded():
    statistics = np.array([1.1, 0.2, -0.4], dtype=np.float64)

    result = randomized_transcript_quadrature_p_value(
        statistics,
        selected_index=0,
        tau=1.0,
        outer_nodes=31,
        hermite_nodes=25,
    )

    assert isinstance(result, DeterministicPValueResult)
    assert result.method == "randomized_transcript_quadrature"
    assert 0.0 <= result.p_value <= 1.0
    assert result.denominator > 0.0
    assert result.numerator <= result.denominator


def test_repeated_transcript_quadrature_p_value_is_bounded():
    statistics = np.array([1.1, 0.2, -0.4], dtype=np.float64)

    result = repeated_transcript_quadrature_p_value(
        statistics,
        selected_index=0,
        tau=1.0,
        transcript_count=3,
        outer_nodes=25,
        hermite_nodes=21,
    )

    assert isinstance(result, DeterministicPValueResult)
    assert result.method == "repeated_transcript_quadrature"
    assert 0.0 <= result.p_value <= 1.0
    assert result.denominator > 0.0
    assert result.numerator <= result.denominator


def test_quadrature_inference_wrappers_return_gaussian_results():
    statistics = np.array([1.2, 0.1, -0.3], dtype=np.float64)

    single = randomized_transcript_quadrature_inference(
        statistics,
        tau=0.8,
        rng=np.random.default_rng(12),
        outer_nodes=25,
        hermite_nodes=21,
    )
    repeated = repeated_transcript_quadrature_inference(
        statistics,
        tau=0.8,
        transcript_count=3,
        rng=np.random.default_rng(12),
        outer_nodes=21,
        hermite_nodes=17,
    )

    assert isinstance(single, GaussianInferenceResult)
    assert isinstance(repeated, GaussianInferenceResult)
    assert single.method == "randomized_transcript_quadrature"
    assert repeated.method == "repeated_transcript_quadrature"
    assert 0.0 <= single.p_value <= 1.0
    assert 0.0 <= repeated.p_value <= 1.0
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
/opt/homebrew/bin/python3.11 -m pytest tests/test_deterministic_transcripts.py -v
```

Expected: FAIL because `selective_inference_sim.deterministic_transcripts` does not exist.

- [ ] **Step 3: Implement deterministic core**

Create `src/selective_inference_sim/deterministic_transcripts.py` with:

```python
from __future__ import annotations

from dataclasses import dataclass
from math import factorial

import numpy as np
from numpy.polynomial.hermite import hermgauss
from numpy.polynomial.legendre import leggauss
from numpy.typing import NDArray
from scipy import special, stats

from selective_inference_sim.randomized_transcripts import (
    GaussianInferenceResult,
    _validate_statistics,
    select_randomized_transcript,
)
from selective_inference_sim.repeated_transcripts import select_repeated_randomized_transcripts


@dataclass(frozen=True)
class DeterministicPValueResult:
    method: str
    p_value: float
    selected_index: int
    numerator: float
    denominator: float
    outer_nodes: int
    hermite_nodes: int


def _validate_quadrature_inputs(
    statistics: NDArray[np.float64],
    *,
    selected_index: int,
    tau: float,
    outer_nodes: int,
    hermite_nodes: int,
) -> None:
    _validate_statistics(statistics)
    if selected_index < 0 or selected_index >= statistics.shape[0]:
        raise ValueError("selected_index must be inside the statistic vector")
    if tau <= 0.0:
        raise ValueError("tau must be positive")
    if outer_nodes < 5:
        raise ValueError("outer_nodes must be at least 5")
    if hermite_nodes < 5:
        raise ValueError("hermite_nodes must be at least 5")


def _standard_normal_expectation_nodes(node_count: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    nodes, weights = hermgauss(node_count)
    return np.sqrt(2.0) * nodes.astype(np.float64), (weights / np.sqrt(np.pi)).astype(np.float64)


def single_transcript_winner_probabilities(
    statistics: NDArray[np.float64],
    *,
    tau: float,
    hermite_nodes: int = 31,
) -> NDArray[np.float64]:
    _validate_statistics(statistics)
    if tau <= 0.0:
        raise ValueError("tau must be positive")
    if hermite_nodes < 5:
        raise ValueError("hermite_nodes must be at least 5")

    noise_nodes, noise_weights = _standard_normal_expectation_nodes(hermite_nodes)
    p = int(statistics.shape[0])
    probabilities = np.empty(p, dtype=np.float64)
    log_weights = np.log(noise_weights)

    for winner_index in range(p):
        competitors = np.arange(p) != winner_index
        deltas = (statistics[winner_index] - statistics[competitors]) / tau
        log_terms = []
        for node, log_weight in zip(noise_nodes, log_weights, strict=True):
            log_cdf_sum = float(np.sum(special.log_ndtr(node + deltas)))
            log_terms.append(log_weight + log_cdf_sum)
        probabilities[winner_index] = float(np.exp(special.logsumexp(log_terms)))

    total = float(probabilities.sum())
    if total <= 0.0:
        raise RuntimeError("winner probability quadrature underflowed")
    return probabilities / total


def plurality_selection_probability(
    probabilities: NDArray[np.float64],
    *,
    selected_index: int,
    transcript_count: int,
) -> float:
    if probabilities.ndim != 1:
        raise ValueError("probabilities must be one-dimensional")
    if probabilities.shape[0] < 1:
        raise ValueError("probabilities must contain at least one entry")
    if selected_index < 0 or selected_index >= probabilities.shape[0]:
        raise ValueError("selected_index must be inside the probability vector")
    if transcript_count < 1:
        raise ValueError("transcript_count must be at least 1")
    if np.any(probabilities < 0.0):
        raise ValueError("probabilities must be nonnegative")

    probabilities = probabilities / probabilities.sum()
    total_probability = 0.0
    m = int(transcript_count)
    p = int(probabilities.shape[0])

    for selected_count in range(1, m + 1):
        remaining = m - selected_count
        coeff = np.zeros(remaining + 1, dtype=np.float64)
        coeff[0] = 1.0
        for competitor_index in range(p):
            if competitor_index == selected_index:
                continue
            cap = selected_count - 1 if competitor_index < selected_index else selected_count
            max_votes = min(cap, remaining)
            poly = np.array(
                [
                    probabilities[competitor_index] ** votes / factorial(votes)
                    for votes in range(max_votes + 1)
                ],
                dtype=np.float64,
            )
            coeff = np.convolve(coeff, poly)[: remaining + 1]

        term = (
            factorial(m)
            * probabilities[selected_index] ** selected_count
            / factorial(selected_count)
            * coeff[remaining]
        )
        total_probability += float(term)

    return float(np.clip(total_probability, 0.0, 1.0))


def _integrate_standard_normal_weighted(
    lower: float,
    upper: float,
    *,
    node_count: int,
    weight_function,
) -> float:
    if lower >= upper:
        return 0.0
    nodes, weights = leggauss(node_count)
    midpoint = 0.5 * (lower + upper)
    half_width = 0.5 * (upper - lower)
    t_values = midpoint + half_width * nodes
    values = np.array(
        [stats.norm.pdf(t_value) * weight_function(float(t_value)) for t_value in t_values],
        dtype=np.float64,
    )
    return float(half_width * np.dot(weights, values))


def randomized_transcript_quadrature_p_value(
    statistics: NDArray[np.float64],
    *,
    selected_index: int,
    tau: float,
    outer_nodes: int = 41,
    hermite_nodes: int = 31,
    integration_bound: float = 8.0,
) -> DeterministicPValueResult:
    _validate_quadrature_inputs(
        statistics,
        selected_index=selected_index,
        tau=tau,
        outer_nodes=outer_nodes,
        hermite_nodes=hermite_nodes,
    )

    def weight_function(candidate_value: float) -> float:
        candidate = statistics.copy()
        candidate[selected_index] = candidate_value
        probabilities = single_transcript_winner_probabilities(
            candidate,
            tau=tau,
            hermite_nodes=hermite_nodes,
        )
        return float(probabilities[selected_index])

    lower = -float(integration_bound)
    upper = float(integration_bound)
    observed = float(statistics[selected_index])
    denominator = _integrate_standard_normal_weighted(
        lower,
        upper,
        node_count=outer_nodes,
        weight_function=weight_function,
    )
    numerator = _integrate_standard_normal_weighted(
        max(observed, lower),
        upper,
        node_count=outer_nodes,
        weight_function=weight_function,
    )
    p_value = float(np.clip(numerator / denominator, 0.0, 1.0))
    return DeterministicPValueResult(
        method="randomized_transcript_quadrature",
        p_value=p_value,
        selected_index=selected_index,
        numerator=numerator,
        denominator=denominator,
        outer_nodes=outer_nodes,
        hermite_nodes=hermite_nodes,
    )


def repeated_transcript_quadrature_p_value(
    statistics: NDArray[np.float64],
    *,
    selected_index: int,
    tau: float,
    transcript_count: int,
    outer_nodes: int = 31,
    hermite_nodes: int = 25,
    integration_bound: float = 8.0,
) -> DeterministicPValueResult:
    _validate_quadrature_inputs(
        statistics,
        selected_index=selected_index,
        tau=tau,
        outer_nodes=outer_nodes,
        hermite_nodes=hermite_nodes,
    )
    if transcript_count < 1:
        raise ValueError("transcript_count must be at least 1")

    def weight_function(candidate_value: float) -> float:
        candidate = statistics.copy()
        candidate[selected_index] = candidate_value
        probabilities = single_transcript_winner_probabilities(
            candidate,
            tau=tau,
            hermite_nodes=hermite_nodes,
        )
        return plurality_selection_probability(
            probabilities,
            selected_index=selected_index,
            transcript_count=transcript_count,
        )

    lower = -float(integration_bound)
    upper = float(integration_bound)
    observed = float(statistics[selected_index])
    denominator = _integrate_standard_normal_weighted(
        lower,
        upper,
        node_count=outer_nodes,
        weight_function=weight_function,
    )
    numerator = _integrate_standard_normal_weighted(
        max(observed, lower),
        upper,
        node_count=outer_nodes,
        weight_function=weight_function,
    )
    p_value = float(np.clip(numerator / denominator, 0.0, 1.0))
    return DeterministicPValueResult(
        method="repeated_transcript_quadrature",
        p_value=p_value,
        selected_index=selected_index,
        numerator=numerator,
        denominator=denominator,
        outer_nodes=outer_nodes,
        hermite_nodes=hermite_nodes,
    )


def randomized_transcript_quadrature_inference(
    statistics: NDArray[np.float64],
    *,
    tau: float,
    rng: np.random.Generator,
    outer_nodes: int = 41,
    hermite_nodes: int = 31,
) -> GaussianInferenceResult:
    selection = select_randomized_transcript(statistics, tau=tau, rng=rng)
    p_value_result = randomized_transcript_quadrature_p_value(
        statistics,
        selected_index=selection.feature_index,
        tau=tau,
        outer_nodes=outer_nodes,
        hermite_nodes=hermite_nodes,
    )
    return GaussianInferenceResult(
        method="randomized_transcript_quadrature",
        feature_index=selection.feature_index,
        p_value=p_value_result.p_value,
        p=int(statistics.shape[0]),
        tau=float(tau),
    )


def repeated_transcript_quadrature_inference(
    statistics: NDArray[np.float64],
    *,
    tau: float,
    transcript_count: int,
    rng: np.random.Generator,
    outer_nodes: int = 31,
    hermite_nodes: int = 25,
) -> GaussianInferenceResult:
    selection = select_repeated_randomized_transcripts(
        statistics,
        tau=tau,
        transcript_count=transcript_count,
        rng=rng,
    )
    p_value_result = repeated_transcript_quadrature_p_value(
        statistics,
        selected_index=selection.feature_index,
        tau=tau,
        transcript_count=transcript_count,
        outer_nodes=outer_nodes,
        hermite_nodes=hermite_nodes,
    )
    return GaussianInferenceResult(
        method="repeated_transcript_quadrature",
        feature_index=selection.feature_index,
        p_value=p_value_result.p_value,
        p=int(statistics.shape[0]),
        tau=float(tau),
    )
```

- [ ] **Step 4: Run deterministic core tests**

Run:

```bash
/opt/homebrew/bin/python3.11 -m pytest tests/test_deterministic_transcripts.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit Task 1**

Run:

```bash
git add src/selective_inference_sim/deterministic_transcripts.py tests/test_deterministic_transcripts.py
git commit -m "Add deterministic transcript quadrature inference"
```

Expected: commit succeeds.

---

### Task 2: Deterministic Experiment Runners

**Files:**
- Create: `src/selective_inference_sim/deterministic_experiments.py`
- Create: `tests/test_deterministic_experiments.py`

- [ ] **Step 1: Write failing experiment tests**

Create `tests/test_deterministic_experiments.py`:

```python
import pandas as pd

from selective_inference_sim.deterministic_experiments import (
    run_deterministic_transcript_null_experiment,
    run_deterministic_transcript_power_experiment,
)


def test_deterministic_null_experiment_schema_and_methods():
    result = run_deterministic_transcript_null_experiment(
        p_values=(3,),
        tau_values=(0.8,),
        transcript_counts=(3,),
        reps=2,
        alpha=0.05,
        seed=44,
        outer_nodes=15,
        hermite_nodes=11,
    )

    assert isinstance(result, pd.DataFrame)
    assert set(result["method"]) == {
        "naive",
        "sample_split",
        "randomized_transcript_quadrature",
        "repeated_transcript_quadrature",
    }
    assert set(result["experiment"]) == {"deterministic_null"}
    assert result.shape[0] == 8


def test_deterministic_experiments_are_reproducible():
    first = run_deterministic_transcript_null_experiment(
        p_values=(4,),
        tau_values=(1.0,),
        transcript_counts=(3,),
        reps=2,
        alpha=0.05,
        seed=91,
        outer_nodes=15,
        hermite_nodes=11,
    )
    second = run_deterministic_transcript_null_experiment(
        p_values=(4,),
        tau_values=(1.0,),
        transcript_counts=(3,),
        reps=2,
        alpha=0.05,
        seed=91,
        outer_nodes=15,
        hermite_nodes=11,
    )

    pd.testing.assert_frame_equal(first, second)


def test_deterministic_power_experiment_tracks_signal_selection():
    result = run_deterministic_transcript_power_experiment(
        p=5,
        effect_sizes=(0.0, 2.0),
        tau_values=(0.8,),
        transcript_counts=(3,),
        reps=2,
        alpha=0.05,
        seed=12,
        outer_nodes=15,
        hermite_nodes=11,
    )

    assert set(result["experiment"]) == {"deterministic_power"}
    assert set(result["effect_size"]) == {0.0, 2.0}
    assert result["selected_is_signal"].notna().all()
    assert result.shape[0] == 16
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
/opt/homebrew/bin/python3.11 -m pytest tests/test_deterministic_experiments.py -v
```

Expected: FAIL because `selective_inference_sim.deterministic_experiments` does not exist.

- [ ] **Step 3: Implement deterministic experiment runners**

Create `src/selective_inference_sim/deterministic_experiments.py` with:

```python
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from selective_inference_sim.deterministic_transcripts import (
    randomized_transcript_quadrature_inference,
    repeated_transcript_quadrature_inference,
)
from selective_inference_sim.gaussian_stats import draw_gaussian_statistics, make_mean_vector
from selective_inference_sim.randomized_experiments import _draw_split_statistics
from selective_inference_sim.randomized_transcripts import (
    GaussianInferenceResult,
    gaussian_naive_inference,
    gaussian_sample_split_inference,
)


def _row(
    *,
    experiment: str,
    result: GaussianInferenceResult,
    rep: int,
    alpha: float,
    tau: float | None,
    transcript_count: int | None,
    effect_size: float,
    signal_index: int,
) -> dict[str, int | float | str | bool | None]:
    return {
        "experiment": experiment,
        "method": result.method,
        "p": result.p,
        "rep": rep,
        "tau": tau,
        "transcript_count": transcript_count,
        "feature_index": result.feature_index,
        "p_value": result.p_value,
        "rejected": result.p_value <= alpha,
        "effect_size": effect_size,
        "selected_is_signal": result.feature_index == signal_index,
    }


def _append_methods(
    rows: list[dict[str, int | float | str | bool | None]],
    *,
    experiment: str,
    full_statistics: np.ndarray,
    selection_statistics: np.ndarray,
    inference_statistics: np.ndarray,
    tau_values: Sequence[float],
    transcript_counts: Sequence[int],
    rep: int,
    alpha: float,
    effect_size: float,
    signal_index: int,
    seed_rng: np.random.Generator,
    outer_nodes: int,
    hermite_nodes: int,
) -> None:
    rows.append(
        _row(
            experiment=experiment,
            result=gaussian_naive_inference(full_statistics),
            rep=rep,
            alpha=alpha,
            tau=None,
            transcript_count=None,
            effect_size=effect_size,
            signal_index=signal_index,
        )
    )
    rows.append(
        _row(
            experiment=experiment,
            result=gaussian_sample_split_inference(selection_statistics, inference_statistics),
            rep=rep,
            alpha=alpha,
            tau=None,
            transcript_count=None,
            effect_size=effect_size,
            signal_index=signal_index,
        )
    )

    for tau in tau_values:
        single_rng = np.random.default_rng(int(seed_rng.integers(0, np.iinfo(np.int32).max)))
        rows.append(
            _row(
                experiment=experiment,
                result=randomized_transcript_quadrature_inference(
                    full_statistics,
                    tau=tau,
                    rng=single_rng,
                    outer_nodes=outer_nodes,
                    hermite_nodes=hermite_nodes,
                ),
                rep=rep,
                alpha=alpha,
                tau=tau,
                transcript_count=1,
                effect_size=effect_size,
                signal_index=signal_index,
            )
        )

        for transcript_count in transcript_counts:
            repeated_rng = np.random.default_rng(
                int(seed_rng.integers(0, np.iinfo(np.int32).max))
            )
            rows.append(
                _row(
                    experiment=experiment,
                    result=repeated_transcript_quadrature_inference(
                        full_statistics,
                        tau=tau,
                        transcript_count=transcript_count,
                        rng=repeated_rng,
                        outer_nodes=outer_nodes,
                        hermite_nodes=hermite_nodes,
                    ),
                    rep=rep,
                    alpha=alpha,
                    tau=tau,
                    transcript_count=transcript_count,
                    effect_size=effect_size,
                    signal_index=signal_index,
                )
            )


def run_deterministic_transcript_null_experiment(
    *,
    p_values: Sequence[int],
    tau_values: Sequence[float],
    transcript_counts: Sequence[int],
    reps: int,
    alpha: float,
    seed: int,
    exploration_fraction: float = 0.5,
    outer_nodes: int = 31,
    hermite_nodes: int = 25,
) -> pd.DataFrame:
    if reps < 1:
        raise ValueError("reps must be at least 1")

    rows: list[dict[str, int | float | str | bool | None]] = []
    seed_rng = np.random.default_rng(seed)

    for p in p_values:
        means = make_mean_vector(p=p)
        for rep in range(reps):
            full_rng = np.random.default_rng(int(seed_rng.integers(0, np.iinfo(np.int32).max)))
            split_rng = np.random.default_rng(int(seed_rng.integers(0, np.iinfo(np.int32).max)))
            full_statistics = draw_gaussian_statistics(means, rng=full_rng).statistics
            selection_statistics, inference_statistics = _draw_split_statistics(
                means,
                exploration_fraction=exploration_fraction,
                rng=split_rng,
            )
            _append_methods(
                rows,
                experiment="deterministic_null",
                full_statistics=full_statistics,
                selection_statistics=selection_statistics,
                inference_statistics=inference_statistics,
                tau_values=tau_values,
                transcript_counts=transcript_counts,
                rep=rep,
                alpha=alpha,
                effect_size=0.0,
                signal_index=0,
                seed_rng=seed_rng,
                outer_nodes=outer_nodes,
                hermite_nodes=hermite_nodes,
            )

    return pd.DataFrame(rows)


def run_deterministic_transcript_power_experiment(
    *,
    p: int,
    effect_sizes: Sequence[float],
    tau_values: Sequence[float],
    transcript_counts: Sequence[int],
    reps: int,
    alpha: float,
    seed: int,
    signal_index: int = 0,
    exploration_fraction: float = 0.5,
    outer_nodes: int = 31,
    hermite_nodes: int = 25,
) -> pd.DataFrame:
    if reps < 1:
        raise ValueError("reps must be at least 1")

    rows: list[dict[str, int | float | str | bool | None]] = []
    seed_rng = np.random.default_rng(seed)

    for effect_size in effect_sizes:
        means = make_mean_vector(
            p=p,
            nonzero_indices=(signal_index,),
            effect_size=effect_size,
        )
        for rep in range(reps):
            full_rng = np.random.default_rng(int(seed_rng.integers(0, np.iinfo(np.int32).max)))
            split_rng = np.random.default_rng(int(seed_rng.integers(0, np.iinfo(np.int32).max)))
            full_statistics = draw_gaussian_statistics(means, rng=full_rng).statistics
            selection_statistics, inference_statistics = _draw_split_statistics(
                means,
                exploration_fraction=exploration_fraction,
                rng=split_rng,
            )
            _append_methods(
                rows,
                experiment="deterministic_power",
                full_statistics=full_statistics,
                selection_statistics=selection_statistics,
                inference_statistics=inference_statistics,
                tau_values=tau_values,
                transcript_counts=transcript_counts,
                rep=rep,
                alpha=alpha,
                effect_size=effect_size,
                signal_index=signal_index,
                seed_rng=seed_rng,
                outer_nodes=outer_nodes,
                hermite_nodes=hermite_nodes,
            )

    return pd.DataFrame(rows)
```

- [ ] **Step 4: Run deterministic experiment tests**

Run:

```bash
/opt/homebrew/bin/python3.11 -m pytest tests/test_deterministic_experiments.py -v
```

Expected: PASS.

- [ ] **Step 5: Run full test suite**

Run:

```bash
/opt/homebrew/bin/python3.11 -m pytest -q
```

Expected: PASS.

- [ ] **Step 6: Commit Task 2**

Run:

```bash
git add src/selective_inference_sim/deterministic_experiments.py tests/test_deterministic_experiments.py
git commit -m "Add deterministic transcript experiment runners"
```

Expected: commit succeeds.

---

### Task 3: Script, Theory Note, And First Run

**Files:**
- Create: `scripts/run_deterministic_transcript_simulation.py`
- Create: `docs/theory/deterministic_randomized_transcript_theorem.md`
- Modify: `docs/results/findings_so_far.md`

- [ ] **Step 1: Create deterministic script**

Create `scripts/run_deterministic_transcript_simulation.py`:

```python
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

os.environ.setdefault("MPLCONFIGDIR", ".matplotlib-cache")
os.environ.setdefault("XDG_CACHE_HOME", ".cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from selective_inference_sim.deterministic_experiments import (
    run_deterministic_transcript_null_experiment,
    run_deterministic_transcript_power_experiment,
)
from selective_inference_sim.summaries import summarize_rejection_rates


def _method_label(results: pd.DataFrame) -> pd.DataFrame:
    formatted = results.copy()

    def label(row: pd.Series) -> str:
        if row["method"] == "randomized_transcript_quadrature":
            return f"quadrature_single_tau_{row['tau']}"
        if row["method"] == "repeated_transcript_quadrature":
            return f"quadrature_repeated_tau_{row['tau']}_m_{int(row['transcript_count'])}"
        return str(row["method"])

    formatted["method"] = formatted.apply(label, axis=1)
    return formatted


def _plot_rate(
    summary: pd.DataFrame,
    *,
    x_column: str,
    y_column: str,
    output_path: Path,
    ylabel: str,
    title: str,
) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for method, group in summary.groupby("method"):
        group = group.sort_values(x_column)
        ci_low_column = f"{y_column}_ci_low"
        ci_high_column = f"{y_column}_ci_high"
        yerr = [
            group[y_column] - group[ci_low_column],
            group[ci_high_column] - group[y_column],
        ]
        ax.errorbar(
            group[x_column],
            group[y_column],
            yerr=yerr,
            marker="o",
            capsize=3,
            label=method,
        )
    ax.axhline(0.05, color="black", linestyle="--", linewidth=1, label="nominal 0.05")
    ax.set_xlabel(x_column)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20260527)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--outer-nodes", type=int, default=31)
    parser.add_argument("--hermite-nodes", type=int, default=25)
    args = parser.parse_args()

    tables_dir = Path("outputs/tables")
    figures_dir = Path("outputs/figures")
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    tau_values = (0.5, 1.0)
    transcript_counts = (3, 5)

    null_results = run_deterministic_transcript_null_experiment(
        p_values=(10, 25, 50),
        tau_values=tau_values,
        transcript_counts=transcript_counts,
        reps=args.reps,
        alpha=args.alpha,
        seed=args.seed,
        outer_nodes=args.outer_nodes,
        hermite_nodes=args.hermite_nodes,
    )
    null_results.to_csv(tables_dir / "deterministic_transcript_null.csv", index=False)

    null_summary = summarize_rejection_rates(
        _method_label(null_results),
        group_columns=("method", "p"),
        rate_column="type1_error",
    )
    null_summary.to_csv(tables_dir / "deterministic_transcript_null_summary.csv", index=False)

    power_results = run_deterministic_transcript_power_experiment(
        p=50,
        effect_sizes=(0.0, 2.0, 3.0, 4.0),
        tau_values=tau_values,
        transcript_counts=transcript_counts,
        reps=args.reps,
        alpha=args.alpha,
        seed=args.seed + 1,
        outer_nodes=args.outer_nodes,
        hermite_nodes=args.hermite_nodes,
    )
    power_results.to_csv(tables_dir / "deterministic_transcript_power.csv", index=False)

    power_summary = summarize_rejection_rates(
        _method_label(power_results),
        group_columns=("method", "effect_size"),
        rate_column="power",
    )
    power_summary.to_csv(tables_dir / "deterministic_transcript_power_summary.csv", index=False)

    _plot_rate(
        null_summary,
        x_column="p",
        y_column="type1_error",
        output_path=figures_dir / "deterministic_transcript_type1_by_p.png",
        ylabel="Empirical Type I error",
        title="Deterministic transcript Type I error",
    )
    _plot_rate(
        power_summary,
        x_column="effect_size",
        y_column="power",
        output_path=figures_dir / "deterministic_transcript_power_by_effect.png",
        ylabel="Empirical rejection rate",
        title="Deterministic transcript power",
    )


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Add theorem note**

Create `docs/theory/deterministic_randomized_transcript_theorem.md` with the deterministic density:

```markdown
# Deterministic Randomized Transcript Selective Inference

The corrected p-value for both the one-transcript and repeated-transcript methods has the form

\[
p_j =
\frac{\int_{z_j^{obs}}^\infty \phi(t)w_j(t;z_{-j})\,dt}
{\int_{-\infty}^{\infty}\phi(t)w_j(t;z_{-j})\,dt}.
\]

Here \(w_j(t;z_{-j})\) is the probability, over transcript randomization only, that the selection rule returns coordinate \(j\) when \(Z_j=t\) and \(Z_{-j}\) is held fixed.

For a single transcript, \(w_j\) is the randomized argmax probability. For repeated transcripts, \(w_j\) is the plurality-selection probability induced by multinomial winner counts across transcript replicates.

If these integrals are computed exactly, the resulting p-value is uniform under the selected null conditional on \(Z_{-j}\) and the selected coordinate. The implementation approximates the integrals by deterministic quadrature, not Monte Carlo sampling.
```

- [ ] **Step 3: Run smoke script**

Run:

```bash
/opt/homebrew/bin/python3.11 scripts/run_deterministic_transcript_simulation.py --reps 3 --seed 20260527 --outer-nodes 15 --hermite-nodes 11
```

Expected: command exits 0 and writes deterministic transcript CSVs and figures.

- [ ] **Step 4: Run first deterministic simulation**

Run:

```bash
/opt/homebrew/bin/python3.11 scripts/run_deterministic_transcript_simulation.py --reps 50 --seed 20260527 --outer-nodes 25 --hermite-nodes 21
```

Expected: command exits 0 and writes:

```text
outputs/tables/deterministic_transcript_null_summary.csv
outputs/tables/deterministic_transcript_power_summary.csv
```

- [ ] **Step 5: Inspect tables**

Run:

```bash
/opt/homebrew/bin/python3.11 - <<'PY'
import pandas as pd

for path in [
    "outputs/tables/deterministic_transcript_null_summary.csv",
    "outputs/tables/deterministic_transcript_power_summary.csv",
]:
    print(f"\n{path}")
    print(pd.read_csv(path).to_string(index=False))
PY
```

Expected: tables include deterministic single and repeated quadrature methods.

- [ ] **Step 6: Update findings**

Modify `docs/results/findings_so_far.md` with a section titled `Deterministic 2B/3B First Results`. Include setup, command, headline Type I error at `p=50`, headline power at effects `3.0` and `4.0`, and a caveat that this is a first deterministic quadrature run.

- [ ] **Step 7: Commit Task 3**

Run:

```bash
git add scripts/run_deterministic_transcript_simulation.py docs/theory/deterministic_randomized_transcript_theorem.md docs/results/findings_so_far.md
git commit -m "Add deterministic transcript simulation results"
```

Expected: commit succeeds.

---

### Task 4: Final Verification And Push

**Files:**
- No new files.

- [ ] **Step 1: Run full tests**

Run:

```bash
/opt/homebrew/bin/python3.11 -m pytest -q
```

Expected: PASS.

- [ ] **Step 2: Check branch state**

Run:

```bash
git status --short --branch
```

Expected: clean branch except ignored generated output files.

- [ ] **Step 3: Push branch**

Run:

```bash
git push -u origin codex/deterministic-transcript-quadrature
```

Expected: branch is pushed to GitHub.

---

## Self-Review Checklist

- 2B and 3B p-values use deterministic quadrature, not accepted Monte Carlo draws.
- 3B computes plurality probability using a multinomial count dynamic program.
- Tests cover symmetry, tie-breaking, p-value bounds, and experiment schemas.
- The deterministic script writes generated outputs only under ignored `outputs/` paths.
- Findings clearly label first deterministic results as preliminary.

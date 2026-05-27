# Randomized Transcript Inference Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and test the option 2 simulation: a one-transcript randomized selector with a conditional Monte Carlo selective p-value.

**Architecture:** Add a Gaussian-statistic simulation layer beside the existing Pearson-data baseline. Keep the randomized transcript logic in its own module, then expose experiment runners and a script that writes reproducible tables and figures. The first correction conditions on the selected index and the observed non-selected statistics, then estimates the selected null tail by conditional Monte Carlo.

**Tech Stack:** Python 3.11, NumPy, SciPy, pandas, matplotlib, pytest, existing `src/selective_inference_sim` package.

---

## File Structure

- Create `src/selective_inference_sim/gaussian_stats.py`
  - Builds mean vectors and draws independent Gaussian z-statistics.
  - Computes one-sided Gaussian p-values.
- Create `tests/test_gaussian_stats.py`
  - Tests validation, deterministic draws, and p-value behavior.
- Create `src/selective_inference_sim/randomized_transcripts.py`
  - Selects hypotheses from noisy transcript statistics.
  - Computes conditional Monte Carlo p-values for the selected hypothesis.
  - Provides naive, sample-split proxy, and randomized-transcript inference routines for Gaussian statistics.
- Create `tests/test_randomized_transcripts.py`
  - Tests deterministic selection, p-value bounds, validation errors, and null-calibration smoke behavior.
- Create `src/selective_inference_sim/randomized_experiments.py`
  - Runs null and sparse-alternative experiments comparing `naive`, `sample_split`, and `randomized_transcript`.
- Create `tests/test_randomized_experiments.py`
  - Tests schema, deterministic output, and method coverage.
- Create `scripts/run_randomized_transcript_simulation.py`
  - CLI entry point that writes ignored output CSVs and figures under `outputs/`.
- Create `docs/theory/randomized_transcript_theorem.md`
  - Theorem sketch for conditional validity.
- Modify `docs/results/findings_so_far.md`
  - Add a short section once first randomized-transcript results exist.

---

### Task 1: Gaussian Statistic Utilities

**Files:**
- Create: `src/selective_inference_sim/gaussian_stats.py`
- Create: `tests/test_gaussian_stats.py`

- [ ] **Step 1: Write failing tests for Gaussian statistic helpers**

Create `tests/test_gaussian_stats.py`:

```python
import numpy as np
import pytest
from scipy import stats

from selective_inference_sim.gaussian_stats import (
    GaussianStatisticSample,
    draw_gaussian_statistics,
    make_mean_vector,
    one_sided_gaussian_p_value,
)


def test_make_mean_vector_places_sparse_signal():
    means = make_mean_vector(p=5, nonzero_indices=(0, 3), effect_size=0.4)

    np.testing.assert_allclose(means, np.array([0.4, 0.0, 0.0, 0.4, 0.0]))


def test_make_mean_vector_rejects_invalid_inputs():
    with pytest.raises(ValueError, match="p must be at least 1"):
        make_mean_vector(p=0)

    with pytest.raises(ValueError, match="outside 0..2"):
        make_mean_vector(p=3, nonzero_indices=(3,), effect_size=0.2)


def test_draw_gaussian_statistics_is_deterministic_with_seed():
    means = make_mean_vector(p=3, nonzero_indices=(1,), effect_size=0.5)

    first = draw_gaussian_statistics(means, rng=np.random.default_rng(123))
    second = draw_gaussian_statistics(means, rng=np.random.default_rng(123))

    assert isinstance(first, GaussianStatisticSample)
    np.testing.assert_allclose(first.statistics, second.statistics)
    np.testing.assert_allclose(first.means, means)
    assert first.statistics.shape == (3,)


def test_one_sided_gaussian_p_value_matches_scipy_survival_function():
    assert one_sided_gaussian_p_value(0.0) == pytest.approx(0.5)
    assert one_sided_gaussian_p_value(1.25) == pytest.approx(float(stats.norm.sf(1.25)))
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
/opt/homebrew/bin/python3.11 -m pytest tests/test_gaussian_stats.py -v
```

Expected: FAIL because `selective_inference_sim.gaussian_stats` does not exist.

- [ ] **Step 3: Implement Gaussian statistic helpers**

Create `src/selective_inference_sim/gaussian_stats.py`:

```python
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import stats


@dataclass(frozen=True)
class GaussianStatisticSample:
    statistics: NDArray[np.float64]
    means: NDArray[np.float64]


def make_mean_vector(
    *,
    p: int,
    nonzero_indices: Iterable[int] = (),
    effect_size: float = 0.0,
) -> NDArray[np.float64]:
    if p < 1:
        raise ValueError("p must be at least 1")

    means = np.zeros(p, dtype=np.float64)
    for index in nonzero_indices:
        if index < 0 or index >= p:
            raise ValueError(f"nonzero index {index} is outside 0..{p - 1}")
        means[index] = effect_size
    return means


def draw_gaussian_statistics(
    means: NDArray[np.float64],
    *,
    rng: np.random.Generator,
) -> GaussianStatisticSample:
    if means.ndim != 1:
        raise ValueError("means must be one-dimensional")
    if means.shape[0] < 1:
        raise ValueError("means must contain at least one entry")

    statistics = rng.normal(loc=means, scale=1.0, size=means.shape[0])
    return GaussianStatisticSample(
        statistics=statistics.astype(np.float64),
        means=means.astype(np.float64, copy=True),
    )


def one_sided_gaussian_p_value(statistic: float) -> float:
    return float(stats.norm.sf(statistic))
```

- [ ] **Step 4: Run Gaussian helper tests**

Run:

```bash
/opt/homebrew/bin/python3.11 -m pytest tests/test_gaussian_stats.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit Gaussian helper layer**

Run:

```bash
git add src/selective_inference_sim/gaussian_stats.py tests/test_gaussian_stats.py
git commit -m "Add Gaussian statistic simulation helpers"
```

Expected: commit succeeds.

---

### Task 2: Randomized Transcript Selection And Conditional P-Values

**Files:**
- Create: `src/selective_inference_sim/randomized_transcripts.py`
- Create: `tests/test_randomized_transcripts.py`

- [ ] **Step 1: Write failing tests for randomized transcript selection and p-values**

Create `tests/test_randomized_transcripts.py`:

```python
import numpy as np
import pytest

from selective_inference_sim.randomized_transcripts import (
    ConditionalPValueResult,
    GaussianInferenceResult,
    conditional_selective_p_value,
    gaussian_naive_inference,
    gaussian_sample_split_inference,
    randomized_transcript_inference,
    select_randomized_transcript,
)


def test_select_randomized_transcript_is_deterministic_with_seed():
    statistics = np.array([0.1, 0.4, -0.2], dtype=np.float64)

    first = select_randomized_transcript(statistics, tau=0.5, rng=np.random.default_rng(11))
    second = select_randomized_transcript(statistics, tau=0.5, rng=np.random.default_rng(11))

    assert first.feature_index == second.feature_index
    np.testing.assert_allclose(first.transcript, second.transcript)
    np.testing.assert_allclose(first.noise, second.noise)
    assert 0 <= first.feature_index < 3
    assert first.transcript.shape == (3,)
    assert first.noise.shape == (3,)


def test_select_randomized_transcript_rejects_invalid_tau():
    statistics = np.array([0.1, 0.4], dtype=np.float64)

    with pytest.raises(ValueError, match="tau must be positive"):
        select_randomized_transcript(statistics, tau=0.0, rng=np.random.default_rng(1))


def test_conditional_selective_p_value_is_bounded_and_deterministic():
    statistics = np.array([1.4, 0.2, -0.1], dtype=np.float64)

    first = conditional_selective_p_value(
        statistics,
        selected_index=0,
        tau=0.8,
        rng=np.random.default_rng(101),
        target_acceptances=80,
        batch_size=500,
        max_draws=10_000,
    )
    second = conditional_selective_p_value(
        statistics,
        selected_index=0,
        tau=0.8,
        rng=np.random.default_rng(101),
        target_acceptances=80,
        batch_size=500,
        max_draws=10_000,
    )

    assert isinstance(first, ConditionalPValueResult)
    assert first == second
    assert 0.0 <= first.p_value <= 1.0
    assert first.accepted_draws >= 80
    assert first.total_draws >= first.accepted_draws


def test_conditional_selective_p_value_rejects_bad_selected_index():
    statistics = np.array([1.0, 0.0], dtype=np.float64)

    with pytest.raises(ValueError, match="selected_index must be inside"):
        conditional_selective_p_value(
            statistics,
            selected_index=2,
            tau=0.5,
            rng=np.random.default_rng(4),
        )


def test_gaussian_inference_methods_return_valid_results():
    statistics = np.array([1.2, 0.1, -0.3], dtype=np.float64)
    selection_statistics = np.array([0.2, 1.0, -0.1], dtype=np.float64)
    inference_statistics = np.array([0.4, 1.1, -0.6], dtype=np.float64)

    naive = gaussian_naive_inference(statistics)
    split = gaussian_sample_split_inference(selection_statistics, inference_statistics)
    randomized = randomized_transcript_inference(
        statistics,
        tau=0.8,
        rng=np.random.default_rng(12),
        target_acceptances=50,
        batch_size=400,
        max_draws=10_000,
    )

    assert isinstance(naive, GaussianInferenceResult)
    assert naive.method == "naive"
    assert split.method == "sample_split"
    assert randomized.method == "randomized_transcript"
    assert 0.0 <= naive.p_value <= 1.0
    assert 0.0 <= split.p_value <= 1.0
    assert 0.0 <= randomized.p_value <= 1.0
    assert randomized.mc_accepted is not None
    assert randomized.mc_total is not None
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
/opt/homebrew/bin/python3.11 -m pytest tests/test_randomized_transcripts.py -v
```

Expected: FAIL because `selective_inference_sim.randomized_transcripts` does not exist.

- [ ] **Step 3: Implement randomized transcript selection and inference**

Create `src/selective_inference_sim/randomized_transcripts.py`:

```python
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from selective_inference_sim.gaussian_stats import one_sided_gaussian_p_value


@dataclass(frozen=True)
class RandomizedSelectionResult:
    feature_index: int
    transcript: NDArray[np.float64]
    noise: NDArray[np.float64]
    tau: float


@dataclass(frozen=True)
class ConditionalPValueResult:
    p_value: float
    selected_index: int
    accepted_draws: int
    total_draws: int


@dataclass(frozen=True)
class GaussianInferenceResult:
    method: str
    feature_index: int
    p_value: float
    p: int
    tau: float | None = None
    mc_accepted: int | None = None
    mc_total: int | None = None


def _validate_statistics(statistics: NDArray[np.float64], *, name: str = "statistics") -> None:
    if statistics.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if statistics.shape[0] < 1:
        raise ValueError(f"{name} must contain at least one entry")


def select_randomized_transcript(
    statistics: NDArray[np.float64],
    *,
    tau: float,
    rng: np.random.Generator,
) -> RandomizedSelectionResult:
    _validate_statistics(statistics)
    if tau <= 0.0:
        raise ValueError("tau must be positive")

    noise = rng.normal(loc=0.0, scale=tau, size=statistics.shape[0])
    transcript = statistics + noise
    feature_index = int(np.argmax(transcript))
    return RandomizedSelectionResult(
        feature_index=feature_index,
        transcript=transcript.astype(np.float64),
        noise=noise.astype(np.float64),
        tau=float(tau),
    )


def conditional_selective_p_value(
    statistics: NDArray[np.float64],
    *,
    selected_index: int,
    tau: float,
    rng: np.random.Generator,
    target_acceptances: int = 2_000,
    batch_size: int = 20_000,
    max_draws: int = 2_000_000,
) -> ConditionalPValueResult:
    _validate_statistics(statistics)
    if selected_index < 0 or selected_index >= statistics.shape[0]:
        raise ValueError("selected_index must be inside the statistic vector")
    if tau <= 0.0:
        raise ValueError("tau must be positive")
    if target_acceptances < 1:
        raise ValueError("target_acceptances must be at least 1")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    if max_draws < batch_size:
        raise ValueError("max_draws must be at least batch_size")

    observed = float(statistics[selected_index])
    accepted: list[NDArray[np.float64]] = []
    accepted_count = 0
    total_draws = 0

    while accepted_count < target_acceptances and total_draws < max_draws:
        current_batch = min(batch_size, max_draws - total_draws)
        candidate_selected_stats = rng.normal(loc=0.0, scale=1.0, size=current_batch)
        noise = rng.normal(loc=0.0, scale=tau, size=(current_batch, statistics.shape[0]))
        transcripts = statistics[None, :] + noise
        transcripts[:, selected_index] = candidate_selected_stats + noise[:, selected_index]
        winners = np.argmax(transcripts, axis=1)
        accepted_batch = candidate_selected_stats[winners == selected_index]

        if accepted_batch.size:
            accepted.append(accepted_batch.astype(np.float64))
            accepted_count += int(accepted_batch.size)
        total_draws += current_batch

    if accepted_count == 0:
        raise RuntimeError("no accepted conditional draws; increase max_draws or tau")

    accepted_values = np.concatenate(accepted)
    tail_count = int(np.sum(accepted_values >= observed))
    p_value = (tail_count + 1.0) / (accepted_values.shape[0] + 1.0)
    return ConditionalPValueResult(
        p_value=float(p_value),
        selected_index=selected_index,
        accepted_draws=int(accepted_values.shape[0]),
        total_draws=int(total_draws),
    )


def gaussian_naive_inference(statistics: NDArray[np.float64]) -> GaussianInferenceResult:
    _validate_statistics(statistics)
    feature_index = int(np.argmax(statistics))
    return GaussianInferenceResult(
        method="naive",
        feature_index=feature_index,
        p_value=one_sided_gaussian_p_value(float(statistics[feature_index])),
        p=int(statistics.shape[0]),
    )


def gaussian_sample_split_inference(
    selection_statistics: NDArray[np.float64],
    inference_statistics: NDArray[np.float64],
) -> GaussianInferenceResult:
    _validate_statistics(selection_statistics, name="selection_statistics")
    _validate_statistics(inference_statistics, name="inference_statistics")
    if selection_statistics.shape != inference_statistics.shape:
        raise ValueError("selection_statistics and inference_statistics must have the same shape")

    feature_index = int(np.argmax(selection_statistics))
    return GaussianInferenceResult(
        method="sample_split",
        feature_index=feature_index,
        p_value=one_sided_gaussian_p_value(float(inference_statistics[feature_index])),
        p=int(selection_statistics.shape[0]),
    )


def randomized_transcript_inference(
    statistics: NDArray[np.float64],
    *,
    tau: float,
    rng: np.random.Generator,
    target_acceptances: int = 2_000,
    batch_size: int = 20_000,
    max_draws: int = 2_000_000,
) -> GaussianInferenceResult:
    selection = select_randomized_transcript(statistics, tau=tau, rng=rng)
    p_value_result = conditional_selective_p_value(
        statistics,
        selected_index=selection.feature_index,
        tau=tau,
        rng=rng,
        target_acceptances=target_acceptances,
        batch_size=batch_size,
        max_draws=max_draws,
    )
    return GaussianInferenceResult(
        method="randomized_transcript",
        feature_index=selection.feature_index,
        p_value=p_value_result.p_value,
        p=int(statistics.shape[0]),
        tau=float(tau),
        mc_accepted=p_value_result.accepted_draws,
        mc_total=p_value_result.total_draws,
    )
```

- [ ] **Step 4: Run randomized transcript tests**

Run:

```bash
/opt/homebrew/bin/python3.11 -m pytest tests/test_randomized_transcripts.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit randomized transcript core**

Run:

```bash
git add src/selective_inference_sim/randomized_transcripts.py tests/test_randomized_transcripts.py
git commit -m "Add randomized transcript selective p-values"
```

Expected: commit succeeds.

---

### Task 3: Randomized Transcript Experiment Runners

**Files:**
- Create: `src/selective_inference_sim/randomized_experiments.py`
- Create: `tests/test_randomized_experiments.py`

- [ ] **Step 1: Write failing experiment tests**

Create `tests/test_randomized_experiments.py`:

```python
import pandas as pd

from selective_inference_sim.randomized_experiments import (
    run_randomized_transcript_null_experiment,
    run_randomized_transcript_power_experiment,
)


def test_randomized_transcript_null_experiment_schema_and_methods():
    result = run_randomized_transcript_null_experiment(
        p_values=(3,),
        tau_values=(0.8,),
        reps=2,
        alpha=0.05,
        seed=44,
        target_acceptances=30,
        batch_size=300,
        max_draws=10_000,
    )

    assert isinstance(result, pd.DataFrame)
    assert set(result["method"]) == {"naive", "sample_split", "randomized_transcript"}
    assert set(result["experiment"]) == {"randomized_null"}
    assert set(result["p"]) == {3}
    assert result.shape[0] == 6
    assert set(result.columns) == {
        "experiment",
        "method",
        "p",
        "rep",
        "tau",
        "feature_index",
        "p_value",
        "rejected",
        "effect_size",
        "selected_is_signal",
        "mc_accepted",
        "mc_total",
    }


def test_randomized_transcript_experiments_are_deterministic():
    first = run_randomized_transcript_null_experiment(
        p_values=(4,),
        tau_values=(1.0,),
        reps=2,
        alpha=0.05,
        seed=91,
        target_acceptances=25,
        batch_size=250,
        max_draws=10_000,
    )
    second = run_randomized_transcript_null_experiment(
        p_values=(4,),
        tau_values=(1.0,),
        reps=2,
        alpha=0.05,
        seed=91,
        target_acceptances=25,
        batch_size=250,
        max_draws=10_000,
    )

    pd.testing.assert_frame_equal(first, second)


def test_randomized_transcript_power_experiment_tracks_signal_selection():
    result = run_randomized_transcript_power_experiment(
        p=5,
        effect_sizes=(0.0, 0.5),
        tau_values=(0.8,),
        reps=2,
        alpha=0.05,
        seed=12,
        target_acceptances=25,
        batch_size=250,
        max_draws=10_000,
    )

    assert set(result["experiment"]) == {"randomized_power"}
    assert set(result["effect_size"]) == {0.0, 0.5}
    assert result["selected_is_signal"].notna().all()
    assert result.shape[0] == 12
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
/opt/homebrew/bin/python3.11 -m pytest tests/test_randomized_experiments.py -v
```

Expected: FAIL because `selective_inference_sim.randomized_experiments` does not exist.

- [ ] **Step 3: Implement randomized experiment runners**

Create `src/selective_inference_sim/randomized_experiments.py`:

```python
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from selective_inference_sim.gaussian_stats import draw_gaussian_statistics, make_mean_vector
from selective_inference_sim.randomized_transcripts import (
    GaussianInferenceResult,
    gaussian_naive_inference,
    gaussian_sample_split_inference,
    randomized_transcript_inference,
)


def _row(
    *,
    experiment: str,
    result: GaussianInferenceResult,
    rep: int,
    alpha: float,
    tau: float | None,
    effect_size: float,
    signal_index: int,
) -> dict[str, int | float | str | bool | None]:
    return {
        "experiment": experiment,
        "method": result.method,
        "p": result.p,
        "rep": rep,
        "tau": tau,
        "feature_index": result.feature_index,
        "p_value": result.p_value,
        "rejected": result.p_value <= alpha,
        "effect_size": effect_size,
        "selected_is_signal": result.feature_index == signal_index,
        "mc_accepted": result.mc_accepted,
        "mc_total": result.mc_total,
    }


def _draw_split_statistics(
    means: np.ndarray,
    *,
    exploration_fraction: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    if exploration_fraction <= 0.0 or exploration_fraction >= 1.0:
        raise ValueError("exploration_fraction must be between 0 and 1")

    selection_means = means * np.sqrt(exploration_fraction)
    inference_means = means * np.sqrt(1.0 - exploration_fraction)
    selection = draw_gaussian_statistics(selection_means, rng=rng).statistics
    inference = draw_gaussian_statistics(inference_means, rng=rng).statistics
    return selection, inference


def run_randomized_transcript_null_experiment(
    *,
    p_values: Sequence[int],
    tau_values: Sequence[float],
    reps: int,
    alpha: float,
    seed: int,
    exploration_fraction: float = 0.5,
    target_acceptances: int = 2_000,
    batch_size: int = 20_000,
    max_draws: int = 2_000_000,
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

            rows.append(
                _row(
                    experiment="randomized_null",
                    result=gaussian_naive_inference(full_statistics),
                    rep=rep,
                    alpha=alpha,
                    tau=None,
                    effect_size=0.0,
                    signal_index=0,
                )
            )
            rows.append(
                _row(
                    experiment="randomized_null",
                    result=gaussian_sample_split_inference(selection_statistics, inference_statistics),
                    rep=rep,
                    alpha=alpha,
                    tau=None,
                    effect_size=0.0,
                    signal_index=0,
                )
            )

            for tau in tau_values:
                rt_rng = np.random.default_rng(int(seed_rng.integers(0, np.iinfo(np.int32).max)))
                rows.append(
                    _row(
                        experiment="randomized_null",
                        result=randomized_transcript_inference(
                            full_statistics,
                            tau=tau,
                            rng=rt_rng,
                            target_acceptances=target_acceptances,
                            batch_size=batch_size,
                            max_draws=max_draws,
                        ),
                        rep=rep,
                        alpha=alpha,
                        tau=tau,
                        effect_size=0.0,
                        signal_index=0,
                    )
                )

    return pd.DataFrame(rows)


def run_randomized_transcript_power_experiment(
    *,
    p: int,
    effect_sizes: Sequence[float],
    tau_values: Sequence[float],
    reps: int,
    alpha: float,
    seed: int,
    signal_index: int = 0,
    exploration_fraction: float = 0.5,
    target_acceptances: int = 2_000,
    batch_size: int = 20_000,
    max_draws: int = 2_000_000,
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

            rows.append(
                _row(
                    experiment="randomized_power",
                    result=gaussian_naive_inference(full_statistics),
                    rep=rep,
                    alpha=alpha,
                    tau=None,
                    effect_size=effect_size,
                    signal_index=signal_index,
                )
            )
            rows.append(
                _row(
                    experiment="randomized_power",
                    result=gaussian_sample_split_inference(selection_statistics, inference_statistics),
                    rep=rep,
                    alpha=alpha,
                    tau=None,
                    effect_size=effect_size,
                    signal_index=signal_index,
                )
            )

            for tau in tau_values:
                rt_rng = np.random.default_rng(int(seed_rng.integers(0, np.iinfo(np.int32).max)))
                rows.append(
                    _row(
                        experiment="randomized_power",
                        result=randomized_transcript_inference(
                            full_statistics,
                            tau=tau,
                            rng=rt_rng,
                            target_acceptances=target_acceptances,
                            batch_size=batch_size,
                            max_draws=max_draws,
                        ),
                        rep=rep,
                        alpha=alpha,
                        tau=tau,
                        effect_size=effect_size,
                        signal_index=signal_index,
                    )
                )

    return pd.DataFrame(rows)
```

- [ ] **Step 4: Run randomized experiment tests**

Run:

```bash
/opt/homebrew/bin/python3.11 -m pytest tests/test_randomized_experiments.py -v
```

Expected: PASS.

- [ ] **Step 5: Run the full test suite**

Run:

```bash
/opt/homebrew/bin/python3.11 -m pytest -q
```

Expected: PASS.

- [ ] **Step 6: Commit experiment runner layer**

Run:

```bash
git add src/selective_inference_sim/randomized_experiments.py tests/test_randomized_experiments.py
git commit -m "Add randomized transcript experiment runners"
```

Expected: commit succeeds.

---

### Task 4: Simulation Script And Outputs

**Files:**
- Create: `scripts/run_randomized_transcript_simulation.py`

- [ ] **Step 1: Create the randomized transcript simulation script**

Create `scripts/run_randomized_transcript_simulation.py`:

```python
from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", ".matplotlib-cache")
os.environ.setdefault("XDG_CACHE_HOME", ".cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from selective_inference_sim.randomized_experiments import (
    run_randomized_transcript_null_experiment,
    run_randomized_transcript_power_experiment,
)
from selective_inference_sim.summaries import summarize_rejection_rates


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
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def _format_tau_label(results: pd.DataFrame) -> pd.DataFrame:
    formatted = results.copy()
    formatted["method"] = formatted.apply(
        lambda row: f"{row['method']}_tau_{row['tau']}"
        if row["method"] == "randomized_transcript"
        else row["method"],
        axis=1,
    )
    return formatted


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20260526)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--target-acceptances", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=10000)
    parser.add_argument("--max-draws", type=int, default=1000000)
    args = parser.parse_args()

    tables_dir = Path("outputs/tables")
    figures_dir = Path("outputs/figures")
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    tau_values = (0.5, 1.0, 2.0)

    null_results = run_randomized_transcript_null_experiment(
        p_values=(5, 10, 25, 50),
        tau_values=tau_values,
        reps=args.reps,
        alpha=args.alpha,
        seed=args.seed,
        target_acceptances=args.target_acceptances,
        batch_size=args.batch_size,
        max_draws=args.max_draws,
    )
    null_results.to_csv(tables_dir / "randomized_transcript_null.csv", index=False)

    null_summary = summarize_rejection_rates(
        _format_tau_label(null_results),
        group_columns=("method", "p"),
        rate_column="type1_error",
    )
    null_summary.to_csv(tables_dir / "randomized_transcript_null_summary.csv", index=False)

    power_results = run_randomized_transcript_power_experiment(
        p=50,
        effect_sizes=(0.0, 0.25, 0.5, 0.75, 1.0),
        tau_values=tau_values,
        reps=args.reps,
        alpha=args.alpha,
        seed=args.seed + 1,
        target_acceptances=args.target_acceptances,
        batch_size=args.batch_size,
        max_draws=args.max_draws,
    )
    power_results.to_csv(tables_dir / "randomized_transcript_power.csv", index=False)

    power_summary = summarize_rejection_rates(
        _format_tau_label(power_results),
        group_columns=("method", "effect_size"),
        rate_column="power",
    )
    power_summary.to_csv(tables_dir / "randomized_transcript_power_summary.csv", index=False)

    _plot_rate(
        null_summary,
        x_column="p",
        y_column="type1_error",
        output_path=figures_dir / "randomized_transcript_type1_by_p.png",
        ylabel="Empirical Type I error",
        title="Randomized transcript Type I error",
    )
    _plot_rate(
        power_summary,
        x_column="effect_size",
        y_column="power",
        output_path=figures_dir / "randomized_transcript_power_by_effect.png",
        ylabel="Empirical rejection rate",
        title="Randomized transcript power",
    )


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run a smoke simulation**

Run:

```bash
/opt/homebrew/bin/python3.11 scripts/run_randomized_transcript_simulation.py --reps 5 --seed 20260526 --target-acceptances 50 --batch-size 500 --max-draws 20000
```

Expected: command exits 0 and creates:

```text
outputs/tables/randomized_transcript_null.csv
outputs/tables/randomized_transcript_null_summary.csv
outputs/tables/randomized_transcript_power.csv
outputs/tables/randomized_transcript_power_summary.csv
outputs/figures/randomized_transcript_type1_by_p.png
outputs/figures/randomized_transcript_power_by_effect.png
```

- [ ] **Step 3: Commit the script**

Run:

```bash
git add scripts/run_randomized_transcript_simulation.py
git commit -m "Add randomized transcript simulation script"
```

Expected: commit succeeds. Do not commit `outputs/` files because they are ignored generated artifacts.

---

### Task 5: Theory Note

**Files:**
- Create: `docs/theory/randomized_transcript_theorem.md`

- [ ] **Step 1: Write the theorem note**

Create `docs/theory/randomized_transcript_theorem.md`:

```markdown
# Randomized Transcript Conditional Validity

## Setup

Let \(Z = (Z_1,\ldots,Z_p)\) be independent Gaussian test statistics. To test the selected hypothesis \(H_j: \mu_j = 0\), condition on the observed non-selected statistics \(Z_{-j}=z_{-j}\).

The AI-facing transcript is randomized:

\[
R_k = Z_k + \eta_k,\qquad \eta_k \sim N(0,\tau^2),
\]

with transcript noise independent of \(Z\). The randomized selector chooses

\[
\widehat j = \arg\max_k R_k.
\]

## Conditional Null Law

For a candidate value \(t\) of the selected statistic, define

\[
w_j(t; z_{-j}) =
\Pr_\eta\{t+\eta_j \ge z_k+\eta_k\ \text{for all } k\ne j\}.
\]

Under \(H_j\), conditional on \(Z_{-j}=z_{-j}\) and \(\widehat j=j\), the density of \(Z_j\) is proportional to

\[
\phi(t) w_j(t; z_{-j}),
\]

where \(\phi\) is the standard normal density.

The one-sided selective p-value is therefore

\[
p_{\mathrm{rt}}
= \Pr\{T \ge Z_j^{\mathrm{obs}} \mid Z_{-j}=z_{-j},\widehat j=j,H_j\}.
\]

## Monte Carlo Approximation

The simulation estimates this conditional tail probability by repeatedly drawing:

\[
T \sim N(0,1),\qquad \eta \sim N(0,\tau^2 I_p),
\]

inserting \(T\) into coordinate \(j\), keeping the observed \(z_{-j}\), and accepting only draws where the same coordinate \(j\) is selected by the randomized transcript.

The reported p-value is the accepted-draw tail fraction with a one-count finite-sample correction:

\[
\widehat p
= \frac{1 + \sum_b \mathbf{1}\{T_b \ge Z_j^{\mathrm{obs}}\}}
{1 + B_{\mathrm{acc}}}.
\]

## Validity Claim

If the conditional distribution is computed exactly, \(p_{\mathrm{rt}}\) is uniform under \(H_j\) conditional on \(Z_{-j}=z_{-j}\) and \(\widehat j=j\). Therefore it is valid for the selected null hypothesis:

\[
\Pr_{H_{\widehat j}}\{p_{\mathrm{rt}}\le \alpha \mid \widehat j\} \le \alpha.
\]

The implemented Monte Carlo p-value approximates this target. Simulation reports should include enough accepted conditional draws to make Monte Carlo error small relative to the rejection-rate confidence intervals.
```

- [ ] **Step 2: Commit the theory note**

Run:

```bash
git add docs/theory/randomized_transcript_theorem.md
git commit -m "Add randomized transcript theorem sketch"
```

Expected: commit succeeds.

---

### Task 6: Verification And First Results

**Files:**
- Modify: `docs/results/findings_so_far.md`

- [ ] **Step 1: Run the full test suite**

Run:

```bash
/opt/homebrew/bin/python3.11 -m pytest -q
```

Expected: PASS.

- [ ] **Step 2: Run a moderate randomized transcript simulation**

Run:

```bash
/opt/homebrew/bin/python3.11 scripts/run_randomized_transcript_simulation.py --reps 200 --seed 20260526 --target-acceptances 500 --batch-size 5000 --max-draws 500000
```

Expected: command exits 0 and writes updated randomized transcript CSVs and figures under `outputs/`.

- [ ] **Step 3: Inspect summary tables**

Run:

```bash
/opt/homebrew/bin/python3.11 - <<'PY'
import pandas as pd

for path in [
    "outputs/tables/randomized_transcript_null_summary.csv",
    "outputs/tables/randomized_transcript_power_summary.csv",
]:
    print(f"\n{path}")
    print(pd.read_csv(path).to_string(index=False))
PY
```

Expected: printed tables include `naive`, `sample_split`, and `randomized_transcript_tau_*` methods with confidence intervals.

- [ ] **Step 4: Update findings summary with observed results**

Modify `docs/results/findings_so_far.md` by adding this section after "Next Research Step", replacing the numeric rows with the values printed by Step 3:

```markdown
## Randomized Transcript First Results

We added an option 2 randomized-transcript experiment using a Gaussian statistic abstraction.

Setup:

- Statistic model: independent Gaussian z-statistics.
- Selector transcript: \(R_j = Z_j + \eta_j\), with \(\eta_j \sim N(0,\tau^2)\).
- Corrected method: conditional Monte Carlo selective p-value conditioning on the selected index and observed non-selected statistics.
- Comparison methods: `naive`, `sample_split`, and `randomized_transcript`.
- Repetitions: `200`.
- Seed: `20260526`.

Initial interpretation:

- The randomized-transcript correction should be judged first by Type I error under the global null.
- If the corrected rejection rate is near 0.05 while naive remains inflated, the method is behaving as intended.
- Power should be compared against sample splitting only after Type I error is acceptably controlled.

The generated result tables are:

- `outputs/tables/randomized_transcript_null_summary.csv`
- `outputs/tables/randomized_transcript_power_summary.csv`
```

- [ ] **Step 5: Commit findings update**

Run:

```bash
git add docs/results/findings_so_far.md
git commit -m "Summarize randomized transcript first results"
```

Expected: commit succeeds.

- [ ] **Step 6: Final verification**

Run:

```bash
/opt/homebrew/bin/python3.11 -m pytest -q
git status --short --branch
```

Expected: tests pass and the branch is clean except for ignored generated output files.

---

## Self-Review Checklist

- The plan implements the approved option 2 design, not option 3.
- Every new module has corresponding tests.
- The conditional p-value conditions on observed non-selected statistics and the selected index.
- The simulation compares `naive`, `sample_split`, and `randomized_transcript`.
- Output tables use the existing `summarize_rejection_rates` helper, so Monte Carlo confidence intervals remain consistent with prior results.
- Generated outputs remain under ignored `outputs/` paths.
- The theory note states the exact conditional law targeted by the Monte Carlo routine.

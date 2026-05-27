# Repeated Randomized Transcripts Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and test option 3: repeated randomized transcripts with plurality aggregation and a conditional Monte Carlo selective p-value.

**Architecture:** Add a repeated-transcript layer on top of the option 2 Gaussian-statistic framework. The selector generates \(M\) noisy transcript views, records the winner from each view, aggregates winners by plurality with deterministic tie-breaking, and computes a conditional Monte Carlo p-value by resampling the selected statistic under the null while preserving the observed non-selected statistics. Experiments compare `naive`, `sample_split`, `randomized_transcript`, and `repeated_randomized_transcripts`.

**Tech Stack:** Python 3.11, NumPy, pandas, matplotlib, pytest, existing `selective_inference_sim` package.

---

## File Structure

- Create `src/selective_inference_sim/repeated_transcripts.py`
  - Core repeated transcript selector, plurality aggregator, conditional Monte Carlo p-value, and inference wrapper.
- Create `tests/test_repeated_transcripts.py`
  - Unit tests for deterministic aggregation, repeated selection, validation, and p-value bounds.
- Create `src/selective_inference_sim/repeated_experiments.py`
  - Null and power experiment runners comparing baseline methods, option 2, and option 3.
- Create `tests/test_repeated_experiments.py`
  - Tests schema, deterministic output, method coverage, and transcript-count coverage.
- Create `scripts/run_repeated_randomized_transcript_simulation.py`
  - CLI script that writes ignored CSV and figure outputs under `outputs/`.
- Create `docs/theory/repeated_randomized_transcripts_theorem.md`
  - Theorem sketch for aggregation-conditioned validity.
- Modify `docs/results/findings_so_far.md`
  - Add first repeated-transcript results after running the simulation.

---

### Task 1: Core Repeated Transcript Module

**Files:**
- Create: `src/selective_inference_sim/repeated_transcripts.py`
- Create: `tests/test_repeated_transcripts.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_repeated_transcripts.py`:

```python
import numpy as np
import pytest

from selective_inference_sim.randomized_transcripts import (
    ConditionalPValueResult,
    GaussianInferenceResult,
)
from selective_inference_sim.repeated_transcripts import (
    RepeatedSelectionResult,
    aggregate_plurality_winner,
    conditional_repeated_selective_p_value,
    repeated_randomized_transcript_inference,
    select_repeated_randomized_transcripts,
)


def test_aggregate_plurality_winner_breaks_ties_by_smallest_index():
    winner, counts = aggregate_plurality_winner(np.array([2, 1, 2, 1]), p=4)

    assert winner == 1
    np.testing.assert_array_equal(counts, np.array([0, 2, 2, 0]))


def test_repeated_selection_is_deterministic_with_seed():
    statistics = np.array([0.1, 0.4, -0.2], dtype=np.float64)

    first = select_repeated_randomized_transcripts(
        statistics,
        tau=0.5,
        transcript_count=7,
        rng=np.random.default_rng(11),
    )
    second = select_repeated_randomized_transcripts(
        statistics,
        tau=0.5,
        transcript_count=7,
        rng=np.random.default_rng(11),
    )

    assert isinstance(first, RepeatedSelectionResult)
    assert first.feature_index == second.feature_index
    np.testing.assert_array_equal(first.transcript_winners, second.transcript_winners)
    np.testing.assert_array_equal(first.selection_counts, second.selection_counts)
    assert first.transcript_count == 7
    assert first.selection_share == pytest.approx(first.selected_count / 7)


def test_repeated_selection_rejects_invalid_transcript_count():
    statistics = np.array([0.1, 0.4], dtype=np.float64)

    with pytest.raises(ValueError, match="transcript_count must be at least 1"):
        select_repeated_randomized_transcripts(
            statistics,
            tau=0.5,
            transcript_count=0,
            rng=np.random.default_rng(1),
        )


def test_conditional_repeated_selective_p_value_is_bounded_and_deterministic():
    statistics = np.array([1.2, 0.1, -0.4], dtype=np.float64)

    first = conditional_repeated_selective_p_value(
        statistics,
        selected_index=0,
        tau=0.8,
        transcript_count=5,
        rng=np.random.default_rng(101),
        target_acceptances=50,
        batch_size=400,
        max_draws=10_000,
    )
    second = conditional_repeated_selective_p_value(
        statistics,
        selected_index=0,
        tau=0.8,
        transcript_count=5,
        rng=np.random.default_rng(101),
        target_acceptances=50,
        batch_size=400,
        max_draws=10_000,
    )

    assert isinstance(first, ConditionalPValueResult)
    assert first == second
    assert 0.0 <= first.p_value <= 1.0
    assert first.accepted_draws >= 50
    assert first.total_draws >= first.accepted_draws


def test_repeated_randomized_transcript_inference_returns_valid_result():
    statistics = np.array([1.2, 0.1, -0.3], dtype=np.float64)

    result = repeated_randomized_transcript_inference(
        statistics,
        tau=0.8,
        transcript_count=5,
        rng=np.random.default_rng(12),
        target_acceptances=40,
        batch_size=400,
        max_draws=10_000,
    )

    assert isinstance(result, GaussianInferenceResult)
    assert result.method == "repeated_randomized_transcripts"
    assert 0 <= result.feature_index < 3
    assert 0.0 <= result.p_value <= 1.0
    assert result.tau == 0.8
    assert result.mc_accepted is not None
    assert result.mc_total is not None
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
/opt/homebrew/bin/python3.11 -m pytest tests/test_repeated_transcripts.py -v
```

Expected: FAIL because `selective_inference_sim.repeated_transcripts` does not exist.

- [ ] **Step 3: Implement core repeated transcript methods**

Create `src/selective_inference_sim/repeated_transcripts.py`:

```python
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from selective_inference_sim.randomized_transcripts import (
    ConditionalPValueResult,
    GaussianInferenceResult,
    _validate_statistics,
)


@dataclass(frozen=True)
class RepeatedSelectionResult:
    feature_index: int
    transcript_winners: NDArray[np.int64]
    selection_counts: NDArray[np.int64]
    selected_count: int
    transcript_count: int
    selection_share: float
    tau: float


def _validate_repeated_inputs(
    statistics: NDArray[np.float64],
    *,
    tau: float,
    transcript_count: int,
) -> None:
    _validate_statistics(statistics)
    if tau <= 0.0:
        raise ValueError("tau must be positive")
    if transcript_count < 1:
        raise ValueError("transcript_count must be at least 1")


def aggregate_plurality_winner(
    transcript_winners: NDArray[np.int64],
    *,
    p: int,
) -> tuple[int, NDArray[np.int64]]:
    if transcript_winners.ndim != 1:
        raise ValueError("transcript_winners must be one-dimensional")
    if p < 1:
        raise ValueError("p must be at least 1")
    if transcript_winners.shape[0] < 1:
        raise ValueError("transcript_winners must contain at least one entry")
    if np.any(transcript_winners < 0) or np.any(transcript_winners >= p):
        raise ValueError("transcript_winners contains an index outside 0..p-1")

    counts = np.bincount(transcript_winners, minlength=p).astype(np.int64)
    return int(np.argmax(counts)), counts


def select_repeated_randomized_transcripts(
    statistics: NDArray[np.float64],
    *,
    tau: float,
    transcript_count: int,
    rng: np.random.Generator,
) -> RepeatedSelectionResult:
    _validate_repeated_inputs(statistics, tau=tau, transcript_count=transcript_count)

    noise = rng.normal(loc=0.0, scale=tau, size=(transcript_count, statistics.shape[0]))
    transcripts = statistics[None, :] + noise
    transcript_winners = np.argmax(transcripts, axis=1).astype(np.int64)
    feature_index, selection_counts = aggregate_plurality_winner(
        transcript_winners,
        p=int(statistics.shape[0]),
    )
    selected_count = int(selection_counts[feature_index])
    return RepeatedSelectionResult(
        feature_index=feature_index,
        transcript_winners=transcript_winners,
        selection_counts=selection_counts,
        selected_count=selected_count,
        transcript_count=int(transcript_count),
        selection_share=float(selected_count / transcript_count),
        tau=float(tau),
    )


def conditional_repeated_selective_p_value(
    statistics: NDArray[np.float64],
    *,
    selected_index: int,
    tau: float,
    transcript_count: int,
    rng: np.random.Generator,
    target_acceptances: int = 2_000,
    batch_size: int = 20_000,
    max_draws: int = 2_000_000,
) -> ConditionalPValueResult:
    _validate_repeated_inputs(statistics, tau=tau, transcript_count=transcript_count)
    if selected_index < 0 or selected_index >= statistics.shape[0]:
        raise ValueError("selected_index must be inside the statistic vector")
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
        noise = rng.normal(
            loc=0.0,
            scale=tau,
            size=(current_batch, transcript_count, statistics.shape[0]),
        )
        transcripts = statistics[None, None, :] + noise
        transcripts[:, :, selected_index] = (
            candidate_selected_stats[:, None] + noise[:, :, selected_index]
        )
        transcript_winners = np.argmax(transcripts, axis=2)
        aggregate_winners = np.empty(current_batch, dtype=np.int64)
        for row_index in range(current_batch):
            aggregate_winners[row_index], _ = aggregate_plurality_winner(
                transcript_winners[row_index],
                p=int(statistics.shape[0]),
            )
        accepted_batch = candidate_selected_stats[aggregate_winners == selected_index]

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


def repeated_randomized_transcript_inference(
    statistics: NDArray[np.float64],
    *,
    tau: float,
    transcript_count: int,
    rng: np.random.Generator,
    target_acceptances: int = 2_000,
    batch_size: int = 20_000,
    max_draws: int = 2_000_000,
) -> GaussianInferenceResult:
    selection = select_repeated_randomized_transcripts(
        statistics,
        tau=tau,
        transcript_count=transcript_count,
        rng=rng,
    )
    p_value_result = conditional_repeated_selective_p_value(
        statistics,
        selected_index=selection.feature_index,
        tau=tau,
        transcript_count=transcript_count,
        rng=rng,
        target_acceptances=target_acceptances,
        batch_size=batch_size,
        max_draws=max_draws,
    )
    return GaussianInferenceResult(
        method="repeated_randomized_transcripts",
        feature_index=selection.feature_index,
        p_value=p_value_result.p_value,
        p=int(statistics.shape[0]),
        tau=float(tau),
        mc_accepted=p_value_result.accepted_draws,
        mc_total=p_value_result.total_draws,
    )
```

- [ ] **Step 4: Run repeated transcript tests**

Run:

```bash
/opt/homebrew/bin/python3.11 -m pytest tests/test_repeated_transcripts.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit Task 1**

Run:

```bash
git add src/selective_inference_sim/repeated_transcripts.py tests/test_repeated_transcripts.py
git commit -m "Add repeated randomized transcript inference"
```

Expected: commit succeeds.

---

### Task 2: Repeated Transcript Experiment Runners

**Files:**
- Create: `src/selective_inference_sim/repeated_experiments.py`
- Create: `tests/test_repeated_experiments.py`

- [ ] **Step 1: Write failing experiment tests**

Create `tests/test_repeated_experiments.py`:

```python
import pandas as pd

from selective_inference_sim.repeated_experiments import (
    run_repeated_transcript_null_experiment,
    run_repeated_transcript_power_experiment,
)


def test_repeated_transcript_null_experiment_schema_and_methods():
    result = run_repeated_transcript_null_experiment(
        p_values=(3,),
        tau_values=(0.8,),
        transcript_counts=(3,),
        reps=2,
        alpha=0.05,
        seed=44,
        target_acceptances=25,
        batch_size=250,
        max_draws=10_000,
    )

    assert isinstance(result, pd.DataFrame)
    assert set(result["method"]) == {
        "naive",
        "sample_split",
        "randomized_transcript",
        "repeated_randomized_transcripts",
    }
    assert set(result["experiment"]) == {"repeated_null"}
    assert set(result["p"]) == {3}
    assert set(result["transcript_count"].dropna()) == {1.0, 3.0}
    assert result.shape[0] == 8
    assert set(result.columns) == {
        "experiment",
        "method",
        "p",
        "rep",
        "tau",
        "transcript_count",
        "feature_index",
        "p_value",
        "rejected",
        "effect_size",
        "selected_is_signal",
        "mc_accepted",
        "mc_total",
    }


def test_repeated_transcript_experiments_are_deterministic():
    first = run_repeated_transcript_null_experiment(
        p_values=(4,),
        tau_values=(1.0,),
        transcript_counts=(3,),
        reps=2,
        alpha=0.05,
        seed=91,
        target_acceptances=20,
        batch_size=200,
        max_draws=10_000,
    )
    second = run_repeated_transcript_null_experiment(
        p_values=(4,),
        tau_values=(1.0,),
        transcript_counts=(3,),
        reps=2,
        alpha=0.05,
        seed=91,
        target_acceptances=20,
        batch_size=200,
        max_draws=10_000,
    )

    pd.testing.assert_frame_equal(first, second)


def test_repeated_transcript_power_experiment_tracks_signal_selection():
    result = run_repeated_transcript_power_experiment(
        p=5,
        effect_sizes=(0.0, 2.0),
        tau_values=(0.8,),
        transcript_counts=(3,),
        reps=2,
        alpha=0.05,
        seed=12,
        target_acceptances=20,
        batch_size=200,
        max_draws=10_000,
    )

    assert set(result["experiment"]) == {"repeated_power"}
    assert set(result["effect_size"]) == {0.0, 2.0}
    assert result["selected_is_signal"].notna().all()
    assert result.shape[0] == 16
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
/opt/homebrew/bin/python3.11 -m pytest tests/test_repeated_experiments.py -v
```

Expected: FAIL because `selective_inference_sim.repeated_experiments` does not exist.

- [ ] **Step 3: Implement repeated experiment runners**

Create `src/selective_inference_sim/repeated_experiments.py`:

```python
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from selective_inference_sim.gaussian_stats import draw_gaussian_statistics, make_mean_vector
from selective_inference_sim.randomized_experiments import _draw_split_statistics
from selective_inference_sim.randomized_transcripts import (
    GaussianInferenceResult,
    gaussian_naive_inference,
    gaussian_sample_split_inference,
    randomized_transcript_inference,
)
from selective_inference_sim.repeated_transcripts import repeated_randomized_transcript_inference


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
        "mc_accepted": result.mc_accepted,
        "mc_total": result.mc_total,
    }


def _append_all_methods(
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
    target_acceptances: int,
    batch_size: int,
    max_draws: int,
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
        rt_rng = np.random.default_rng(int(seed_rng.integers(0, np.iinfo(np.int32).max)))
        rows.append(
            _row(
                experiment=experiment,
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
                    result=repeated_randomized_transcript_inference(
                        full_statistics,
                        tau=tau,
                        transcript_count=transcript_count,
                        rng=repeated_rng,
                        target_acceptances=target_acceptances,
                        batch_size=batch_size,
                        max_draws=max_draws,
                    ),
                    rep=rep,
                    alpha=alpha,
                    tau=tau,
                    transcript_count=transcript_count,
                    effect_size=effect_size,
                    signal_index=signal_index,
                )
            )


def run_repeated_transcript_null_experiment(
    *,
    p_values: Sequence[int],
    tau_values: Sequence[float],
    transcript_counts: Sequence[int],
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
            _append_all_methods(
                rows,
                experiment="repeated_null",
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
                target_acceptances=target_acceptances,
                batch_size=batch_size,
                max_draws=max_draws,
            )

    return pd.DataFrame(rows)


def run_repeated_transcript_power_experiment(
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
            _append_all_methods(
                rows,
                experiment="repeated_power",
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
                target_acceptances=target_acceptances,
                batch_size=batch_size,
                max_draws=max_draws,
            )

    return pd.DataFrame(rows)
```

- [ ] **Step 4: Run repeated experiment tests**

Run:

```bash
/opt/homebrew/bin/python3.11 -m pytest tests/test_repeated_experiments.py -v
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
git add src/selective_inference_sim/repeated_experiments.py tests/test_repeated_experiments.py
git commit -m "Add repeated transcript experiment runners"
```

Expected: commit succeeds.

---

### Task 3: Simulation Script

**Files:**
- Create: `scripts/run_repeated_randomized_transcript_simulation.py`

- [ ] **Step 1: Create the script**

Create `scripts/run_repeated_randomized_transcript_simulation.py`:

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

from selective_inference_sim.repeated_experiments import (
    run_repeated_transcript_null_experiment,
    run_repeated_transcript_power_experiment,
)
from selective_inference_sim.summaries import summarize_rejection_rates


def _method_label(results: pd.DataFrame) -> pd.DataFrame:
    formatted = results.copy()

    def label(row: pd.Series) -> str:
        if row["method"] == "randomized_transcript":
            return f"randomized_transcript_tau_{row['tau']}"
        if row["method"] == "repeated_randomized_transcripts":
            return f"repeated_tau_{row['tau']}_m_{int(row['transcript_count'])}"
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
    parser.add_argument("--reps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20260527)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--target-acceptances", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=5000)
    parser.add_argument("--max-draws", type=int, default=500000)
    args = parser.parse_args()

    tables_dir = Path("outputs/tables")
    figures_dir = Path("outputs/figures")
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    tau_values = (0.5, 1.0)
    transcript_counts = (3, 5)

    null_results = run_repeated_transcript_null_experiment(
        p_values=(10, 25, 50),
        tau_values=tau_values,
        transcript_counts=transcript_counts,
        reps=args.reps,
        alpha=args.alpha,
        seed=args.seed,
        target_acceptances=args.target_acceptances,
        batch_size=args.batch_size,
        max_draws=args.max_draws,
    )
    null_results.to_csv(tables_dir / "repeated_transcript_null.csv", index=False)

    null_summary = summarize_rejection_rates(
        _method_label(null_results),
        group_columns=("method", "p"),
        rate_column="type1_error",
    )
    null_summary.to_csv(tables_dir / "repeated_transcript_null_summary.csv", index=False)

    power_results = run_repeated_transcript_power_experiment(
        p=50,
        effect_sizes=(0.0, 2.0, 3.0, 4.0),
        tau_values=tau_values,
        transcript_counts=transcript_counts,
        reps=args.reps,
        alpha=args.alpha,
        seed=args.seed + 1,
        target_acceptances=args.target_acceptances,
        batch_size=args.batch_size,
        max_draws=args.max_draws,
    )
    power_results.to_csv(tables_dir / "repeated_transcript_power.csv", index=False)

    power_summary = summarize_rejection_rates(
        _method_label(power_results),
        group_columns=("method", "effect_size"),
        rate_column="power",
    )
    power_summary.to_csv(tables_dir / "repeated_transcript_power_summary.csv", index=False)

    _plot_rate(
        null_summary,
        x_column="p",
        y_column="type1_error",
        output_path=figures_dir / "repeated_transcript_type1_by_p.png",
        ylabel="Empirical Type I error",
        title="Repeated randomized transcript Type I error",
    )
    _plot_rate(
        power_summary,
        x_column="effect_size",
        y_column="power",
        output_path=figures_dir / "repeated_transcript_power_by_effect.png",
        ylabel="Empirical rejection rate",
        title="Repeated randomized transcript power",
    )


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run smoke simulation**

Run:

```bash
/opt/homebrew/bin/python3.11 scripts/run_repeated_randomized_transcript_simulation.py --reps 3 --seed 20260527 --target-acceptances 20 --batch-size 200 --max-draws 10000
```

Expected: command exits 0 and creates:

```text
outputs/tables/repeated_transcript_null.csv
outputs/tables/repeated_transcript_null_summary.csv
outputs/tables/repeated_transcript_power.csv
outputs/tables/repeated_transcript_power_summary.csv
outputs/figures/repeated_transcript_type1_by_p.png
outputs/figures/repeated_transcript_power_by_effect.png
```

- [ ] **Step 3: Commit Task 3**

Run:

```bash
git add scripts/run_repeated_randomized_transcript_simulation.py
git commit -m "Add repeated transcript simulation script"
```

Expected: commit succeeds.

---

### Task 4: Theory Note And First Results

**Files:**
- Create: `docs/theory/repeated_randomized_transcripts_theorem.md`
- Modify: `docs/results/findings_so_far.md`

- [ ] **Step 1: Add theorem note**

Create `docs/theory/repeated_randomized_transcripts_theorem.md`:

```markdown
# Repeated Randomized Transcripts Conditional Validity

## Setup

Let \(Z = (Z_1,\ldots,Z_p)\) be independent Gaussian test statistics. For each transcript replicate \(m=1,\ldots,M\), generate

\[
R_j^{(m)} = Z_j + \eta_j^{(m)},\qquad \eta_j^{(m)} \sim N(0,\tau^2).
\]

Each transcript selects

\[
\widehat j_m = \arg\max_j R_j^{(m)}.
\]

A deterministic aggregation rule \(G\) returns the final selected hypothesis by plurality vote over \(\widehat j_1,\ldots,\widehat j_M\), with ties broken by the smallest index.

## Conditional Null Law

For a selected coordinate \(j\), condition on \(Z_{-j}=z_{-j}\) and on the event \(G(R^{(1)},\ldots,R^{(M)})=j\).

For a candidate selected statistic value \(t\), define the aggregation selection probability

\[
w_j(t; z_{-j}) =
\Pr_\eta\{G(R^{(1)},\ldots,R^{(M)})=j \mid Z_j=t, Z_{-j}=z_{-j}\}.
\]

Under \(H_j:\mu_j=0\), the conditional density of \(Z_j\) is proportional to

\[
\phi(t)w_j(t;z_{-j}).
\]

The repeated-transcript selective p-value is the conditional upper-tail probability of the observed selected statistic under this law.

## Monte Carlo Approximation

The implementation draws \(T\sim N(0,1)\), inserts \(T\) into coordinate \(j\), keeps the observed \(z_{-j}\), generates all \(M\) randomized transcript replicates, and accepts the draw only when the plurality aggregation rule returns the same selected coordinate \(j\).

The reported p-value is the accepted-draw tail fraction with a one-count finite-sample correction.

## Validity Claim

If this conditional law is computed exactly, the resulting p-value is uniform under the selected null conditional on \(Z_{-j}=z_{-j}\) and the aggregate selection event. The Monte Carlo implementation approximates this target.
```

- [ ] **Step 2: Run moderate repeated-transcript simulation**

Run:

```bash
/opt/homebrew/bin/python3.11 scripts/run_repeated_randomized_transcript_simulation.py --reps 100 --seed 20260527 --target-acceptances 300 --batch-size 3000 --max-draws 300000
```

Expected: command exits 0 and writes updated repeated transcript CSVs and figures under `outputs/`.

- [ ] **Step 3: Inspect summary tables**

Run:

```bash
/opt/homebrew/bin/python3.11 - <<'PY'
import pandas as pd

for path in [
    "outputs/tables/repeated_transcript_null_summary.csv",
    "outputs/tables/repeated_transcript_power_summary.csv",
]:
    print(f"\n{path}")
    print(pd.read_csv(path).to_string(index=False))
PY
```

Expected: printed tables include `repeated_tau_*_m_*` methods with Monte Carlo confidence intervals.

- [ ] **Step 4: Update findings**

Add a short `Repeated Randomized Transcript First Results` section to `docs/results/findings_so_far.md` that records:

```markdown
## Repeated Randomized Transcript First Results

We implemented option 3: repeated randomized transcripts with plurality aggregation.

Setup:

- Statistic model: independent Gaussian z-statistics.
- Transcript replicates: \(M \in \{3,5\}\).
- Transcript noise: \(\tau \in \{0.5,1.0\}\).
- Aggregation rule: plurality winner across transcript-level winners, with deterministic tie-breaking by smallest feature index.
- Corrected method: conditional Monte Carlo selective p-value conditioning on the aggregate selected index and observed non-selected statistics.
- Repetitions: `100`.
- Seed: `20260527`.

Initial interpretation:

- Repeated transcripts should first be judged by null calibration.
- Any power gain only matters if Type I error remains close to nominal.
- Larger \(M\) can stabilize selection, but it can also strengthen selection and reduce conditional Monte Carlo efficiency.

Generated result tables:

- `outputs/tables/repeated_transcript_null_summary.csv`
- `outputs/tables/repeated_transcript_power_summary.csv`
```

Include the headline numeric results from Step 3 for `p = 50` and effects `3.0` and `4.0`.

- [ ] **Step 5: Commit Task 4**

Run:

```bash
git add docs/theory/repeated_randomized_transcripts_theorem.md docs/results/findings_so_far.md
git commit -m "Summarize repeated transcript first results"
```

Expected: commit succeeds.

---

### Task 5: Final Verification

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

Expected: clean branch except ignored generated `outputs/` artifacts.

- [ ] **Step 3: Push integration branch**

Run:

```bash
git push -u origin codex/repeated-randomized-transcripts
```

Expected: branch is pushed to GitHub.

---

## Self-Review Checklist

- The implementation is option 3, not a second copy of option 2.
- The aggregation rule is deterministic and test-covered.
- The conditional Monte Carlo routine conditions on the aggregate selected index, not only one transcript winner.
- The experiment tables compare `naive`, `sample_split`, `randomized_transcript`, and `repeated_randomized_transcripts`.
- Generated outputs stay under ignored `outputs/` paths.
- The findings document clearly marks the option 3 results as preliminary.

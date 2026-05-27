# Baseline Simulation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the first tested simulation framework showing that naive p-values fail after data-driven hypothesis selection while sample-split black-box inference controls Type I error.

**Architecture:** Create a small Python package with focused modules for data generation, fixed-hypothesis tests, selectors, inference protocols, and experiment runners. Keep research outputs separate from source code under `outputs/`, and keep the first theorem writeup under `docs/theory/`.

**Tech Stack:** Python 3.10+, NumPy, SciPy, pandas, matplotlib, pytest, ruff.

---

## File Structure

- Create `pyproject.toml`: package metadata, dependencies, pytest config, ruff config.
- Create `README.md`: project purpose and first reproduction command.
- Create `src/selective_inference_sim/__init__.py`: package exports.
- Create `src/selective_inference_sim/data.py`: Gaussian linear simulation data generation.
- Create `src/selective_inference_sim/testing.py`: fixed-hypothesis Pearson correlation tests.
- Create `src/selective_inference_sim/selectors.py`: black-box proxy selectors.
- Create `src/selective_inference_sim/protocols.py`: naive and sample-split inference protocols.
- Create `src/selective_inference_sim/experiments.py`: repeated null and power simulation runners.
- Create `scripts/run_baseline_simulation.py`: command-line entrypoint producing tables and figures.
- Create `tests/test_data.py`: tests for simulation data generation.
- Create `tests/test_testing.py`: tests for fixed-hypothesis testing.
- Create `tests/test_selectors.py`: tests for selector behavior.
- Create `tests/test_protocols.py`: tests for naive and sample-split protocol invariants.
- Create `tests/test_experiments.py`: tests for experiment output schema and deterministic seeds.
- Create `docs/theory/baseline_theorem.md`: first theorem note for sample-split validity.

---

### Task 1: Bootstrap Python Package

**Files:**
- Create: `pyproject.toml`
- Create: `README.md`
- Create: `src/selective_inference_sim/__init__.py`
- Create: `tests/test_imports.py`

- [ ] **Step 1: Create package directories**

Run:

```bash
mkdir -p src/selective_inference_sim tests scripts docs/theory outputs/tables outputs/figures
```

Expected: command exits with status 0.

- [ ] **Step 2: Create `pyproject.toml`**

Create `pyproject.toml` with this exact content:

```toml
[build-system]
requires = ["setuptools>=69", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "selective-inference-sim"
version = "0.1.0"
description = "Simulation framework for valid inference after LLM-assisted hypothesis generation."
readme = "README.md"
requires-python = ">=3.10"
dependencies = [
  "numpy>=1.26",
  "scipy>=1.12",
  "pandas>=2.2",
  "matplotlib>=3.8"
]

[project.optional-dependencies]
dev = [
  "pytest>=8.0",
  "ruff>=0.5"
]

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["src"]

[tool.ruff]
line-length = 100
target-version = "py310"

[tool.ruff.lint]
select = ["E", "F", "I", "B", "UP"]
```

- [ ] **Step 3: Create `README.md`**

Create `README.md` with this exact content:

````markdown
# Selective Inference for LLM-Assisted Hypothesis Generation

This repository studies valid statistical inference after an AI-assisted analyst chooses a hypothesis using data-derived outputs. The first milestone is a simulation framework showing that naive p-values are anti-conservative after selection, while sample-split holdout inference controls Type I error for a black-box selector.

## First Reproduction Target

```bash
python scripts/run_baseline_simulation.py --reps 1000 --seed 20260526
```

Expected outputs:

- `outputs/tables/null_type1.csv`
- `outputs/tables/power.csv`
- `outputs/figures/null_type1_by_p.png`
- `outputs/figures/power_by_effect.png`
````

- [ ] **Step 4: Create package init**

Create `src/selective_inference_sim/__init__.py` with this exact content:

```python
"""Simulation tools for selective inference after AI-assisted hypothesis selection."""

__all__ = [
    "data",
    "experiments",
    "protocols",
    "selectors",
    "testing",
]
```

- [ ] **Step 5: Create import smoke test**

Create `tests/test_imports.py` with this exact content:

```python
def test_package_imports():
    import selective_inference_sim

    assert selective_inference_sim.__all__ == [
        "data",
        "experiments",
        "protocols",
        "selectors",
        "testing",
    ]
```

- [ ] **Step 6: Install package in editable mode**

Run:

```bash
python3 -m pip install -e ".[dev]"
```

Expected: package and dev dependencies install successfully.

- [ ] **Step 7: Run import smoke test**

Run:

```bash
python3 -m pytest tests/test_imports.py -v
```

Expected: `1 passed`.

- [ ] **Step 8: Commit bootstrap**

Run:

```bash
git add pyproject.toml README.md src/selective_inference_sim/__init__.py tests/test_imports.py
git commit -m "Bootstrap simulation package"
```

Expected: commit succeeds and includes only the four listed files.

---

### Task 2: Data Generation

**Files:**
- Create: `src/selective_inference_sim/data.py`
- Create: `tests/test_data.py`

- [ ] **Step 1: Write failing data tests**

Create `tests/test_data.py` with this exact content:

```python
import numpy as np

from selective_inference_sim.data import SimulatedData, generate_gaussian_linear_data


def test_generate_null_data_shapes_and_beta():
    rng = np.random.default_rng(123)
    data = generate_gaussian_linear_data(n=20, p=5, rng=rng)

    assert isinstance(data, SimulatedData)
    assert data.x.shape == (20, 5)
    assert data.y.shape == (20,)
    assert data.beta.shape == (5,)
    assert np.all(data.beta == 0.0)


def test_generate_sparse_alternative_sets_requested_coefficients():
    rng = np.random.default_rng(123)
    data = generate_gaussian_linear_data(
        n=30,
        p=6,
        nonzero_indices=(1, 4),
        effect_size=0.75,
        rng=rng,
    )

    assert data.beta.tolist() == [0.0, 0.75, 0.0, 0.0, 0.75, 0.0]
    assert data.x.shape == (30, 6)
    assert data.y.shape == (30,)


def test_generate_data_is_deterministic_with_same_seed():
    first = generate_gaussian_linear_data(n=10, p=3, rng=np.random.default_rng(9))
    second = generate_gaussian_linear_data(n=10, p=3, rng=np.random.default_rng(9))

    np.testing.assert_allclose(first.x, second.x)
    np.testing.assert_allclose(first.y, second.y)
    np.testing.assert_allclose(first.beta, second.beta)
```

- [ ] **Step 2: Run tests to verify failure**

Run:

```bash
python3 -m pytest tests/test_data.py -v
```

Expected: FAIL with `ModuleNotFoundError` or import error for `selective_inference_sim.data`.

- [ ] **Step 3: Implement data generation**

Create `src/selective_inference_sim/data.py` with this exact content:

```python
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class SimulatedData:
    x: NDArray[np.float64]
    y: NDArray[np.float64]
    beta: NDArray[np.float64]


def generate_gaussian_linear_data(
    *,
    n: int,
    p: int,
    nonzero_indices: Iterable[int] = (),
    effect_size: float = 0.0,
    noise_sd: float = 1.0,
    rng: np.random.Generator,
) -> SimulatedData:
    if n < 3:
        raise ValueError("n must be at least 3 for correlation tests")
    if p < 1:
        raise ValueError("p must be at least 1")
    if noise_sd <= 0:
        raise ValueError("noise_sd must be positive")

    x = rng.normal(loc=0.0, scale=1.0, size=(n, p))
    beta = np.zeros(p, dtype=np.float64)

    for index in nonzero_indices:
        if index < 0 or index >= p:
            raise ValueError(f"nonzero index {index} is outside 0..{p - 1}")
        beta[index] = effect_size

    signal = x @ beta
    noise = rng.normal(loc=0.0, scale=noise_sd, size=n)
    y = signal + noise

    return SimulatedData(x=x.astype(np.float64), y=y.astype(np.float64), beta=beta)
```

- [ ] **Step 4: Run data tests**

Run:

```bash
python3 -m pytest tests/test_data.py -v
```

Expected: `3 passed`.

- [ ] **Step 5: Commit data generation**

Run:

```bash
git add src/selective_inference_sim/data.py tests/test_data.py
git commit -m "Add Gaussian simulation data generation"
```

Expected: commit succeeds and includes only `data.py` and `test_data.py`.

---

### Task 3: Fixed-Hypothesis Tests

**Files:**
- Create: `src/selective_inference_sim/testing.py`
- Create: `tests/test_testing.py`

- [ ] **Step 1: Write failing fixed-test tests**

Create `tests/test_testing.py` with this exact content:

```python
import numpy as np

from selective_inference_sim.testing import FeatureTestResult, compute_feature_tests, pearson_test


def test_pearson_test_detects_strong_linear_association():
    x = np.arange(20, dtype=float)
    y = x + 0.01

    result = pearson_test(x, y, feature_index=2)

    assert isinstance(result, FeatureTestResult)
    assert result.feature_index == 2
    assert result.statistic > 0.99
    assert result.p_value < 1e-10


def test_compute_feature_tests_returns_one_result_per_column():
    rng = np.random.default_rng(123)
    x = rng.normal(size=(25, 4))
    y = rng.normal(size=25)

    results = compute_feature_tests(x, y)

    assert len(results) == 4
    assert [result.feature_index for result in results] == [0, 1, 2, 3]
    assert all(0.0 <= result.p_value <= 1.0 for result in results)


def test_compute_feature_tests_rejects_mismatched_lengths():
    x = np.ones((10, 2))
    y = np.ones(9)

    try:
        compute_feature_tests(x, y)
    except ValueError as exc:
        assert "same number of rows" in str(exc)
    else:
        raise AssertionError("expected ValueError")
```

- [ ] **Step 2: Run tests to verify failure**

Run:

```bash
python3 -m pytest tests/test_testing.py -v
```

Expected: FAIL with import error for `selective_inference_sim.testing`.

- [ ] **Step 3: Implement fixed-hypothesis testing**

Create `src/selective_inference_sim/testing.py` with this exact content:

```python
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import stats


@dataclass(frozen=True)
class FeatureTestResult:
    feature_index: int
    statistic: float
    p_value: float


def pearson_test(
    x_column: NDArray[np.float64],
    y: NDArray[np.float64],
    *,
    feature_index: int,
) -> FeatureTestResult:
    if x_column.ndim != 1:
        raise ValueError("x_column must be one-dimensional")
    if y.ndim != 1:
        raise ValueError("y must be one-dimensional")
    if x_column.shape[0] != y.shape[0]:
        raise ValueError("x_column and y must have the same length")
    if x_column.shape[0] < 3:
        raise ValueError("at least 3 observations are required")

    statistic, p_value = stats.pearsonr(x_column, y)
    return FeatureTestResult(
        feature_index=feature_index,
        statistic=float(statistic),
        p_value=float(p_value),
    )


def compute_feature_tests(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
) -> list[FeatureTestResult]:
    if x.ndim != 2:
        raise ValueError("x must be two-dimensional")
    if y.ndim != 1:
        raise ValueError("y must be one-dimensional")
    if x.shape[0] != y.shape[0]:
        raise ValueError("x and y must have the same number of rows")

    return [
        pearson_test(x[:, feature_index], y, feature_index=feature_index)
        for feature_index in range(x.shape[1])
    ]
```

- [ ] **Step 4: Run fixed-test tests**

Run:

```bash
python3 -m pytest tests/test_testing.py -v
```

Expected: `3 passed`.

- [ ] **Step 5: Run formatter/linter check for line length**

Run:

```bash
python3 -m ruff check src/selective_inference_sim/testing.py tests/test_testing.py
```

Expected: exit status 0.

- [ ] **Step 6: Commit fixed-hypothesis tests**

Run:

```bash
git add src/selective_inference_sim/testing.py tests/test_testing.py
git commit -m "Add fixed hypothesis correlation tests"
```

Expected: commit succeeds and includes only `testing.py` and `test_testing.py`.

---

### Task 4: Proxy Selectors

**Files:**
- Create: `src/selective_inference_sim/selectors.py`
- Create: `tests/test_selectors.py`

- [ ] **Step 1: Write failing selector tests**

Create `tests/test_selectors.py` with this exact content:

```python
import numpy as np

from selective_inference_sim.selectors import SelectionResult, select_min_pvalue


def test_select_min_pvalue_returns_smallest_p_value_feature():
    rng = np.random.default_rng(5)
    x = rng.normal(size=(60, 3))
    y = x[:, 1] + rng.normal(scale=0.05, size=60)

    selection = select_min_pvalue(x, y)

    assert isinstance(selection, SelectionResult)
    assert selection.feature_index == 1
    assert selection.selected_p_value == min(selection.all_p_values)
    assert len(selection.all_p_values) == 3


def test_select_min_pvalue_is_deterministic_for_fixed_inputs():
    rng = np.random.default_rng(8)
    x = rng.normal(size=(40, 5))
    y = rng.normal(size=40)

    first = select_min_pvalue(x, y)
    second = select_min_pvalue(x, y)

    assert first == second
```

- [ ] **Step 2: Run tests to verify failure**

Run:

```bash
python3 -m pytest tests/test_selectors.py -v
```

Expected: FAIL with import error for `selective_inference_sim.selectors`.

- [ ] **Step 3: Implement selector**

Create `src/selective_inference_sim/selectors.py` with this exact content:

```python
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from selective_inference_sim.testing import compute_feature_tests


@dataclass(frozen=True)
class SelectionResult:
    feature_index: int
    selected_p_value: float
    all_p_values: tuple[float, ...]


def select_min_pvalue(x: NDArray[np.float64], y: NDArray[np.float64]) -> SelectionResult:
    tests = compute_feature_tests(x, y)
    p_values = tuple(result.p_value for result in tests)
    feature_index = int(np.argmin(np.asarray(p_values)))

    return SelectionResult(
        feature_index=feature_index,
        selected_p_value=p_values[feature_index],
        all_p_values=p_values,
    )
```

- [ ] **Step 4: Run selector tests**

Run:

```bash
python3 -m pytest tests/test_selectors.py -v
```

Expected: `2 passed`.

- [ ] **Step 5: Commit selector**

Run:

```bash
git add src/selective_inference_sim/selectors.py tests/test_selectors.py
git commit -m "Add minimum p-value selector"
```

Expected: commit succeeds and includes only `selectors.py` and `test_selectors.py`.

---

### Task 5: Inference Protocols

**Files:**
- Create: `src/selective_inference_sim/protocols.py`
- Create: `tests/test_protocols.py`

- [ ] **Step 1: Write failing protocol tests**

Create `tests/test_protocols.py` with this exact content:

```python
import numpy as np

from selective_inference_sim.data import generate_gaussian_linear_data
from selective_inference_sim.protocols import InferenceResult, naive_inference, sample_split_inference


def test_naive_inference_returns_selected_feature_and_p_value():
    data = generate_gaussian_linear_data(n=40, p=4, rng=np.random.default_rng(10))

    result = naive_inference(data)

    assert isinstance(result, InferenceResult)
    assert result.method == "naive"
    assert 0 <= result.feature_index < 4
    assert 0.0 <= result.p_value <= 1.0
    assert result.exploration_n == 40
    assert result.inference_n == 40


def test_sample_split_inference_uses_disjoint_sample_sizes():
    data = generate_gaussian_linear_data(n=50, p=4, rng=np.random.default_rng(11))

    result = sample_split_inference(data, exploration_fraction=0.6, rng=np.random.default_rng(12))

    assert isinstance(result, InferenceResult)
    assert result.method == "sample_split"
    assert 0 <= result.feature_index < 4
    assert 0.0 <= result.p_value <= 1.0
    assert result.exploration_n == 30
    assert result.inference_n == 20


def test_sample_split_inference_is_deterministic_with_same_split_seed():
    data = generate_gaussian_linear_data(n=50, p=4, rng=np.random.default_rng(11))

    first = sample_split_inference(data, exploration_fraction=0.6, rng=np.random.default_rng(99))
    second = sample_split_inference(data, exploration_fraction=0.6, rng=np.random.default_rng(99))

    assert first == second
```

- [ ] **Step 2: Run tests to verify failure**

Run:

```bash
python3 -m pytest tests/test_protocols.py -v
```

Expected: FAIL with import error for `selective_inference_sim.protocols`.

- [ ] **Step 3: Implement protocols**

Create `src/selective_inference_sim/protocols.py` with this exact content:

```python
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from selective_inference_sim.data import SimulatedData
from selective_inference_sim.selectors import select_min_pvalue
from selective_inference_sim.testing import pearson_test


@dataclass(frozen=True)
class InferenceResult:
    method: str
    feature_index: int
    p_value: float
    exploration_n: int
    inference_n: int


def naive_inference(data: SimulatedData) -> InferenceResult:
    selection = select_min_pvalue(data.x, data.y)
    return InferenceResult(
        method="naive",
        feature_index=selection.feature_index,
        p_value=selection.selected_p_value,
        exploration_n=data.x.shape[0],
        inference_n=data.x.shape[0],
    )


def sample_split_inference(
    data: SimulatedData,
    *,
    exploration_fraction: float,
    rng: np.random.Generator,
) -> InferenceResult:
    if exploration_fraction <= 0.0 or exploration_fraction >= 1.0:
        raise ValueError("exploration_fraction must be between 0 and 1")

    n = data.x.shape[0]
    exploration_n = int(round(n * exploration_fraction))
    inference_n = n - exploration_n
    if exploration_n < 3 or inference_n < 3:
        raise ValueError("both split samples must contain at least 3 observations")

    indices = rng.permutation(n)
    exploration_indices = indices[:exploration_n]
    inference_indices = indices[exploration_n:]

    exploration_x = data.x[exploration_indices]
    exploration_y = data.y[exploration_indices]
    inference_x = data.x[inference_indices]
    inference_y = data.y[inference_indices]

    selection = select_min_pvalue(exploration_x, exploration_y)
    fixed_test = pearson_test(
        inference_x[:, selection.feature_index],
        inference_y,
        feature_index=selection.feature_index,
    )

    return InferenceResult(
        method="sample_split",
        feature_index=selection.feature_index,
        p_value=fixed_test.p_value,
        exploration_n=exploration_n,
        inference_n=inference_n,
    )
```

- [ ] **Step 4: Run protocol tests**

Run:

```bash
python3 -m pytest tests/test_protocols.py -v
```

Expected: `3 passed`.

- [ ] **Step 5: Commit protocols**

Run:

```bash
git add src/selective_inference_sim/protocols.py tests/test_protocols.py
git commit -m "Add naive and sample split protocols"
```

Expected: commit succeeds and includes only `protocols.py` and `test_protocols.py`.

---

### Task 6: Repeated Experiments

**Files:**
- Create: `src/selective_inference_sim/experiments.py`
- Create: `tests/test_experiments.py`

- [ ] **Step 1: Write failing experiment tests**

Create `tests/test_experiments.py` with this exact content:

```python
import pandas as pd

from selective_inference_sim.experiments import run_null_experiment, run_power_experiment


def test_run_null_experiment_schema_and_size():
    result = run_null_experiment(n=30, p_values=(2, 5), reps=4, alpha=0.05, seed=123)

    assert isinstance(result, pd.DataFrame)
    assert result.shape[0] == 16
    assert set(result.columns) == {
        "experiment",
        "method",
        "n",
        "p",
        "rep",
        "feature_index",
        "p_value",
        "rejected",
        "exploration_n",
        "inference_n",
    }
    assert set(result["method"]) == {"naive", "sample_split"}
    assert set(result["p"]) == {2, 5}


def test_run_null_experiment_is_deterministic():
    first = run_null_experiment(n=30, p_values=(3,), reps=3, alpha=0.05, seed=9)
    second = run_null_experiment(n=30, p_values=(3,), reps=3, alpha=0.05, seed=9)

    pd.testing.assert_frame_equal(first, second)


def test_run_power_experiment_schema_and_effects():
    result = run_power_experiment(
        n=40,
        p=5,
        effect_sizes=(0.0, 0.5),
        reps=3,
        alpha=0.05,
        seed=456,
    )

    assert result.shape[0] == 12
    assert set(result["experiment"]) == {"power"}
    assert set(result["effect_size"]) == {0.0, 0.5}
```

- [ ] **Step 2: Run tests to verify failure**

Run:

```bash
python3 -m pytest tests/test_experiments.py -v
```

Expected: FAIL with import error for `selective_inference_sim.experiments`.

- [ ] **Step 3: Implement experiments**

Create `src/selective_inference_sim/experiments.py` with this exact content:

```python
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from selective_inference_sim.data import generate_gaussian_linear_data
from selective_inference_sim.protocols import InferenceResult, naive_inference, sample_split_inference


def _result_row(
    *,
    experiment: str,
    method_result: InferenceResult,
    n: int,
    p: int,
    rep: int,
    alpha: float,
    effect_size: float | None = None,
) -> dict[str, int | float | str | bool | None]:
    return {
        "experiment": experiment,
        "method": method_result.method,
        "n": n,
        "p": p,
        "rep": rep,
        "feature_index": method_result.feature_index,
        "p_value": method_result.p_value,
        "rejected": method_result.p_value <= alpha,
        "exploration_n": method_result.exploration_n,
        "inference_n": method_result.inference_n,
        "effect_size": effect_size,
    }


def run_null_experiment(
    *,
    n: int,
    p_values: Sequence[int],
    reps: int,
    alpha: float,
    seed: int,
    exploration_fraction: float = 0.5,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, int | float | str | bool | None]] = []

    for p in p_values:
        for rep in range(reps):
            data_seed = int(rng.integers(0, np.iinfo(np.int32).max))
            split_seed = int(rng.integers(0, np.iinfo(np.int32).max))
            data = generate_gaussian_linear_data(n=n, p=p, rng=np.random.default_rng(data_seed))

            rows.append(
                _result_row(
                    experiment="null",
                    method_result=naive_inference(data),
                    n=n,
                    p=p,
                    rep=rep,
                    alpha=alpha,
                )
            )
            rows.append(
                _result_row(
                    experiment="null",
                    method_result=sample_split_inference(
                        data,
                        exploration_fraction=exploration_fraction,
                        rng=np.random.default_rng(split_seed),
                    ),
                    n=n,
                    p=p,
                    rep=rep,
                    alpha=alpha,
                )
            )

    result = pd.DataFrame(rows)
    return result.drop(columns=["effect_size"])


def run_power_experiment(
    *,
    n: int,
    p: int,
    effect_sizes: Sequence[float],
    reps: int,
    alpha: float,
    seed: int,
    exploration_fraction: float = 0.5,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, int | float | str | bool | None]] = []

    for effect_size in effect_sizes:
        for rep in range(reps):
            data_seed = int(rng.integers(0, np.iinfo(np.int32).max))
            split_seed = int(rng.integers(0, np.iinfo(np.int32).max))
            data = generate_gaussian_linear_data(
                n=n,
                p=p,
                nonzero_indices=(0,),
                effect_size=effect_size,
                rng=np.random.default_rng(data_seed),
            )

            rows.append(
                _result_row(
                    experiment="power",
                    method_result=naive_inference(data),
                    n=n,
                    p=p,
                    rep=rep,
                    alpha=alpha,
                    effect_size=effect_size,
                )
            )
            rows.append(
                _result_row(
                    experiment="power",
                    method_result=sample_split_inference(
                        data,
                        exploration_fraction=exploration_fraction,
                        rng=np.random.default_rng(split_seed),
                    ),
                    n=n,
                    p=p,
                    rep=rep,
                    alpha=alpha,
                    effect_size=effect_size,
                )
            )

    return pd.DataFrame(rows)
```

- [ ] **Step 4: Run experiment tests**

Run:

```bash
python3 -m pytest tests/test_experiments.py -v
```

Expected: `3 passed`.

- [ ] **Step 5: Run full tests**

Run:

```bash
python3 -m pytest -v
```

Expected: all tests pass.

- [ ] **Step 6: Commit experiments**

Run:

```bash
git add src/selective_inference_sim/experiments.py tests/test_experiments.py
git commit -m "Add repeated simulation experiments"
```

Expected: commit succeeds and includes only `experiments.py` and `test_experiments.py`.

---

### Task 7: Baseline Simulation Script and Figures

**Files:**
- Create: `scripts/run_baseline_simulation.py`

- [ ] **Step 1: Create simulation script**

Create `scripts/run_baseline_simulation.py` with this exact content:

```python
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from selective_inference_sim.experiments import run_null_experiment, run_power_experiment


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
        ax.plot(group[x_column], group[y_column], marker="o", label=method)
    ax.axhline(0.05, color="black", linestyle="--", linewidth=1, label="nominal 0.05")
    ax.set_xlabel(x_column)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260526)
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--alpha", type=float, default=0.05)
    args = parser.parse_args()

    tables_dir = Path("outputs/tables")
    figures_dir = Path("outputs/figures")
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    null_results = run_null_experiment(
        n=args.n,
        p_values=(5, 10, 25, 50, 100),
        reps=args.reps,
        alpha=args.alpha,
        seed=args.seed,
    )
    null_results.to_csv(tables_dir / "null_type1.csv", index=False)

    null_summary = (
        null_results.groupby(["method", "p"], as_index=False)
        .agg(type1_error=("rejected", "mean"), mean_p_value=("p_value", "mean"))
    )
    null_summary.to_csv(tables_dir / "null_type1_summary.csv", index=False)

    power_results = run_power_experiment(
        n=args.n,
        p=50,
        effect_sizes=(0.0, 0.1, 0.2, 0.3, 0.4),
        reps=args.reps,
        alpha=args.alpha,
        seed=args.seed + 1,
    )
    power_results.to_csv(tables_dir / "power.csv", index=False)

    power_summary = (
        power_results.groupby(["method", "effect_size"], as_index=False)
        .agg(power=("rejected", "mean"), mean_p_value=("p_value", "mean"))
    )
    power_summary.to_csv(tables_dir / "power_summary.csv", index=False)

    _plot_rate(
        null_summary,
        x_column="p",
        y_column="type1_error",
        output_path=figures_dir / "null_type1_by_p.png",
        ylabel="Empirical Type I error",
        title="Null false positive rate after hypothesis selection",
    )
    _plot_rate(
        power_summary,
        x_column="effect_size",
        y_column="power",
        output_path=figures_dir / "power_by_effect.png",
        ylabel="Empirical rejection rate",
        title="Power after hypothesis selection",
    )


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run script with a fast smoke setting**

Run:

```bash
python3 scripts/run_baseline_simulation.py --reps 10 --seed 20260526 --n 40
```

Expected: command exits with status 0 and creates:

```text
outputs/tables/null_type1.csv
outputs/tables/null_type1_summary.csv
outputs/tables/power.csv
outputs/tables/power_summary.csv
outputs/figures/null_type1_by_p.png
outputs/figures/power_by_effect.png
```

- [ ] **Step 3: Inspect summary tables**

Run:

```bash
python3 - <<'PY'
import pandas as pd

print(pd.read_csv("outputs/tables/null_type1_summary.csv"))
print(pd.read_csv("outputs/tables/power_summary.csv"))
PY
```

Expected: tables print with methods `naive` and `sample_split`.

- [ ] **Step 4: Add generated outputs to `.gitignore`**

Create `.gitignore` with this exact content:

```gitignore
.venv/
__pycache__/
.pytest_cache/
.ruff_cache/
*.egg-info/
outputs/tables/*.csv
outputs/figures/*.png
```

- [ ] **Step 5: Run checks**

Run:

```bash
python3 -m pytest -v
python3 -m ruff check src tests scripts
```

Expected: tests pass and ruff exits with status 0.

- [ ] **Step 6: Commit script**

Run:

```bash
git add scripts/run_baseline_simulation.py .gitignore
git commit -m "Add baseline simulation runner"
```

Expected: commit succeeds and includes only the script and `.gitignore`.

---

### Task 8: Baseline Theorem Note

**Files:**
- Create: `docs/theory/baseline_theorem.md`

- [ ] **Step 1: Write theorem note**

Create `docs/theory/baseline_theorem.md` with this exact content:

```markdown
# Baseline Theorem: Holdout Validity After Black-Box Selection

## Setup

Let \(D = (D_E, D_I)\), where \(D_E\) is an exploration sample and \(D_I\) is an independent inference sample. An AI-assisted analyst observes a transcript \(T_E\) computed only from \(D_E\), then selects a hypothesis

\[
\widehat{H} = A(T_E, U),
\]

where \(A\) may be stochastic, interactive, prompt-sensitive, or proprietary, and \(U\) denotes algorithmic randomness independent of \(D_I\).

For any fixed hypothesis \(h\), suppose the inference-sample test returns a p-value \(p_h(D_I)\) satisfying

\[
\Pr_h\{p_h(D_I) \le \alpha\} \le \alpha
\]

for every \(\alpha \in [0,1]\).

## Claim

The selected-hypothesis p-value

\[
p_{\widehat{H}}(D_I)
\]

is valid conditional on the selected hypothesis:

\[
\Pr_{\widehat{H}}\{p_{\widehat{H}}(D_I) \le \alpha \mid \widehat{H}\} \le \alpha.
\]

## Proof

Condition on the event \(\widehat{H}=h\). Because \(\widehat{H}\) is measurable with respect to the exploration transcript and the AI randomness, and because \(D_I\) is independent of both \(D_E\) and \(U\), the inference sample remains independent of the selection event. Therefore, conditional on \(\widehat{H}=h\), the random variable \(p_h(D_I)\) has the same null validity guarantee as it would have had if \(h\) were fixed before seeing any data:

\[
\Pr_h\{p_h(D_I) \le \alpha \mid \widehat{H}=h\}
= \Pr_h\{p_h(D_I) \le \alpha\}
\le \alpha.
\]

Since this holds for every selected hypothesis \(h\), it also holds for \(\widehat{H}\).

## Interpretation

This theorem is deliberately simple. It says that any LLM-assisted hypothesis generator can be treated as a black-box selector if its data access is restricted to an exploration sample and final inference is performed on an untouched inference sample.

The theorem is a baseline, not the final methodological contribution. Its weakness is statistical inefficiency: only part of the data is used for final inference. The next methodological target is to recover power through randomized transcripts, data carving, or sequential error-control methods.
```

- [ ] **Step 2: Run markdown sanity checks**

Run:

```bash
python3 - <<'PY'
from pathlib import Path

path = Path("docs/theory/baseline_theorem.md")
text = path.read_text()
for token in ("TB" + "D", "TO" + "DO"):
    assert token not in text
assert "Baseline Theorem" in text
assert "sample" in text
print(f"{path}: {len(text.split())} words")
PY
```

Expected: command prints word count and exits with status 0.

- [ ] **Step 3: Commit theorem note**

Run:

```bash
git add docs/theory/baseline_theorem.md
git commit -m "Add holdout validity theorem note"
```

Expected: commit succeeds and includes only `docs/theory/baseline_theorem.md`.

---

### Task 9: Final Verification for Milestone 1

**Files:**
- Verify: all files created in Tasks 1-8.

- [ ] **Step 1: Run full test suite**

Run:

```bash
python3 -m pytest -v
```

Expected: all tests pass.

- [ ] **Step 2: Run ruff**

Run:

```bash
python3 -m ruff check src tests scripts
```

Expected: exit status 0.

- [ ] **Step 3: Run reproducibility smoke simulation**

Run:

```bash
python3 scripts/run_baseline_simulation.py --reps 100 --seed 20260526 --n 80
```

Expected: command exits with status 0 and writes fresh CSV/PNG outputs under `outputs/`.

- [ ] **Step 4: Verify the expected failure pattern appears**

Run:

```bash
python3 - <<'PY'
import pandas as pd

summary = pd.read_csv("outputs/tables/null_type1_summary.csv")
wide = summary.pivot(index="p", columns="method", values="type1_error")
print(wide)
assert set(wide.columns) == {"naive", "sample_split"}
assert wide.loc[100, "naive"] > 0.05
assert wide.loc[100, "sample_split"] < 0.15
PY
```

Expected: table prints; assertions pass. The sample-split threshold is loose because this is a 100-rep smoke run, not the final paper run.

- [ ] **Step 5: Check git status**

Run:

```bash
git status -sb
```

Expected: no tracked source changes. Ignored simulation outputs may exist under `outputs/`.

- [ ] **Step 6: Push commits**

Run:

```bash
git push
```

Expected: all milestone commits push to `origin/main`.

---

## Spec Coverage Self-Review

- Formal problem statement: covered by `docs/theory/baseline_theorem.md` and package naming.
- Proof of black-box sample-split Type I error control: covered by Task 8.
- Simulation showing naive p-value inflation: covered by Tasks 6, 7, and 9.
- Simulation showing corrected inference preserves nominal error: covered by sample-split protocol and final smoke check.
- Decision between randomized transcript inference and online FDR: intentionally deferred until Milestone 1 results exist; this plan creates the evidence needed for that decision.

## Plan Integrity Self-Review

Each file creation step includes concrete file content, and each verification step includes an exact command with expected output.

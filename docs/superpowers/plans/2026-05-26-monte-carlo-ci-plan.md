# Monte Carlo Confidence Intervals Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add Monte Carlo confidence intervals to empirical Type I error and power summaries.

**Architecture:** Add a focused `summaries.py` module that computes Wilson binomial intervals for rejection rates and returns tidy pandas summaries. Update the baseline simulation runner to use that module for CSV outputs and error-bar plots.

**Tech Stack:** Python 3.11, NumPy, SciPy, pandas, matplotlib, pytest, ruff.

---

## File Structure

- Create `src/selective_inference_sim/summaries.py`: Wilson interval and grouped rejection-rate summaries.
- Create `tests/test_summaries.py`: tests for interval behavior and summary schema.
- Modify `scripts/run_baseline_simulation.py`: use summary helper and plot confidence intervals.
- Modify `README.md`: document that summary CSVs include Monte Carlo confidence intervals.

---

### Task 1: Summary Utilities

**Files:**
- Create: `src/selective_inference_sim/summaries.py`
- Create: `tests/test_summaries.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_summaries.py` with tests for:

```python
import pandas as pd

from selective_inference_sim.summaries import binomial_wilson_interval, summarize_rejection_rates


def test_binomial_wilson_interval_centers_reasonable_half_rate():
    low, high = binomial_wilson_interval(successes=50, trials=100, confidence=0.95)

    assert 0.40 < low < 0.42
    assert 0.58 < high < 0.60


def test_binomial_wilson_interval_handles_zero_successes():
    low, high = binomial_wilson_interval(successes=0, trials=100, confidence=0.95)

    assert low == 0.0
    assert 0.03 < high < 0.04


def test_summarize_rejection_rates_adds_reps_and_ci_columns():
    results = pd.DataFrame(
        {
            "method": ["naive", "naive", "split", "split"],
            "p": [10, 10, 10, 10],
            "rejected": [True, False, False, False],
            "p_value": [0.01, 0.7, 0.4, 0.9],
        }
    )

    summary = summarize_rejection_rates(
        results,
        group_columns=("method", "p"),
        rate_column="type1_error",
    )

    assert set(summary.columns) == {
        "method",
        "p",
        "reps",
        "type1_error",
        "type1_error_ci_low",
        "type1_error_ci_high",
        "mean_p_value",
    }
    assert summary.loc[summary["method"] == "naive", "type1_error"].iloc[0] == 0.5
    assert summary.loc[summary["method"] == "split", "type1_error"].iloc[0] == 0.0
```

- [ ] **Step 2: Verify tests fail**

Run:

```bash
/opt/homebrew/bin/python3.11 -m pytest tests/test_summaries.py -v
```

Expected: import error for `selective_inference_sim.summaries`.

- [ ] **Step 3: Implement summary utilities**

Create `src/selective_inference_sim/summaries.py` with the functions named in the test. Use Wilson score intervals with `scipy.stats.norm.ppf`.

- [ ] **Step 4: Verify tests pass**

Run:

```bash
/opt/homebrew/bin/python3.11 -m pytest tests/test_summaries.py -v
```

Expected: all tests in `tests/test_summaries.py` pass.

---

### Task 2: Runner Integration

**Files:**
- Modify: `scripts/run_baseline_simulation.py`
- Modify: `README.md`

- [ ] **Step 1: Update runner to call `summarize_rejection_rates`**

Replace manual `groupby(...).agg(...)` summaries with:

```python
null_summary = summarize_rejection_rates(
    null_results,
    group_columns=("method", "p"),
    rate_column="type1_error",
)
power_summary = summarize_rejection_rates(
    power_results,
    group_columns=("method", "effect_size"),
    rate_column="power",
)
```

- [ ] **Step 2: Update plots to show error bars**

Modify `_plot_rate` to read lower/upper interval columns based on `y_column`, then call `ax.errorbar(...)`.

- [ ] **Step 3: Update README**

Add one sentence: "Summary CSV files include Wilson 95% Monte Carlo confidence intervals for rejection-rate estimates."

- [ ] **Step 4: Verify runner smoke test**

Run:

```bash
/opt/homebrew/bin/python3.11 scripts/run_baseline_simulation.py --reps 100 --seed 20260526 --n 80
```

Expected: summary CSVs include `*_ci_low` and `*_ci_high` columns.

---

### Task 3: Verification and Commit

- [ ] **Step 1: Run full tests**

Run:

```bash
/opt/homebrew/bin/python3.11 -m pytest -v
```

Expected: all tests pass.

- [ ] **Step 2: Run ruff**

Run:

```bash
/opt/homebrew/bin/python3.11 -m ruff check src tests scripts
```

Expected: no lint failures.

- [ ] **Step 3: Commit the CI milestone**

Run:

```bash
git add src/selective_inference_sim/summaries.py tests/test_summaries.py scripts/run_baseline_simulation.py README.md docs/superpowers/plans/2026-05-26-monte-carlo-ci-plan.md
git commit -m "Add Monte Carlo confidence interval summaries"
```

Expected: commit succeeds with only those intended files.

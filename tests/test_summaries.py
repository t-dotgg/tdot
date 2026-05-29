import pandas as pd

from selective_inference_sim.summaries import (
    binomial_wilson_interval,
    summarize_rejection_rates,
    summarize_selection_accuracy,
    summarize_true_signal_rejections,
)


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


def test_summarize_selection_accuracy_reports_selected_signal_rate():
    results = pd.DataFrame(
        {
            "method": ["a", "a", "a", "b"],
            "selected_is_signal": [True, False, True, False],
        }
    )

    summary = summarize_selection_accuracy(results, group_columns=("method",))

    assert summary.loc[summary["method"] == "a", "selection_accuracy"].iloc[0] == 2 / 3
    assert summary.loc[summary["method"] == "b", "selection_accuracy"].iloc[0] == 0.0


def test_summarize_true_signal_rejections_requires_selection_and_rejection():
    results = pd.DataFrame(
        {
            "method": ["a", "a", "a", "a"],
            "selected_is_signal": [True, True, False, False],
            "rejected": [True, False, True, False],
        }
    )

    summary = summarize_true_signal_rejections(results, group_columns=("method",))

    assert summary["true_signal_rejection"].iloc[0] == 0.25

import pandas as pd

from selective_inference_sim.correlated_experiments import (
    run_correlated_synthetic_null_experiment,
    run_correlated_synthetic_power_experiment,
)
from selective_inference_sim.summaries import summarize_selection_accuracy


def test_correlated_null_experiment_schema_and_methods():
    result = run_correlated_synthetic_null_experiment(
        covariance_kinds=("ar1",),
        p=6,
        reps=2,
        jobs=1,
        alpha=0.05,
        seed=42,
        outer_nodes=9,
        hermite_nodes=7,
    )

    assert isinstance(result, pd.DataFrame)
    assert set(result["method"]) == {
        "naive",
        "sample_split",
        "randomized_transcript_conditional_quadrature",
        "repeated_transcript_conditional_quadrature",
    }
    assert set(result["covariance_kind"]) == {"ar1"}
    assert set(result["experiment"]) == {"correlated_null"}
    assert result.shape[0] == 10


def test_correlated_power_experiment_tracks_signal_selection():
    result = run_correlated_synthetic_power_experiment(
        covariance_kinds=("block",),
        p=6,
        effect_sizes=(0.0, 2.0),
        reps=2,
        jobs=1,
        alpha=0.05,
        seed=12,
        outer_nodes=9,
        hermite_nodes=7,
    )

    assert set(result["experiment"]) == {"correlated_power"}
    assert set(result["effect_size"]) == {0.0, 2.0}
    assert result["selected_is_signal"].notna().all()
    assert result.shape[0] == 20


def test_selection_accuracy_summary_counts_signal_selection():
    result = run_correlated_synthetic_power_experiment(
        covariance_kinds=("block",),
        p=6,
        effect_sizes=(2.0,),
        reps=3,
        jobs=1,
        alpha=0.05,
        seed=12,
        outer_nodes=9,
        hermite_nodes=7,
    )

    summary = summarize_selection_accuracy(
        result,
        group_columns=("covariance_kind", "method", "effect_size"),
    )

    assert set(summary.columns) == {
        "covariance_kind",
        "method",
        "effect_size",
        "reps",
        "selection_accuracy",
        "selection_accuracy_ci_low",
        "selection_accuracy_ci_high",
    }
    assert summary["selection_accuracy"].between(0.0, 1.0).all()

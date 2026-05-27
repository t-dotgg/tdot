import pandas as pd

from selective_inference_sim.correlated_experiments import (
    run_correlated_synthetic_null_experiment,
    run_correlated_synthetic_power_experiment,
)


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

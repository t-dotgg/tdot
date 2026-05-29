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

import pandas as pd

from selective_inference_sim.deterministic_experiments import (
    _split_repetition_counts,
    run_deterministic_transcript_null_experiment,
    run_deterministic_transcript_power_experiment,
    run_parallel_deterministic_transcript_null_experiment,
    run_parallel_deterministic_transcript_power_experiment,
)


def test_split_repetition_counts_balances_reps_across_jobs():
    assert _split_repetition_counts(reps=10, jobs=4) == (3, 3, 2, 2)
    assert _split_repetition_counts(reps=3, jobs=8) == (1, 1, 1)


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


def test_deterministic_null_experiment_can_use_custom_method_grid():
    result = run_deterministic_transcript_null_experiment(
        p_values=(3,),
        tau_values=(0.5, 1.0),
        transcript_counts=(3, 5),
        single_tau_values=(0.5,),
        repeated_configs=((1.0, 3), (1.0, 5)),
        reps=1,
        alpha=0.05,
        seed=44,
        outer_nodes=15,
        hermite_nodes=11,
    )

    assert result.shape[0] == 5
    single = result[result["method"] == "randomized_transcript_quadrature"]
    repeated = result[result["method"] == "repeated_transcript_quadrature"]
    assert single["tau"].tolist() == [0.5]
    assert set(zip(repeated["tau"], repeated["transcript_count"], strict=True)) == {
        (1.0, 3),
        (1.0, 5),
    }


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


def test_parallel_null_experiment_is_reproducible_and_keeps_rep_indices():
    first = run_parallel_deterministic_transcript_null_experiment(
        p_values=(4,),
        tau_values=(1.0,),
        transcript_counts=(3,),
        reps=4,
        jobs=2,
        alpha=0.05,
        seed=91,
        outer_nodes=15,
        hermite_nodes=11,
    )
    second = run_parallel_deterministic_transcript_null_experiment(
        p_values=(4,),
        tau_values=(1.0,),
        transcript_counts=(3,),
        reps=4,
        jobs=2,
        alpha=0.05,
        seed=91,
        outer_nodes=15,
        hermite_nodes=11,
    )

    pd.testing.assert_frame_equal(first, second)
    assert set(first["rep"]) == {0, 1, 2, 3}
    assert first.shape[0] == 16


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


def test_parallel_power_experiment_jobs_one_matches_sequential():
    sequential = run_deterministic_transcript_power_experiment(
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
    parallel = run_parallel_deterministic_transcript_power_experiment(
        p=5,
        effect_sizes=(0.0, 2.0),
        tau_values=(0.8,),
        transcript_counts=(3,),
        reps=2,
        jobs=1,
        alpha=0.05,
        seed=12,
        outer_nodes=15,
        hermite_nodes=11,
    )

    pd.testing.assert_frame_equal(sequential, parallel)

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

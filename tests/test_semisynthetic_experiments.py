from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from selective_inference_sim.semisynthetic_experiments import (
    estimate_shrunk_correlation,
    run_semisynthetic_correlated_experiment,
    select_top_variable_genes,
)


def _expression_matrix() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "low": [1.0, 1.1, 1.0, 1.1, 1.0, 1.1],
            "high": [0.0, 2.0, 4.0, 6.0, 8.0, 10.0],
            "medium": [3.0, 3.5, 2.5, 4.0, 2.0, 4.5],
            "inverse": [10.0, 8.0, 6.0, 4.0, 2.0, 0.0],
        },
        index=pd.Index([f"s{i}" for i in range(6)], name="sample_id"),
    )


def test_select_top_variable_genes_keeps_highest_variance_columns():
    selected = select_top_variable_genes(_expression_matrix(), p=2)

    assert list(selected.columns) == ["high", "inverse"]


def test_estimate_shrunk_correlation_has_unit_diagonal_and_shrinks_off_diagonal():
    matrix = _expression_matrix()[["high", "inverse", "medium"]]

    unshrunk = estimate_shrunk_correlation(matrix, shrinkage=0.0)
    shrunk = estimate_shrunk_correlation(matrix, shrinkage=0.25)

    assert np.diag(shrunk).tolist() == pytest.approx([1.0, 1.0, 1.0])
    assert abs(shrunk[0, 1]) < abs(unshrunk[0, 1])
    assert np.linalg.eigvalsh(shrunk).min() > 0.0


def test_run_semisynthetic_correlated_experiment_returns_expected_method_rows():
    results = run_semisynthetic_correlated_experiment(
        _expression_matrix(),
        p=3,
        effect_sizes=(0.0, 1.5),
        reps=2,
        alpha=0.05,
        seed=123,
        shrinkage=0.2,
        signal_gene="high",
        single_tau_values=(0.5,),
        repeated_configs=((0.5, 3),),
        outer_nodes=7,
        hermite_nodes=5,
    )

    assert set(results["experiment"]) == {"gdc_semisynthetic"}
    assert set(results["method"]) == {
        "naive",
        "sample_split",
        "randomized_transcript_conditional_quadrature",
        "repeated_transcript_conditional_quadrature",
    }
    assert set(results["effect_size"]) == {0.0, 1.5}
    assert results.groupby(["effect_size", "method"]).size().nunique() == 1
    assert results["selected_is_signal"].dtype == bool

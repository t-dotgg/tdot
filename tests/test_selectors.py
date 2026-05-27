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

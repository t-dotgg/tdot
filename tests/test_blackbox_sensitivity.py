import numpy as np

from selective_inference_sim.blackbox_sensitivity import (
    bounded_confidence_sensitivity,
    bounded_perturbation_sensitivity,
)

NODE_ESTIMATES = (
    {
        "candidate_value": -6.196773353931867,
        "draws": 40,
        "selection_count": 0,
    },
    {
        "candidate_value": 0.0,
        "draws": 80,
        "selection_count": 12,
    },
    {
        "candidate_value": 6.196773353931867,
        "draws": 40,
        "selection_count": 40,
    },
)


def test_bounded_confidence_sensitivity_widens_with_confidence_level():
    statistics = np.array([1.5, -0.2], dtype=np.float64)

    rows = bounded_confidence_sensitivity(
        statistics,
        feature_names=("gene_a", "gene_b"),
        selected_feature="gene_a",
        node_estimates=NODE_ESTIMATES,
        confidence_levels=(0.8, 0.95),
        integration_bound=8.0,
    )

    low_conf, high_conf = rows
    assert low_conf.analysis_type == "confidence"
    assert high_conf.analysis_type == "confidence"
    assert low_conf.level == 0.8
    assert high_conf.level == 0.95
    assert high_conf.p_lower <= low_conf.p_lower
    assert high_conf.p_upper >= low_conf.p_upper
    assert 0.0 <= high_conf.p_lower <= high_conf.p_value <= high_conf.p_upper <= 1.0


def test_bounded_perturbation_sensitivity_widens_with_relative_delta():
    statistics = np.array([1.5, -0.2], dtype=np.float64)

    rows = bounded_perturbation_sensitivity(
        statistics,
        feature_names=("gene_a", "gene_b"),
        selected_feature="gene_a",
        node_estimates=NODE_ESTIMATES,
        perturbations=(0.05, 0.2),
        integration_bound=8.0,
    )

    small_delta, large_delta = rows
    assert small_delta.analysis_type == "perturbation"
    assert large_delta.analysis_type == "perturbation"
    assert small_delta.level == 0.05
    assert large_delta.level == 0.2
    assert large_delta.p_lower <= small_delta.p_lower
    assert large_delta.p_upper >= small_delta.p_upper
    assert 0.0 <= large_delta.p_lower <= large_delta.p_value <= large_delta.p_upper <= 1.0

import numpy as np

from selective_inference_sim.data import generate_gaussian_linear_data
from selective_inference_sim.protocols import (
    InferenceResult,
    naive_inference,
    sample_split_inference,
)


def test_naive_inference_returns_selected_feature_and_p_value():
    data = generate_gaussian_linear_data(n=40, p=4, rng=np.random.default_rng(10))

    result = naive_inference(data)

    assert isinstance(result, InferenceResult)
    assert result.method == "naive"
    assert 0 <= result.feature_index < 4
    assert 0.0 <= result.p_value <= 1.0
    assert result.exploration_n == 40
    assert result.inference_n == 40


def test_sample_split_inference_uses_disjoint_sample_sizes():
    data = generate_gaussian_linear_data(n=50, p=4, rng=np.random.default_rng(11))

    result = sample_split_inference(data, exploration_fraction=0.6, rng=np.random.default_rng(12))

    assert isinstance(result, InferenceResult)
    assert result.method == "sample_split"
    assert 0 <= result.feature_index < 4
    assert 0.0 <= result.p_value <= 1.0
    assert result.exploration_n == 30
    assert result.inference_n == 20


def test_sample_split_inference_is_deterministic_with_same_split_seed():
    data = generate_gaussian_linear_data(n=50, p=4, rng=np.random.default_rng(11))

    first = sample_split_inference(data, exploration_fraction=0.6, rng=np.random.default_rng(99))
    second = sample_split_inference(data, exploration_fraction=0.6, rng=np.random.default_rng(99))

    assert first == second

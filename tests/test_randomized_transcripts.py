import numpy as np
import pytest

from selective_inference_sim.randomized_transcripts import (
    ConditionalPValueResult,
    GaussianInferenceResult,
    conditional_selective_p_value,
    gaussian_naive_inference,
    gaussian_sample_split_inference,
    randomized_transcript_inference,
    select_randomized_transcript,
)


def test_select_randomized_transcript_is_deterministic_with_seed():
    statistics = np.array([0.1, 0.4, -0.2], dtype=np.float64)

    first = select_randomized_transcript(statistics, tau=0.5, rng=np.random.default_rng(11))
    second = select_randomized_transcript(statistics, tau=0.5, rng=np.random.default_rng(11))

    assert first.feature_index == second.feature_index
    np.testing.assert_allclose(first.transcript, second.transcript)
    np.testing.assert_allclose(first.noise, second.noise)
    assert 0 <= first.feature_index < 3
    assert first.transcript.shape == (3,)
    assert first.noise.shape == (3,)


def test_select_randomized_transcript_rejects_invalid_tau():
    statistics = np.array([0.1, 0.4], dtype=np.float64)

    with pytest.raises(ValueError, match="tau must be positive"):
        select_randomized_transcript(statistics, tau=0.0, rng=np.random.default_rng(1))


def test_conditional_selective_p_value_is_bounded_and_deterministic():
    statistics = np.array([1.4, 0.2, -0.1], dtype=np.float64)

    first = conditional_selective_p_value(
        statistics,
        selected_index=0,
        tau=0.8,
        rng=np.random.default_rng(101),
        target_acceptances=80,
        batch_size=500,
        max_draws=10_000,
    )
    second = conditional_selective_p_value(
        statistics,
        selected_index=0,
        tau=0.8,
        rng=np.random.default_rng(101),
        target_acceptances=80,
        batch_size=500,
        max_draws=10_000,
    )

    assert isinstance(first, ConditionalPValueResult)
    assert first == second
    assert 0.0 <= first.p_value <= 1.0
    assert first.accepted_draws >= 80
    assert first.total_draws >= first.accepted_draws


def test_conditional_selective_p_value_rejects_bad_selected_index():
    statistics = np.array([1.0, 0.0], dtype=np.float64)

    with pytest.raises(ValueError, match="selected_index must be inside"):
        conditional_selective_p_value(
            statistics,
            selected_index=2,
            tau=0.5,
            rng=np.random.default_rng(4),
        )


def test_gaussian_inference_methods_return_valid_results():
    statistics = np.array([1.2, 0.1, -0.3], dtype=np.float64)
    selection_statistics = np.array([0.2, 1.0, -0.1], dtype=np.float64)
    inference_statistics = np.array([0.4, 1.1, -0.6], dtype=np.float64)

    naive = gaussian_naive_inference(statistics)
    split = gaussian_sample_split_inference(selection_statistics, inference_statistics)
    randomized = randomized_transcript_inference(
        statistics,
        tau=0.8,
        rng=np.random.default_rng(12),
        target_acceptances=50,
        batch_size=400,
        max_draws=10_000,
    )

    assert isinstance(naive, GaussianInferenceResult)
    assert naive.method == "naive"
    assert split.method == "sample_split"
    assert randomized.method == "randomized_transcript"
    assert 0.0 <= naive.p_value <= 1.0
    assert 0.0 <= split.p_value <= 1.0
    assert 0.0 <= randomized.p_value <= 1.0
    assert randomized.mc_accepted is not None
    assert randomized.mc_total is not None

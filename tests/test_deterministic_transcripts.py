import numpy as np
import pytest

from selective_inference_sim.deterministic_transcripts import (
    DeterministicPValueResult,
    GaussianInferenceResult,
    _single_transcript_selection_probability,
    plurality_selection_probability,
    randomized_transcript_conditional_quadrature_p_value,
    randomized_transcript_quadrature_inference,
    randomized_transcript_quadrature_p_value,
    repeated_transcript_conditional_quadrature_p_value,
    repeated_transcript_quadrature_inference,
    repeated_transcript_quadrature_p_value,
    single_transcript_winner_probabilities,
)


def test_single_transcript_winner_probabilities_are_symmetric():
    statistics = np.zeros(4, dtype=np.float64)

    probabilities = single_transcript_winner_probabilities(
        statistics,
        tau=1.0,
        hermite_nodes=25,
    )

    np.testing.assert_allclose(probabilities, np.full(4, 0.25), atol=2e-4)
    assert probabilities.sum() == pytest.approx(1.0, abs=2e-4)


def test_single_transcript_winner_probabilities_favor_larger_statistic():
    statistics = np.array([2.0, 0.0, -1.0], dtype=np.float64)

    probabilities = single_transcript_winner_probabilities(
        statistics,
        tau=0.8,
        hermite_nodes=31,
    )

    assert probabilities[0] > probabilities[1] > probabilities[2]
    assert probabilities.sum() == pytest.approx(1.0, abs=2e-4)


def test_single_transcript_selection_probability_matches_probability_vector():
    statistics = np.array([1.8, 0.7, -0.4, 0.1], dtype=np.float64)

    probabilities = single_transcript_winner_probabilities(
        statistics,
        tau=0.7,
        hermite_nodes=25,
    )
    selected_probability = _single_transcript_selection_probability(
        statistics,
        selected_index=0,
        tau=0.7,
        hermite_nodes=25,
    )

    assert selected_probability == pytest.approx(probabilities[0], abs=1e-8)


def test_plurality_selection_probability_matches_one_transcript_probability():
    probabilities = np.array([0.2, 0.5, 0.3], dtype=np.float64)

    assert plurality_selection_probability(
        probabilities,
        selected_index=1,
        transcript_count=1,
    ) == pytest.approx(0.5)


def test_plurality_selection_probability_uses_smallest_index_tie_break():
    probabilities = np.array([0.5, 0.5], dtype=np.float64)

    first = plurality_selection_probability(probabilities, selected_index=0, transcript_count=2)
    second = plurality_selection_probability(probabilities, selected_index=1, transcript_count=2)

    assert first == pytest.approx(0.75)
    assert second == pytest.approx(0.25)


def test_randomized_transcript_quadrature_p_value_is_bounded():
    statistics = np.array([1.1, 0.2, -0.4], dtype=np.float64)

    result = randomized_transcript_quadrature_p_value(
        statistics,
        selected_index=0,
        tau=1.0,
        outer_nodes=31,
        hermite_nodes=25,
    )

    assert isinstance(result, DeterministicPValueResult)
    assert result.method == "randomized_transcript_quadrature"
    assert 0.0 <= result.p_value <= 1.0
    assert result.denominator > 0.0
    assert result.numerator <= result.denominator


def test_randomized_conditional_quadrature_matches_standard_normal_case():
    statistics = np.array([1.1, 0.2, -0.4], dtype=np.float64)

    standard = randomized_transcript_quadrature_p_value(
        statistics,
        selected_index=0,
        tau=1.0,
        outer_nodes=31,
        hermite_nodes=25,
    )
    conditional = randomized_transcript_conditional_quadrature_p_value(
        statistics,
        selected_index=0,
        tau=1.0,
        conditional_mean=0.0,
        conditional_sd=1.0,
        outer_nodes=31,
        hermite_nodes=25,
    )

    assert conditional.p_value == pytest.approx(standard.p_value)


def test_repeated_transcript_quadrature_p_value_is_bounded():
    statistics = np.array([1.1, 0.2, -0.4], dtype=np.float64)

    result = repeated_transcript_quadrature_p_value(
        statistics,
        selected_index=0,
        tau=1.0,
        transcript_count=3,
        outer_nodes=25,
        hermite_nodes=21,
    )

    assert isinstance(result, DeterministicPValueResult)
    assert result.method == "repeated_transcript_quadrature"
    assert 0.0 <= result.p_value <= 1.0
    assert result.denominator > 0.0
    assert result.numerator <= result.denominator


def test_repeated_conditional_quadrature_p_value_is_bounded():
    statistics = np.array([1.1, 0.2, -0.4], dtype=np.float64)

    result = repeated_transcript_conditional_quadrature_p_value(
        statistics,
        selected_index=0,
        tau=1.0,
        transcript_count=3,
        conditional_mean=0.1,
        conditional_sd=0.9,
        outer_nodes=25,
        hermite_nodes=21,
    )

    assert isinstance(result, DeterministicPValueResult)
    assert result.method == "repeated_transcript_conditional_quadrature"
    assert 0.0 <= result.p_value <= 1.0
    assert result.denominator > 0.0
    assert result.numerator <= result.denominator


def test_quadrature_inference_wrappers_return_gaussian_results():
    statistics = np.array([1.2, 0.1, -0.3], dtype=np.float64)

    single = randomized_transcript_quadrature_inference(
        statistics,
        tau=0.8,
        rng=np.random.default_rng(12),
        outer_nodes=25,
        hermite_nodes=21,
    )
    repeated = repeated_transcript_quadrature_inference(
        statistics,
        tau=0.8,
        transcript_count=3,
        rng=np.random.default_rng(12),
        outer_nodes=21,
        hermite_nodes=17,
    )

    assert isinstance(single, GaussianInferenceResult)
    assert isinstance(repeated, GaussianInferenceResult)
    assert single.method == "randomized_transcript_quadrature"
    assert repeated.method == "repeated_transcript_quadrature"
    assert 0.0 <= single.p_value <= 1.0
    assert 0.0 <= repeated.p_value <= 1.0

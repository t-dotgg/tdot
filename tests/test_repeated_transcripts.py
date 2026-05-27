import numpy as np
import pytest

from selective_inference_sim.randomized_transcripts import (
    ConditionalPValueResult,
    GaussianInferenceResult,
)
from selective_inference_sim.repeated_transcripts import (
    RepeatedSelectionResult,
    aggregate_plurality_winner,
    conditional_repeated_selective_p_value,
    repeated_randomized_transcript_inference,
    select_repeated_randomized_transcripts,
)


def test_aggregate_plurality_winner_breaks_ties_by_smallest_index():
    winner, counts = aggregate_plurality_winner(np.array([2, 1, 2, 1]), p=4)

    assert winner == 1
    np.testing.assert_array_equal(counts, np.array([0, 2, 2, 0]))


def test_repeated_selection_is_deterministic_with_seed():
    statistics = np.array([0.1, 0.4, -0.2], dtype=np.float64)

    first = select_repeated_randomized_transcripts(
        statistics,
        tau=0.5,
        transcript_count=7,
        rng=np.random.default_rng(11),
    )
    second = select_repeated_randomized_transcripts(
        statistics,
        tau=0.5,
        transcript_count=7,
        rng=np.random.default_rng(11),
    )

    assert isinstance(first, RepeatedSelectionResult)
    assert first.feature_index == second.feature_index
    np.testing.assert_array_equal(first.transcript_winners, second.transcript_winners)
    np.testing.assert_array_equal(first.selection_counts, second.selection_counts)
    assert first.transcript_count == 7
    assert first.selection_share == pytest.approx(first.selected_count / 7)


def test_repeated_selection_rejects_invalid_transcript_count():
    statistics = np.array([0.1, 0.4], dtype=np.float64)

    with pytest.raises(ValueError, match="transcript_count must be at least 1"):
        select_repeated_randomized_transcripts(
            statistics,
            tau=0.5,
            transcript_count=0,
            rng=np.random.default_rng(1),
        )


def test_conditional_repeated_selective_p_value_is_bounded_and_deterministic():
    statistics = np.array([1.2, 0.1, -0.4], dtype=np.float64)

    first = conditional_repeated_selective_p_value(
        statistics,
        selected_index=0,
        tau=0.8,
        transcript_count=5,
        rng=np.random.default_rng(101),
        target_acceptances=50,
        batch_size=400,
        max_draws=10_000,
    )
    second = conditional_repeated_selective_p_value(
        statistics,
        selected_index=0,
        tau=0.8,
        transcript_count=5,
        rng=np.random.default_rng(101),
        target_acceptances=50,
        batch_size=400,
        max_draws=10_000,
    )

    assert isinstance(first, ConditionalPValueResult)
    assert first == second
    assert 0.0 <= first.p_value <= 1.0
    assert first.accepted_draws >= 50
    assert first.total_draws >= first.accepted_draws


def test_repeated_randomized_transcript_inference_returns_valid_result():
    statistics = np.array([1.2, 0.1, -0.3], dtype=np.float64)

    result = repeated_randomized_transcript_inference(
        statistics,
        tau=0.8,
        transcript_count=5,
        rng=np.random.default_rng(12),
        target_acceptances=40,
        batch_size=400,
        max_draws=10_000,
    )

    assert isinstance(result, GaussianInferenceResult)
    assert result.method == "repeated_randomized_transcripts"
    assert 0 <= result.feature_index < 3
    assert 0.0 <= result.p_value <= 1.0
    assert result.tau == 0.8
    assert result.mc_accepted is not None
    assert result.mc_total is not None

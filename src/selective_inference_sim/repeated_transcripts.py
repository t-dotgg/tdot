from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from selective_inference_sim.randomized_transcripts import (
    ConditionalPValueResult,
    GaussianInferenceResult,
    _validate_statistics,
)


@dataclass(frozen=True)
class RepeatedSelectionResult:
    feature_index: int
    transcript_winners: NDArray[np.int64]
    selection_counts: NDArray[np.int64]
    selected_count: int
    transcript_count: int
    selection_share: float
    tau: float


def _validate_repeated_inputs(
    statistics: NDArray[np.float64],
    *,
    tau: float,
    transcript_count: int,
) -> None:
    _validate_statistics(statistics)
    if tau <= 0.0:
        raise ValueError("tau must be positive")
    if transcript_count < 1:
        raise ValueError("transcript_count must be at least 1")


def aggregate_plurality_winner(
    transcript_winners: NDArray[np.int64],
    *,
    p: int,
) -> tuple[int, NDArray[np.int64]]:
    if transcript_winners.ndim != 1:
        raise ValueError("transcript_winners must be one-dimensional")
    if p < 1:
        raise ValueError("p must be at least 1")
    if transcript_winners.shape[0] < 1:
        raise ValueError("transcript_winners must contain at least one entry")
    if np.any(transcript_winners < 0) or np.any(transcript_winners >= p):
        raise ValueError("transcript_winners contains an index outside 0..p-1")

    counts = np.bincount(transcript_winners, minlength=p).astype(np.int64)
    return int(np.argmax(counts)), counts


def select_repeated_randomized_transcripts(
    statistics: NDArray[np.float64],
    *,
    tau: float,
    transcript_count: int,
    rng: np.random.Generator,
) -> RepeatedSelectionResult:
    _validate_repeated_inputs(statistics, tau=tau, transcript_count=transcript_count)

    noise = rng.normal(loc=0.0, scale=tau, size=(transcript_count, statistics.shape[0]))
    transcripts = statistics[None, :] + noise
    transcript_winners = np.argmax(transcripts, axis=1).astype(np.int64)
    feature_index, selection_counts = aggregate_plurality_winner(
        transcript_winners,
        p=int(statistics.shape[0]),
    )
    selected_count = int(selection_counts[feature_index])
    return RepeatedSelectionResult(
        feature_index=feature_index,
        transcript_winners=transcript_winners,
        selection_counts=selection_counts,
        selected_count=selected_count,
        transcript_count=int(transcript_count),
        selection_share=float(selected_count / transcript_count),
        tau=float(tau),
    )


def conditional_repeated_selective_p_value(
    statistics: NDArray[np.float64],
    *,
    selected_index: int,
    tau: float,
    transcript_count: int,
    rng: np.random.Generator,
    target_acceptances: int = 2_000,
    batch_size: int = 20_000,
    max_draws: int = 2_000_000,
) -> ConditionalPValueResult:
    _validate_repeated_inputs(statistics, tau=tau, transcript_count=transcript_count)
    if selected_index < 0 or selected_index >= statistics.shape[0]:
        raise ValueError("selected_index must be inside the statistic vector")
    if target_acceptances < 1:
        raise ValueError("target_acceptances must be at least 1")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    if max_draws < batch_size:
        raise ValueError("max_draws must be at least batch_size")

    observed = float(statistics[selected_index])
    accepted: list[NDArray[np.float64]] = []
    accepted_count = 0
    total_draws = 0

    while accepted_count < target_acceptances and total_draws < max_draws:
        current_batch = min(batch_size, max_draws - total_draws)
        candidate_selected_stats = rng.normal(loc=0.0, scale=1.0, size=current_batch)
        noise = rng.normal(
            loc=0.0,
            scale=tau,
            size=(current_batch, transcript_count, statistics.shape[0]),
        )
        transcripts = statistics[None, None, :] + noise
        transcripts[:, :, selected_index] = (
            candidate_selected_stats[:, None] + noise[:, :, selected_index]
        )
        transcript_winners = np.argmax(transcripts, axis=2)
        aggregate_winners = np.empty(current_batch, dtype=np.int64)
        for row_index in range(current_batch):
            aggregate_winners[row_index], _ = aggregate_plurality_winner(
                transcript_winners[row_index],
                p=int(statistics.shape[0]),
            )
        accepted_batch = candidate_selected_stats[aggregate_winners == selected_index]

        if accepted_batch.size:
            accepted.append(accepted_batch.astype(np.float64))
            accepted_count += int(accepted_batch.size)
        total_draws += current_batch

    if accepted_count == 0:
        raise RuntimeError("no accepted conditional draws; increase max_draws or tau")

    accepted_values = np.concatenate(accepted)
    tail_count = int(np.sum(accepted_values >= observed))
    p_value = (tail_count + 1.0) / (accepted_values.shape[0] + 1.0)
    return ConditionalPValueResult(
        p_value=float(p_value),
        selected_index=selected_index,
        accepted_draws=int(accepted_values.shape[0]),
        total_draws=int(total_draws),
    )


def repeated_randomized_transcript_inference(
    statistics: NDArray[np.float64],
    *,
    tau: float,
    transcript_count: int,
    rng: np.random.Generator,
    target_acceptances: int = 2_000,
    batch_size: int = 20_000,
    max_draws: int = 2_000_000,
) -> GaussianInferenceResult:
    selection = select_repeated_randomized_transcripts(
        statistics,
        tau=tau,
        transcript_count=transcript_count,
        rng=rng,
    )
    p_value_result = conditional_repeated_selective_p_value(
        statistics,
        selected_index=selection.feature_index,
        tau=tau,
        transcript_count=transcript_count,
        rng=rng,
        target_acceptances=target_acceptances,
        batch_size=batch_size,
        max_draws=max_draws,
    )
    return GaussianInferenceResult(
        method="repeated_randomized_transcripts",
        feature_index=selection.feature_index,
        p_value=p_value_result.p_value,
        p=int(statistics.shape[0]),
        tau=float(tau),
        mc_accepted=p_value_result.accepted_draws,
        mc_total=p_value_result.total_draws,
    )

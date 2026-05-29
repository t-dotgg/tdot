from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from selective_inference_sim.gaussian_stats import one_sided_gaussian_p_value


@dataclass(frozen=True)
class RandomizedSelectionResult:
    feature_index: int
    transcript: NDArray[np.float64]
    noise: NDArray[np.float64]
    tau: float


@dataclass(frozen=True)
class ConditionalPValueResult:
    p_value: float
    selected_index: int
    accepted_draws: int
    total_draws: int


@dataclass(frozen=True)
class GaussianInferenceResult:
    method: str
    feature_index: int
    p_value: float
    p: int
    tau: float | None = None
    mc_accepted: int | None = None
    mc_total: int | None = None


def _validate_statistics(statistics: NDArray[np.float64], *, name: str = "statistics") -> None:
    if statistics.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if statistics.shape[0] < 1:
        raise ValueError(f"{name} must contain at least one entry")


def select_randomized_transcript(
    statistics: NDArray[np.float64],
    *,
    tau: float,
    rng: np.random.Generator,
) -> RandomizedSelectionResult:
    _validate_statistics(statistics)
    if tau <= 0.0:
        raise ValueError("tau must be positive")

    noise = rng.normal(loc=0.0, scale=tau, size=statistics.shape[0])
    transcript = statistics + noise
    feature_index = int(np.argmax(transcript))
    return RandomizedSelectionResult(
        feature_index=feature_index,
        transcript=transcript.astype(np.float64),
        noise=noise.astype(np.float64),
        tau=float(tau),
    )


def conditional_selective_p_value(
    statistics: NDArray[np.float64],
    *,
    selected_index: int,
    tau: float,
    rng: np.random.Generator,
    target_acceptances: int = 2_000,
    batch_size: int = 20_000,
    max_draws: int = 2_000_000,
) -> ConditionalPValueResult:
    _validate_statistics(statistics)
    if selected_index < 0 or selected_index >= statistics.shape[0]:
        raise ValueError("selected_index must be inside the statistic vector")
    if tau <= 0.0:
        raise ValueError("tau must be positive")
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
        noise = rng.normal(loc=0.0, scale=tau, size=(current_batch, statistics.shape[0]))
        transcripts = statistics[None, :] + noise
        transcripts[:, selected_index] = candidate_selected_stats + noise[:, selected_index]
        winners = np.argmax(transcripts, axis=1)
        accepted_batch = candidate_selected_stats[winners == selected_index]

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


def gaussian_naive_inference(statistics: NDArray[np.float64]) -> GaussianInferenceResult:
    _validate_statistics(statistics)
    feature_index = int(np.argmax(statistics))
    return GaussianInferenceResult(
        method="naive",
        feature_index=feature_index,
        p_value=one_sided_gaussian_p_value(float(statistics[feature_index])),
        p=int(statistics.shape[0]),
    )


def gaussian_sample_split_inference(
    selection_statistics: NDArray[np.float64],
    inference_statistics: NDArray[np.float64],
) -> GaussianInferenceResult:
    _validate_statistics(selection_statistics, name="selection_statistics")
    _validate_statistics(inference_statistics, name="inference_statistics")
    if selection_statistics.shape != inference_statistics.shape:
        raise ValueError("selection_statistics and inference_statistics must have the same shape")

    feature_index = int(np.argmax(selection_statistics))
    return GaussianInferenceResult(
        method="sample_split",
        feature_index=feature_index,
        p_value=one_sided_gaussian_p_value(float(inference_statistics[feature_index])),
        p=int(selection_statistics.shape[0]),
    )


def randomized_transcript_inference(
    statistics: NDArray[np.float64],
    *,
    tau: float,
    rng: np.random.Generator,
    target_acceptances: int = 2_000,
    batch_size: int = 20_000,
    max_draws: int = 2_000_000,
) -> GaussianInferenceResult:
    selection = select_randomized_transcript(statistics, tau=tau, rng=rng)
    p_value_result = conditional_selective_p_value(
        statistics,
        selected_index=selection.feature_index,
        tau=tau,
        rng=rng,
        target_acceptances=target_acceptances,
        batch_size=batch_size,
        max_draws=max_draws,
    )
    return GaussianInferenceResult(
        method="randomized_transcript",
        feature_index=selection.feature_index,
        p_value=p_value_result.p_value,
        p=int(statistics.shape[0]),
        tau=float(tau),
        mc_accepted=p_value_result.accepted_draws,
        mc_total=p_value_result.total_draws,
    )

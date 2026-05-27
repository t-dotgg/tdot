from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import factorial

import numpy as np
from numpy.polynomial.hermite import hermgauss
from numpy.polynomial.legendre import leggauss
from numpy.typing import NDArray
from scipy import special, stats

from selective_inference_sim.randomized_transcripts import (
    GaussianInferenceResult,
    _validate_statistics,
    select_randomized_transcript,
)
from selective_inference_sim.repeated_transcripts import select_repeated_randomized_transcripts


@dataclass(frozen=True)
class DeterministicPValueResult:
    method: str
    p_value: float
    selected_index: int
    numerator: float
    denominator: float
    outer_nodes: int
    hermite_nodes: int


def _validate_quadrature_inputs(
    statistics: NDArray[np.float64],
    *,
    selected_index: int,
    tau: float,
    outer_nodes: int,
    hermite_nodes: int,
) -> None:
    _validate_statistics(statistics)
    if selected_index < 0 or selected_index >= statistics.shape[0]:
        raise ValueError("selected_index must be inside the statistic vector")
    if tau <= 0.0:
        raise ValueError("tau must be positive")
    if outer_nodes < 5:
        raise ValueError("outer_nodes must be at least 5")
    if hermite_nodes < 5:
        raise ValueError("hermite_nodes must be at least 5")


@lru_cache(maxsize=None)
def _standard_normal_expectation_nodes(
    node_count: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    nodes, weights = hermgauss(node_count)
    return (
        np.sqrt(2.0) * nodes.astype(np.float64),
        (weights / np.sqrt(np.pi)).astype(np.float64),
    )


@lru_cache(maxsize=None)
def _legendre_nodes(node_count: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    nodes, weights = leggauss(node_count)
    return nodes.astype(np.float64), weights.astype(np.float64)


def single_transcript_winner_probabilities(
    statistics: NDArray[np.float64],
    *,
    tau: float,
    hermite_nodes: int = 31,
) -> NDArray[np.float64]:
    _validate_statistics(statistics)
    if tau <= 0.0:
        raise ValueError("tau must be positive")
    if hermite_nodes < 5:
        raise ValueError("hermite_nodes must be at least 5")

    p = int(statistics.shape[0])
    noise_nodes, noise_weights = _standard_normal_expectation_nodes(hermite_nodes)
    scaled_differences = (statistics[:, np.newaxis] - statistics[np.newaxis, :]) / tau
    log_terms = special.log_ndtr(
        noise_nodes[:, np.newaxis, np.newaxis] + scaled_differences[np.newaxis, :, :]
    )
    indices = np.arange(p)
    log_terms[:, indices, indices] = 0.0
    log_probability_terms = np.sum(log_terms, axis=2)
    log_weighted_terms = log_probability_terms + np.log(noise_weights)[:, np.newaxis]
    probabilities = np.exp(special.logsumexp(log_weighted_terms, axis=0))

    total = float(probabilities.sum())
    if total <= 0.0:
        raise RuntimeError("winner probability quadrature underflowed")
    return probabilities / total


def _single_transcript_selection_probability(
    statistics: NDArray[np.float64],
    *,
    selected_index: int,
    tau: float,
    hermite_nodes: int = 31,
) -> float:
    _validate_statistics(statistics)
    if selected_index < 0 or selected_index >= statistics.shape[0]:
        raise ValueError("selected_index must be inside the statistic vector")
    if tau <= 0.0:
        raise ValueError("tau must be positive")
    if hermite_nodes < 5:
        raise ValueError("hermite_nodes must be at least 5")

    noise_nodes, noise_weights = _standard_normal_expectation_nodes(hermite_nodes)
    competitors = np.arange(statistics.shape[0]) != selected_index
    scaled_differences = (statistics[selected_index] - statistics[competitors]) / tau
    log_probability_terms = np.sum(
        special.log_ndtr(noise_nodes[:, np.newaxis] + scaled_differences[np.newaxis, :]),
        axis=1,
    )
    return float(
        np.exp(special.logsumexp(log_probability_terms + np.log(noise_weights)))
    )


def plurality_selection_probability(
    probabilities: NDArray[np.float64],
    *,
    selected_index: int,
    transcript_count: int,
) -> float:
    if probabilities.ndim != 1:
        raise ValueError("probabilities must be one-dimensional")
    if probabilities.shape[0] < 1:
        raise ValueError("probabilities must contain at least one entry")
    if selected_index < 0 or selected_index >= probabilities.shape[0]:
        raise ValueError("selected_index must be inside the probability vector")
    if transcript_count < 1:
        raise ValueError("transcript_count must be at least 1")
    if np.any(probabilities < 0.0):
        raise ValueError("probabilities must be nonnegative")

    probabilities = probabilities / probabilities.sum()
    total_probability = 0.0
    m = int(transcript_count)
    p = int(probabilities.shape[0])

    for selected_count in range(1, m + 1):
        remaining = m - selected_count
        coeff = np.zeros(remaining + 1, dtype=np.float64)
        coeff[0] = 1.0
        for competitor_index in range(p):
            if competitor_index == selected_index:
                continue
            cap = selected_count - 1 if competitor_index < selected_index else selected_count
            max_votes = min(cap, remaining)
            poly = np.array(
                [
                    probabilities[competitor_index] ** votes / factorial(votes)
                    for votes in range(max_votes + 1)
                ],
                dtype=np.float64,
            )
            coeff = np.convolve(coeff, poly)[: remaining + 1]

        term = (
            factorial(m)
            * probabilities[selected_index] ** selected_count
            / factorial(selected_count)
            * coeff[remaining]
        )
        total_probability += float(term)

    return float(np.clip(total_probability, 0.0, 1.0))


def _integrate_standard_normal_weighted(
    lower: float,
    upper: float,
    *,
    node_count: int,
    weight_function,
) -> float:
    if lower >= upper:
        return 0.0
    nodes, weights = _legendre_nodes(node_count)
    midpoint = 0.5 * (lower + upper)
    half_width = 0.5 * (upper - lower)
    t_values = midpoint + half_width * nodes
    values = np.array(
        [stats.norm.pdf(t_value) * weight_function(float(t_value)) for t_value in t_values],
        dtype=np.float64,
    )
    return float(half_width * np.dot(weights, values))


def _integrate_conditional_gaussian_weighted(
    lower: float,
    upper: float,
    *,
    conditional_mean: float,
    conditional_sd: float,
    node_count: int,
    weight_function,
) -> float:
    if conditional_sd <= 0.0:
        raise ValueError("conditional_sd must be positive")
    standardized_lower = (lower - conditional_mean) / conditional_sd
    standardized_upper = (upper - conditional_mean) / conditional_sd

    def standardized_weight(standardized_value: float) -> float:
        candidate_value = conditional_mean + conditional_sd * standardized_value
        return weight_function(float(candidate_value))

    return _integrate_standard_normal_weighted(
        standardized_lower,
        standardized_upper,
        node_count=node_count,
        weight_function=standardized_weight,
    )


def randomized_transcript_quadrature_p_value(
    statistics: NDArray[np.float64],
    *,
    selected_index: int,
    tau: float,
    outer_nodes: int = 41,
    hermite_nodes: int = 31,
    integration_bound: float = 8.0,
) -> DeterministicPValueResult:
    _validate_quadrature_inputs(
        statistics,
        selected_index=selected_index,
        tau=tau,
        outer_nodes=outer_nodes,
        hermite_nodes=hermite_nodes,
    )

    def weight_function(candidate_value: float) -> float:
        candidate = statistics.copy()
        candidate[selected_index] = candidate_value
        return _single_transcript_selection_probability(
            candidate,
            selected_index=selected_index,
            tau=tau,
            hermite_nodes=hermite_nodes,
        )

    lower = -float(integration_bound)
    upper = float(integration_bound)
    observed = float(statistics[selected_index])
    denominator = _integrate_standard_normal_weighted(
        lower,
        upper,
        node_count=outer_nodes,
        weight_function=weight_function,
    )
    numerator = _integrate_standard_normal_weighted(
        max(observed, lower),
        upper,
        node_count=outer_nodes,
        weight_function=weight_function,
    )
    p_value = float(np.clip(numerator / denominator, 0.0, 1.0))
    return DeterministicPValueResult(
        method="randomized_transcript_quadrature",
        p_value=p_value,
        selected_index=selected_index,
        numerator=numerator,
        denominator=denominator,
        outer_nodes=outer_nodes,
        hermite_nodes=hermite_nodes,
    )


def randomized_transcript_conditional_quadrature_p_value(
    statistics: NDArray[np.float64],
    *,
    selected_index: int,
    tau: float,
    conditional_mean: float,
    conditional_sd: float,
    outer_nodes: int = 41,
    hermite_nodes: int = 31,
    integration_bound: float = 8.0,
) -> DeterministicPValueResult:
    _validate_quadrature_inputs(
        statistics,
        selected_index=selected_index,
        tau=tau,
        outer_nodes=outer_nodes,
        hermite_nodes=hermite_nodes,
    )
    if conditional_sd <= 0.0:
        raise ValueError("conditional_sd must be positive")

    def weight_function(candidate_value: float) -> float:
        candidate = statistics.copy()
        candidate[selected_index] = candidate_value
        return _single_transcript_selection_probability(
            candidate,
            selected_index=selected_index,
            tau=tau,
            hermite_nodes=hermite_nodes,
        )

    lower = conditional_mean - float(integration_bound) * conditional_sd
    upper = conditional_mean + float(integration_bound) * conditional_sd
    observed = float(statistics[selected_index])
    denominator = _integrate_conditional_gaussian_weighted(
        lower,
        upper,
        conditional_mean=conditional_mean,
        conditional_sd=conditional_sd,
        node_count=outer_nodes,
        weight_function=weight_function,
    )
    numerator = _integrate_conditional_gaussian_weighted(
        max(observed, lower),
        upper,
        conditional_mean=conditional_mean,
        conditional_sd=conditional_sd,
        node_count=outer_nodes,
        weight_function=weight_function,
    )
    p_value = float(np.clip(numerator / denominator, 0.0, 1.0))
    return DeterministicPValueResult(
        method="randomized_transcript_conditional_quadrature",
        p_value=p_value,
        selected_index=selected_index,
        numerator=numerator,
        denominator=denominator,
        outer_nodes=outer_nodes,
        hermite_nodes=hermite_nodes,
    )


def repeated_transcript_quadrature_p_value(
    statistics: NDArray[np.float64],
    *,
    selected_index: int,
    tau: float,
    transcript_count: int,
    outer_nodes: int = 31,
    hermite_nodes: int = 25,
    integration_bound: float = 8.0,
) -> DeterministicPValueResult:
    _validate_quadrature_inputs(
        statistics,
        selected_index=selected_index,
        tau=tau,
        outer_nodes=outer_nodes,
        hermite_nodes=hermite_nodes,
    )
    if transcript_count < 1:
        raise ValueError("transcript_count must be at least 1")

    def weight_function(candidate_value: float) -> float:
        candidate = statistics.copy()
        candidate[selected_index] = candidate_value
        probabilities = single_transcript_winner_probabilities(
            candidate,
            tau=tau,
            hermite_nodes=hermite_nodes,
        )
        return plurality_selection_probability(
            probabilities,
            selected_index=selected_index,
            transcript_count=transcript_count,
        )

    lower = -float(integration_bound)
    upper = float(integration_bound)
    observed = float(statistics[selected_index])
    denominator = _integrate_standard_normal_weighted(
        lower,
        upper,
        node_count=outer_nodes,
        weight_function=weight_function,
    )
    numerator = _integrate_standard_normal_weighted(
        max(observed, lower),
        upper,
        node_count=outer_nodes,
        weight_function=weight_function,
    )
    p_value = float(np.clip(numerator / denominator, 0.0, 1.0))
    return DeterministicPValueResult(
        method="repeated_transcript_quadrature",
        p_value=p_value,
        selected_index=selected_index,
        numerator=numerator,
        denominator=denominator,
        outer_nodes=outer_nodes,
        hermite_nodes=hermite_nodes,
    )


def repeated_transcript_conditional_quadrature_p_value(
    statistics: NDArray[np.float64],
    *,
    selected_index: int,
    tau: float,
    transcript_count: int,
    conditional_mean: float,
    conditional_sd: float,
    outer_nodes: int = 31,
    hermite_nodes: int = 25,
    integration_bound: float = 8.0,
) -> DeterministicPValueResult:
    _validate_quadrature_inputs(
        statistics,
        selected_index=selected_index,
        tau=tau,
        outer_nodes=outer_nodes,
        hermite_nodes=hermite_nodes,
    )
    if transcript_count < 1:
        raise ValueError("transcript_count must be at least 1")
    if conditional_sd <= 0.0:
        raise ValueError("conditional_sd must be positive")

    def weight_function(candidate_value: float) -> float:
        candidate = statistics.copy()
        candidate[selected_index] = candidate_value
        probabilities = single_transcript_winner_probabilities(
            candidate,
            tau=tau,
            hermite_nodes=hermite_nodes,
        )
        return plurality_selection_probability(
            probabilities,
            selected_index=selected_index,
            transcript_count=transcript_count,
        )

    lower = conditional_mean - float(integration_bound) * conditional_sd
    upper = conditional_mean + float(integration_bound) * conditional_sd
    observed = float(statistics[selected_index])
    denominator = _integrate_conditional_gaussian_weighted(
        lower,
        upper,
        conditional_mean=conditional_mean,
        conditional_sd=conditional_sd,
        node_count=outer_nodes,
        weight_function=weight_function,
    )
    numerator = _integrate_conditional_gaussian_weighted(
        max(observed, lower),
        upper,
        conditional_mean=conditional_mean,
        conditional_sd=conditional_sd,
        node_count=outer_nodes,
        weight_function=weight_function,
    )
    p_value = float(np.clip(numerator / denominator, 0.0, 1.0))
    return DeterministicPValueResult(
        method="repeated_transcript_conditional_quadrature",
        p_value=p_value,
        selected_index=selected_index,
        numerator=numerator,
        denominator=denominator,
        outer_nodes=outer_nodes,
        hermite_nodes=hermite_nodes,
    )


def randomized_transcript_quadrature_inference(
    statistics: NDArray[np.float64],
    *,
    tau: float,
    rng: np.random.Generator,
    outer_nodes: int = 41,
    hermite_nodes: int = 31,
) -> GaussianInferenceResult:
    selection = select_randomized_transcript(statistics, tau=tau, rng=rng)
    p_value_result = randomized_transcript_quadrature_p_value(
        statistics,
        selected_index=selection.feature_index,
        tau=tau,
        outer_nodes=outer_nodes,
        hermite_nodes=hermite_nodes,
    )
    return GaussianInferenceResult(
        method="randomized_transcript_quadrature",
        feature_index=selection.feature_index,
        p_value=p_value_result.p_value,
        p=int(statistics.shape[0]),
        tau=float(tau),
    )


def repeated_transcript_quadrature_inference(
    statistics: NDArray[np.float64],
    *,
    tau: float,
    transcript_count: int,
    rng: np.random.Generator,
    outer_nodes: int = 31,
    hermite_nodes: int = 25,
) -> GaussianInferenceResult:
    selection = select_repeated_randomized_transcripts(
        statistics,
        tau=tau,
        transcript_count=transcript_count,
        rng=rng,
    )
    p_value_result = repeated_transcript_quadrature_p_value(
        statistics,
        selected_index=selection.feature_index,
        tau=tau,
        transcript_count=transcript_count,
        outer_nodes=outer_nodes,
        hermite_nodes=hermite_nodes,
    )
    return GaussianInferenceResult(
        method="repeated_transcript_quadrature",
        feature_index=selection.feature_index,
        p_value=p_value_result.p_value,
        p=int(statistics.shape[0]),
        tau=float(tau),
    )

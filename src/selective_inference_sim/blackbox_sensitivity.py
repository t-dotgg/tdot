from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from numpy.polynomial.legendre import leggauss
from numpy.typing import NDArray
from scipy import stats

from selective_inference_sim.llm_workflow import _clopper_pearson_interval


@dataclass(frozen=True)
class BoundedSensitivityRow:
    analysis_type: str
    level: float
    p_value: float
    p_lower: float
    p_upper: float
    middle_candidate_value: float
    middle_draws: int
    middle_selection_count: int
    middle_estimate: float
    middle_lower: float
    middle_upper: float
    source: str = ""

    def to_dict(self) -> dict[str, float | int | str]:
        return asdict(self)


@dataclass(frozen=True)
class _NodeCount:
    candidate_value: float
    draws: int
    selection_count: int

    @property
    def estimate(self) -> float:
        return self.selection_count / self.draws


def _node_counts_from_log(node_estimates: Sequence[Mapping[str, Any]]) -> tuple[_NodeCount, ...]:
    counts: list[_NodeCount] = []
    for node in node_estimates:
        candidate_value = float(node["candidate_value"])
        draws = int(node["draws"])
        selection_count = int(node["selection_count"])
        if draws < 1:
            raise ValueError("node draws must be positive")
        if selection_count < 0 or selection_count > draws:
            raise ValueError("selection_count must be between 0 and draws")
        counts.append(
            _NodeCount(
                candidate_value=candidate_value,
                draws=draws,
                selection_count=selection_count,
            )
        )
    if len(counts) < 3:
        raise ValueError("at least three node estimates are required")
    return tuple(counts)


def _selected_observed(
    statistics: NDArray[np.float64],
    *,
    feature_names: Sequence[str],
    selected_feature: str,
) -> float:
    if statistics.ndim != 1:
        raise ValueError("statistics must be one-dimensional")
    if len(feature_names) != statistics.shape[0]:
        raise ValueError("feature_names length must match statistics")
    try:
        selected_index = tuple(feature_names).index(selected_feature)
    except ValueError as exc:
        raise ValueError("selected_feature must be present in feature_names") from exc
    return float(statistics[selected_index])


def _density_weights(
    node_counts: Sequence[_NodeCount],
    *,
    integration_bound: float,
) -> tuple[float, ...]:
    if integration_bound <= 0.0:
        raise ValueError("integration_bound must be positive")
    nodes, weights = leggauss(len(node_counts))
    expected_candidates = integration_bound * nodes.astype(np.float64)
    scaled_weights = integration_bound * weights.astype(np.float64)
    density_weights: list[float] = []
    for node, expected_candidate, quadrature_weight in zip(
        node_counts,
        expected_candidates,
        scaled_weights,
        strict=True,
    ):
        if not np.isclose(node.candidate_value, expected_candidate, rtol=1e-6, atol=1e-6):
            raise ValueError("node candidate values do not match the quadrature rule")
        density_weights.append(float(quadrature_weight * stats.norm.pdf(node.candidate_value)))
    return tuple(density_weights)


def _middle_node(
    node_counts: Sequence[_NodeCount],
    *,
    lower: float,
    upper: float,
) -> tuple[_NodeCount, float, float]:
    node = min(node_counts, key=lambda item: abs(item.candidate_value))
    return node, lower, upper


def bounded_confidence_sensitivity(
    statistics: NDArray[np.float64],
    *,
    feature_names: Sequence[str],
    selected_feature: str,
    node_estimates: Sequence[Mapping[str, Any]],
    confidence_levels: Sequence[float],
    integration_bound: float = 8.0,
    source: str = "",
) -> tuple[BoundedSensitivityRow, ...]:
    observed = _selected_observed(
        statistics,
        feature_names=feature_names,
        selected_feature=selected_feature,
    )
    node_counts = _node_counts_from_log(node_estimates)
    density_weights = _density_weights(node_counts, integration_bound=integration_bound)

    rows: list[BoundedSensitivityRow] = []
    for confidence_level in confidence_levels:
        if confidence_level <= 0.0 or confidence_level >= 1.0:
            raise ValueError("confidence levels must be between 0 and 1")
        per_node_alpha = (1.0 - confidence_level) / len(node_counts)
        numerator_estimate = 0.0
        denominator_estimate = 0.0
        tail_lower = 0.0
        tail_upper = 0.0
        non_tail_lower = 0.0
        non_tail_upper = 0.0
        middle_lower = 0.0
        middle_upper = 0.0
        middle_candidate = min(node_counts, key=lambda item: abs(item.candidate_value))

        for node, density_weight in zip(node_counts, density_weights, strict=True):
            lower, upper = _clopper_pearson_interval(
                selection_count=node.selection_count,
                draws=node.draws,
                alpha=per_node_alpha,
            )
            if node == middle_candidate:
                middle_lower = lower
                middle_upper = upper
            estimated_weight = density_weight * node.estimate
            lower_weight = density_weight * lower
            upper_weight = density_weight * upper
            denominator_estimate += estimated_weight
            if node.candidate_value >= observed:
                numerator_estimate += estimated_weight
                tail_lower += lower_weight
                tail_upper += upper_weight
            else:
                non_tail_lower += lower_weight
                non_tail_upper += upper_weight

        if denominator_estimate <= 0.0:
            raise RuntimeError("estimated selection-weight denominator is zero")
        p_value = float(np.clip(numerator_estimate / denominator_estimate, 0.0, 1.0))
        lower_denominator = tail_lower + non_tail_upper
        upper_denominator = tail_upper + non_tail_lower
        p_lower = (
            0.0
            if lower_denominator <= 0.0
            else float(np.clip(tail_lower / lower_denominator, 0.0, 1.0))
        )
        p_upper = (
            1.0
            if upper_denominator <= 0.0
            else float(np.clip(tail_upper / upper_denominator, 0.0, 1.0))
        )
        middle, _, _ = _middle_node(
            node_counts,
            lower=middle_lower,
            upper=middle_upper,
        )
        rows.append(
            BoundedSensitivityRow(
                source=source,
                analysis_type="confidence",
                level=float(confidence_level),
                p_value=p_value,
                p_lower=p_lower,
                p_upper=p_upper,
                middle_candidate_value=middle.candidate_value,
                middle_draws=middle.draws,
                middle_selection_count=middle.selection_count,
                middle_estimate=middle.estimate,
                middle_lower=middle_lower,
                middle_upper=middle_upper,
            )
        )
    return tuple(rows)


def bounded_perturbation_sensitivity(
    statistics: NDArray[np.float64],
    *,
    feature_names: Sequence[str],
    selected_feature: str,
    node_estimates: Sequence[Mapping[str, Any]],
    perturbations: Sequence[float],
    integration_bound: float = 8.0,
    source: str = "",
) -> tuple[BoundedSensitivityRow, ...]:
    observed = _selected_observed(
        statistics,
        feature_names=feature_names,
        selected_feature=selected_feature,
    )
    node_counts = _node_counts_from_log(node_estimates)
    density_weights = _density_weights(node_counts, integration_bound=integration_bound)
    middle = min(node_counts, key=lambda item: abs(item.candidate_value))

    rows: list[BoundedSensitivityRow] = []
    for perturbation in perturbations:
        if perturbation < 0.0:
            raise ValueError("perturbations must be non-negative")
        numerator_estimate = 0.0
        denominator_estimate = 0.0
        tail_lower = 0.0
        tail_upper = 0.0
        non_tail_lower = 0.0
        non_tail_upper = 0.0

        for node, density_weight in zip(node_counts, density_weights, strict=True):
            estimate = node.estimate
            lower = float(np.clip(estimate * (1.0 - perturbation), 0.0, 1.0))
            upper = float(np.clip(estimate * (1.0 + perturbation), 0.0, 1.0))
            estimated_weight = density_weight * estimate
            lower_weight = density_weight * lower
            upper_weight = density_weight * upper
            denominator_estimate += estimated_weight
            if node.candidate_value >= observed:
                numerator_estimate += estimated_weight
                tail_lower += lower_weight
                tail_upper += upper_weight
            else:
                non_tail_lower += lower_weight
                non_tail_upper += upper_weight

        if denominator_estimate <= 0.0:
            raise RuntimeError("estimated selection-weight denominator is zero")
        p_value = float(np.clip(numerator_estimate / denominator_estimate, 0.0, 1.0))
        lower_denominator = tail_lower + non_tail_upper
        upper_denominator = tail_upper + non_tail_lower
        p_lower = (
            0.0
            if lower_denominator <= 0.0
            else float(np.clip(tail_lower / lower_denominator, 0.0, 1.0))
        )
        p_upper = (
            1.0
            if upper_denominator <= 0.0
            else float(np.clip(tail_upper / upper_denominator, 0.0, 1.0))
        )
        rows.append(
            BoundedSensitivityRow(
                source=source,
                analysis_type="perturbation",
                level=float(perturbation),
                p_value=p_value,
                p_lower=p_lower,
                p_upper=p_upper,
                middle_candidate_value=middle.candidate_value,
                middle_draws=middle.draws,
                middle_selection_count=middle.selection_count,
                middle_estimate=middle.estimate,
                middle_lower=float(np.clip(middle.estimate * (1.0 - perturbation), 0.0, 1.0)),
                middle_upper=float(np.clip(middle.estimate * (1.0 + perturbation), 0.0, 1.0)),
            )
        )
    return tuple(rows)

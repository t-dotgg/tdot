from __future__ import annotations

import inspect
import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from math import sqrt
from typing import Protocol

import numpy as np
from numpy.polynomial.legendre import leggauss
from numpy.typing import NDArray
from scipy import stats

from selective_inference_sim.correlated_gaussian import conditional_gaussian_parameters
from selective_inference_sim.deterministic_transcripts import (
    randomized_transcript_conditional_quadrature_p_value,
    randomized_transcript_quadrature_p_value,
)

DEFAULT_PROMPT_ID = "rtc_prompt_v1"


@dataclass(frozen=True)
class TranscriptEntry:
    feature_name: str
    transcript_score: float
    rank: int

    def to_log_dict(self) -> dict[str, int | float | str]:
        return {
            "feature_name": self.feature_name,
            "transcript_score": self.transcript_score,
            "rank": self.rank,
        }


@dataclass(frozen=True)
class RandomizedTranscript:
    prompt_id: str
    tau: float
    entries: tuple[TranscriptEntry, ...]
    feature_count: int

    def to_log_dict(self) -> dict[str, int | float | str | list[dict[str, int | float | str]]]:
        return {
            "prompt_id": self.prompt_id,
            "tau": self.tau,
            "feature_count": self.feature_count,
            "entries": [entry.to_log_dict() for entry in self.entries],
        }


@dataclass(frozen=True)
class SelectorResponse:
    selected_feature: str
    selected_rank: int
    response_text: str

    def to_log_dict(self) -> dict[str, int | str]:
        return {
            "selected_feature": self.selected_feature,
            "selected_rank": self.selected_rank,
            "response_text": self.response_text,
        }


class TranscriptSelector(Protocol):
    def select(self, prompt: str, transcript: RandomizedTranscript) -> SelectorResponse:
        ...


@dataclass(frozen=True)
class LocalTranscriptSelector:
    selector_id: str = "local_visible_top_score"

    def select(self, prompt: str, transcript: RandomizedTranscript) -> SelectorResponse:
        del prompt
        if not transcript.entries:
            raise ValueError("transcript must contain at least one entry")
        selected = transcript.entries[0]
        response = {
            "selector_id": self.selector_id,
            "selected_feature": selected.feature_name,
            "selected_rank": selected.rank,
            "reason": "highest transcript-visible randomized score",
        }
        return SelectorResponse(
            selected_feature=selected.feature_name,
            selected_rank=selected.rank,
            response_text=json.dumps(response, sort_keys=True),
        )


@dataclass(frozen=True)
class OpenAIResponsesSelector:
    client: object
    model: str
    temperature: float = 0.0
    seed: int | None = None
    selection_mode: str = "selected_feature"

    def select(self, prompt: str, transcript: RandomizedTranscript) -> SelectorResponse:
        if self.selection_mode not in {"selected_feature", "scoring"}:
            raise ValueError("selection_mode must be 'selected_feature' or 'scoring'")
        request: dict[str, object] = {
            "model": self.model,
            "input": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
            "text": {"format": _openai_response_format(transcript, self.selection_mode)},
        }
        if self.seed is not None and _call_accepts_keyword(
            self.client.responses.create,
            "seed",
        ):
            request["seed"] = self.seed

        response = self.client.responses.create(**request)
        response_text = str(getattr(response, "output_text", response))
        rank_by_feature = {entry.feature_name: entry.rank for entry in transcript.entries}
        if self.selection_mode == "scoring":
            selected_feature = _select_feature_from_scored_response(response_text, transcript)
        else:
            selected_feature = _parse_selected_feature(response_text)
        if selected_feature not in rank_by_feature:
            raise ValueError("selected feature is not in the randomized transcript")
        return SelectorResponse(
            selected_feature=selected_feature,
            selected_rank=rank_by_feature[selected_feature],
            response_text=response_text,
        )


@dataclass(frozen=True)
class LLMWorkflowResult:
    selected_feature: str
    selected_index: int
    naive_p_value: float
    selective_p_value: float
    selective_numerator: float
    selective_denominator: float
    prompt: str
    transcript: RandomizedTranscript
    selector_response: SelectorResponse
    protocol_followed: bool
    protocol_violation: str | None

    def to_log_dict(self) -> dict[str, object]:
        return {
            "selected_feature": self.selected_feature,
            "selected_index": self.selected_index,
            "naive_p_value": self.naive_p_value,
            "selective_p_value": self.selective_p_value,
            "selective_numerator": self.selective_numerator,
            "selective_denominator": self.selective_denominator,
            "prompt": self.prompt,
            "transcript": self.transcript.to_log_dict(),
            "selector_response": self.selector_response.to_log_dict(),
            "protocol_followed": self.protocol_followed,
            "protocol_violation": self.protocol_violation,
        }


@dataclass(frozen=True)
class SelectionWeightEstimate:
    selected_feature: str
    draws: int
    selection_count: int
    estimate: float
    mc_standard_error: float
    selection_frequencies: dict[str, int]
    call_logs: tuple[dict[str, object], ...]

    def to_log_dict(self) -> dict[str, object]:
        return {
            "selected_feature": self.selected_feature,
            "draws": self.draws,
            "selection_count": self.selection_count,
            "estimate": self.estimate,
            "mc_standard_error": self.mc_standard_error,
            "selection_frequencies": self.selection_frequencies,
            "call_logs": list(self.call_logs),
        }


@dataclass(frozen=True)
class SelectionWeightNodeEstimate:
    candidate_value: float
    selected_feature: str
    draws: int
    selection_count: int
    estimate: float
    mc_standard_error: float
    selection_frequencies: dict[str, int]

    def to_log_dict(self) -> dict[str, object]:
        return {
            "candidate_value": self.candidate_value,
            "selected_feature": self.selected_feature,
            "draws": self.draws,
            "selection_count": self.selection_count,
            "estimate": self.estimate,
            "mc_standard_error": self.mc_standard_error,
            "selection_frequencies": self.selection_frequencies,
        }


@dataclass(frozen=True)
class BoundedSelectionWeightNodeEstimate:
    candidate_value: float
    selected_feature: str
    draws: int
    selection_count: int
    estimate: float
    lower_bound: float
    upper_bound: float
    selection_frequencies: dict[str, int]

    def to_log_dict(self) -> dict[str, object]:
        return {
            "candidate_value": self.candidate_value,
            "selected_feature": self.selected_feature,
            "draws": self.draws,
            "selection_count": self.selection_count,
            "estimate": self.estimate,
            "lower_bound": self.lower_bound,
            "upper_bound": self.upper_bound,
            "selection_frequencies": self.selection_frequencies,
        }


@dataclass(frozen=True)
class EstimatedSelectivePValueResult:
    selected_feature: str
    selected_index: int
    p_value: float
    numerator: float
    denominator: float
    node_estimates: tuple[SelectionWeightNodeEstimate, ...]

    def to_log_dict(self) -> dict[str, object]:
        return {
            "selected_feature": self.selected_feature,
            "selected_index": self.selected_index,
            "p_value": self.p_value,
            "numerator": self.numerator,
            "denominator": self.denominator,
            "node_estimates": [estimate.to_log_dict() for estimate in self.node_estimates],
        }


@dataclass(frozen=True)
class BlackBoxBoundedSelectivePValueResult:
    selected_feature: str
    selected_index: int
    p_value: float
    p_lower: float
    p_upper: float
    numerator_estimate: float
    denominator_estimate: float
    numerator_lower: float
    numerator_upper: float
    denominator_lower: float
    denominator_upper: float
    confidence_level: float
    per_node_alpha: float
    interval_method: str
    node_estimates: tuple[BoundedSelectionWeightNodeEstimate, ...]

    def to_log_dict(self) -> dict[str, object]:
        return {
            "selected_feature": self.selected_feature,
            "selected_index": self.selected_index,
            "p_value": self.p_value,
            "p_lower": self.p_lower,
            "p_upper": self.p_upper,
            "numerator_estimate": self.numerator_estimate,
            "denominator_estimate": self.denominator_estimate,
            "numerator_lower": self.numerator_lower,
            "numerator_upper": self.numerator_upper,
            "denominator_lower": self.denominator_lower,
            "denominator_upper": self.denominator_upper,
            "confidence_level": self.confidence_level,
            "per_node_alpha": self.per_node_alpha,
            "interval_method": self.interval_method,
            "node_estimates": [estimate.to_log_dict() for estimate in self.node_estimates],
        }


def _openai_response_format(transcript: RandomizedTranscript, selection_mode: str) -> dict:
    if selection_mode == "selected_feature":
        return {
            "type": "json_schema",
            "name": "rtc_selected_hypothesis",
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {"selected_feature": {"type": "string"}},
                "required": ["selected_feature"],
            },
            "strict": True,
        }
    if selection_mode == "scoring":
        transcript_features = [entry.feature_name for entry in transcript.entries]
        return {
            "type": "json_schema",
            "name": "rtc_scored_hypotheses",
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "scores": {
                        "type": "array",
                        "minItems": len(transcript_features),
                        "maxItems": len(transcript_features),
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "feature": {"type": "string", "enum": transcript_features},
                                "score": {"type": "number", "minimum": 0, "maximum": 100},
                            },
                            "required": ["feature", "score"],
                        },
                    }
                },
                "required": ["scores"],
            },
            "strict": True,
        }
    raise ValueError("selection_mode must be 'selected_feature' or 'scoring'")


def _parse_selected_feature(response_text: str) -> str:
    try:
        payload = json.loads(response_text)
    except json.JSONDecodeError as exc:
        raise ValueError("selector response must be valid JSON") from exc
    if not isinstance(payload, dict):
        raise ValueError("selector response JSON must be an object")
    selected_feature = payload.get("selected_feature")
    if not isinstance(selected_feature, str) or not selected_feature:
        raise ValueError("selector response must contain selected_feature")
    return selected_feature


def _select_feature_from_scored_response(
    response_text: str,
    transcript: RandomizedTranscript,
) -> str:
    try:
        payload = json.loads(response_text)
    except json.JSONDecodeError as exc:
        raise ValueError("selector response must be valid JSON") from exc
    if not isinstance(payload, dict):
        raise ValueError("selector response JSON must be an object")
    scores = payload.get("scores")
    if not isinstance(scores, list):
        raise ValueError("scoring response must contain a scores array")
    rank_by_feature = {entry.feature_name: entry.rank for entry in transcript.entries}
    score_by_feature: dict[str, float] = {}
    for item in scores:
        if not isinstance(item, dict):
            raise ValueError("each score entry must be an object")
        feature = item.get("feature")
        score = item.get("score")
        if not isinstance(feature, str):
            raise ValueError("each score entry must contain a feature string")
        if feature not in rank_by_feature:
            raise ValueError("scored feature is not in the randomized transcript")
        if feature in score_by_feature:
            raise ValueError("scoring response must contain each feature only once")
        if not isinstance(score, int | float) or not np.isfinite(score):
            raise ValueError("each score entry must contain a finite numeric score")
        score_value = float(score)
        if score_value < 0.0 or score_value > 100.0:
            raise ValueError("scores must be between 0 and 100")
        score_by_feature[feature] = score_value
    missing = set(rank_by_feature) - set(score_by_feature)
    if missing:
        raise ValueError("scoring response must score every transcript feature")
    return min(
        score_by_feature,
        key=lambda feature: (-score_by_feature[feature], rank_by_feature[feature]),
    )


def _call_accepts_keyword(callable_object, keyword: str) -> bool:
    try:
        signature = inspect.signature(callable_object)
    except (TypeError, ValueError):
        return True
    for parameter in signature.parameters.values():
        if parameter.kind == inspect.Parameter.VAR_KEYWORD:
            return True
    return keyword in signature.parameters


def _validate_statistics_and_names(
    statistics: NDArray[np.float64],
    feature_names: Sequence[str],
) -> NDArray[np.float64]:
    statistics = np.asarray(statistics, dtype=np.float64)
    if statistics.ndim != 1:
        raise ValueError("statistics must be one-dimensional")
    if statistics.shape[0] < 2:
        raise ValueError("statistics must contain at least two features")
    if len(feature_names) != statistics.shape[0]:
        raise ValueError("feature_names length must match statistics")
    if len(set(feature_names)) != len(feature_names):
        raise ValueError("feature_names must be unique")
    return statistics


def build_randomized_transcript(
    statistics: NDArray[np.float64],
    *,
    feature_names: Sequence[str],
    tau: float,
    rng: np.random.Generator,
    top_k: int | None = None,
    prompt_id: str = DEFAULT_PROMPT_ID,
) -> RandomizedTranscript:
    statistics = _validate_statistics_and_names(statistics, feature_names)
    if tau <= 0.0:
        raise ValueError("tau must be positive")

    feature_count = int(statistics.shape[0])
    if top_k is None:
        top_k = feature_count
    if top_k < 1 or top_k > feature_count:
        raise ValueError("top_k must be between 1 and the number of features")

    transcript_scores = statistics + rng.normal(loc=0.0, scale=tau, size=feature_count)
    ordered_indices = sorted(
        range(feature_count),
        key=lambda index: (-float(transcript_scores[index]), index),
    )
    entries = tuple(
        TranscriptEntry(
            feature_name=str(feature_names[index]),
            transcript_score=float(transcript_scores[index]),
            rank=rank,
        )
        for rank, index in enumerate(ordered_indices[:top_k], start=1)
    )
    return RandomizedTranscript(
        prompt_id=prompt_id,
        tau=float(tau),
        entries=entries,
        feature_count=feature_count,
    )


def render_hypothesis_prompt(
    transcript: RandomizedTranscript,
    *,
    prompt_mode: str = "rank1",
) -> str:
    if prompt_mode not in {"rank1", "freeform", "scoring"}:
        raise ValueError("prompt_mode must be 'rank1', 'freeform', or 'scoring'")
    lines = [
        "RTC_PROMPT_V1",
        "You are selecting one scientific hypothesis from a randomized data transcript.",
    ]
    if prompt_mode == "rank1":
        lines.extend(
            [
                "Select exactly one feature from the transcript and return JSON with "
                "selected_feature.",
                "For this protocol, select the rank 1 entry with the highest randomized score.",
            ]
        )
    elif prompt_mode == "freeform":
        lines.extend(
            [
                "Select exactly one feature from the transcript and return JSON with "
                "selected_feature.",
                "Use the transcript-visible evidence to choose the most promising feature. "
                "Return JSON only.",
            ]
        )
    else:
        lines.extend(
            [
                "Score every transcript feature from 0 to 100 using only transcript-visible "
                "evidence.",
                "Return JSON only with scores: an array of objects containing feature and score.",
                "Do not directly choose the final hypothesis; the frozen protocol selects the "
                "highest score and breaks ties by transcript rank.",
            ]
        )
    lines.extend(
        [
            "The transcript scores are randomized; raw test statistics are not shown.",
            "",
            "Transcript:",
        ]
    )
    for entry in transcript.entries:
        lines.append(
            f"{entry.rank}. feature={entry.feature_name}; "
            f"randomized_score={entry.transcript_score:.6g}"
        )
    return "\n".join(lines)


def _feature_index_map(feature_names: Sequence[str]) -> dict[str, int]:
    return {feature_name: index for index, feature_name in enumerate(feature_names)}


def estimate_selection_weight(
    statistics: NDArray[np.float64],
    *,
    feature_names: Sequence[str],
    selected_feature: str,
    tau: float,
    selector: TranscriptSelector,
    rng: np.random.Generator,
    draws: int,
    top_k: int | None = None,
    prompt_mode: str = "rank1",
) -> SelectionWeightEstimate:
    statistics = _validate_statistics_and_names(statistics, feature_names)
    if selected_feature not in set(feature_names):
        raise ValueError("selected_feature must be in feature_names")
    if draws < 1:
        raise ValueError("draws must be at least 1")

    frequencies: Counter[str] = Counter()
    call_logs: list[dict[str, object]] = []
    for draw in range(draws):
        transcript = build_randomized_transcript(
            statistics,
            feature_names=feature_names,
            tau=tau,
            rng=rng,
            top_k=top_k,
        )
        prompt = render_hypothesis_prompt(transcript, prompt_mode=prompt_mode)
        response = selector.select(prompt, transcript)
        frequencies[response.selected_feature] += 1
        call_logs.append(
            {
                "draw": draw,
                "prompt": prompt,
                "transcript": transcript.to_log_dict(),
                "selected_feature": response.selected_feature,
                "selector_response": response.to_log_dict(),
            }
        )

    selection_count = int(frequencies[selected_feature])
    estimate = selection_count / draws
    mc_standard_error = sqrt(estimate * (1.0 - estimate) / draws)
    return SelectionWeightEstimate(
        selected_feature=selected_feature,
        draws=int(draws),
        selection_count=selection_count,
        estimate=float(estimate),
        mc_standard_error=float(mc_standard_error),
        selection_frequencies=dict(frequencies),
        call_logs=tuple(call_logs),
    )


def estimated_selection_weight_p_value(
    statistics: NDArray[np.float64],
    *,
    feature_names: Sequence[str],
    selected_feature: str,
    tau: float,
    selector: TranscriptSelector,
    rng: np.random.Generator,
    weight_draws: int,
    top_k: int | None = None,
    outer_nodes: int = 21,
    integration_bound: float = 8.0,
    prompt_mode: str = "rank1",
) -> EstimatedSelectivePValueResult:
    statistics = _validate_statistics_and_names(statistics, feature_names)
    index_by_feature = _feature_index_map(feature_names)
    if selected_feature not in index_by_feature:
        raise ValueError("selected_feature must be in feature_names")
    if weight_draws < 1:
        raise ValueError("weight_draws must be at least 1")
    if outer_nodes < 3:
        raise ValueError("outer_nodes must be at least 3")
    if integration_bound <= 0.0:
        raise ValueError("integration_bound must be positive")

    selected_index = index_by_feature[selected_feature]
    nodes, weights = leggauss(outer_nodes)
    candidates = integration_bound * nodes.astype(np.float64)
    scaled_weights = integration_bound * weights.astype(np.float64)
    observed = float(statistics[selected_index])
    denominator = 0.0
    numerator = 0.0
    node_estimates: list[SelectionWeightNodeEstimate] = []

    for candidate_value, quadrature_weight in zip(candidates, scaled_weights, strict=True):
        candidate_statistics = statistics.copy()
        candidate_statistics[selected_index] = float(candidate_value)
        estimate = estimate_selection_weight(
            candidate_statistics,
            feature_names=feature_names,
            selected_feature=selected_feature,
            tau=tau,
            selector=selector,
            rng=rng,
            draws=weight_draws,
            top_k=top_k,
            prompt_mode=prompt_mode,
        )
        density_weight = float(quadrature_weight * stats.norm.pdf(candidate_value))
        weighted_selection = density_weight * estimate.estimate
        denominator += weighted_selection
        if candidate_value >= observed:
            numerator += weighted_selection
        node_estimates.append(
            SelectionWeightNodeEstimate(
                candidate_value=float(candidate_value),
                selected_feature=selected_feature,
                draws=estimate.draws,
                selection_count=estimate.selection_count,
                estimate=estimate.estimate,
                mc_standard_error=estimate.mc_standard_error,
                selection_frequencies=estimate.selection_frequencies,
            )
        )

    if denominator <= 0.0:
        raise RuntimeError("estimated selection-weight denominator is zero")
    p_value = float(np.clip(numerator / denominator, 0.0, 1.0))
    return EstimatedSelectivePValueResult(
        selected_feature=selected_feature,
        selected_index=int(selected_index),
        p_value=p_value,
        numerator=float(numerator),
        denominator=float(denominator),
        node_estimates=tuple(node_estimates),
    )


def _clopper_pearson_interval(
    *,
    selection_count: int,
    draws: int,
    alpha: float,
) -> tuple[float, float]:
    if draws < 1:
        raise ValueError("draws must be at least 1")
    if selection_count < 0 or selection_count > draws:
        raise ValueError("selection_count must be between 0 and draws")
    if alpha <= 0.0 or alpha >= 1.0:
        raise ValueError("alpha must be between 0 and 1")

    lower = (
        0.0
        if selection_count == 0
        else float(stats.beta.ppf(alpha / 2.0, selection_count, draws - selection_count + 1))
    )
    upper = (
        1.0
        if selection_count == draws
        else float(
            stats.beta.ppf(
                1.0 - alpha / 2.0,
                selection_count + 1,
                draws - selection_count,
            )
        )
    )
    return lower, upper


def bounded_selection_weight_p_value(
    statistics: NDArray[np.float64],
    *,
    feature_names: Sequence[str],
    selected_feature: str,
    tau: float,
    selector: TranscriptSelector,
    rng: np.random.Generator,
    weight_draws: int,
    node_weight_draws: Sequence[int] | None = None,
    top_k: int | None = None,
    outer_nodes: int = 21,
    integration_bound: float = 8.0,
    confidence_level: float = 0.95,
    prompt_mode: str = "freeform",
) -> BlackBoxBoundedSelectivePValueResult:
    statistics = _validate_statistics_and_names(statistics, feature_names)
    index_by_feature = _feature_index_map(feature_names)
    if selected_feature not in index_by_feature:
        raise ValueError("selected_feature must be in feature_names")
    if weight_draws < 1:
        raise ValueError("weight_draws must be at least 1")
    if outer_nodes < 3:
        raise ValueError("outer_nodes must be at least 3")
    if node_weight_draws is not None:
        if len(node_weight_draws) != outer_nodes:
            raise ValueError("node_weight_draws length must equal outer_nodes")
        if any(draws < 1 for draws in node_weight_draws):
            raise ValueError("node_weight_draws values must be positive")
    if integration_bound <= 0.0:
        raise ValueError("integration_bound must be positive")
    if confidence_level <= 0.0 or confidence_level >= 1.0:
        raise ValueError("confidence_level must be between 0 and 1")

    selected_index = index_by_feature[selected_feature]
    nodes, weights = leggauss(outer_nodes)
    candidates = integration_bound * nodes.astype(np.float64)
    scaled_weights = integration_bound * weights.astype(np.float64)
    draw_schedule = (
        tuple(int(draws) for draws in node_weight_draws)
        if node_weight_draws is not None
        else tuple(int(weight_draws) for _ in range(outer_nodes))
    )
    observed = float(statistics[selected_index])
    per_node_alpha = (1.0 - confidence_level) / outer_nodes

    numerator_estimate = 0.0
    denominator_estimate = 0.0
    tail_lower = 0.0
    tail_upper = 0.0
    non_tail_lower = 0.0
    non_tail_upper = 0.0
    denominator_lower = 0.0
    denominator_upper = 0.0
    node_estimates: list[BoundedSelectionWeightNodeEstimate] = []

    for candidate_value, quadrature_weight, node_draws in zip(
        candidates,
        scaled_weights,
        draw_schedule,
        strict=True,
    ):
        candidate_statistics = statistics.copy()
        candidate_statistics[selected_index] = float(candidate_value)
        estimate = estimate_selection_weight(
            candidate_statistics,
            feature_names=feature_names,
            selected_feature=selected_feature,
            tau=tau,
            selector=selector,
            rng=rng,
            draws=node_draws,
            top_k=top_k,
            prompt_mode=prompt_mode,
        )
        lower_bound, upper_bound = _clopper_pearson_interval(
            selection_count=estimate.selection_count,
            draws=estimate.draws,
            alpha=per_node_alpha,
        )
        density_weight = float(quadrature_weight * stats.norm.pdf(candidate_value))
        estimated_weight = density_weight * estimate.estimate
        lower_weight = density_weight * lower_bound
        upper_weight = density_weight * upper_bound
        denominator_estimate += estimated_weight
        denominator_lower += lower_weight
        denominator_upper += upper_weight
        if candidate_value >= observed:
            numerator_estimate += estimated_weight
            tail_lower += lower_weight
            tail_upper += upper_weight
        else:
            non_tail_lower += lower_weight
            non_tail_upper += upper_weight
        node_estimates.append(
            BoundedSelectionWeightNodeEstimate(
                candidate_value=float(candidate_value),
                selected_feature=selected_feature,
                draws=estimate.draws,
                selection_count=estimate.selection_count,
                estimate=estimate.estimate,
                lower_bound=lower_bound,
                upper_bound=upper_bound,
                selection_frequencies=estimate.selection_frequencies,
            )
        )

    if denominator_estimate <= 0.0:
        raise RuntimeError("estimated selection-weight denominator is zero")
    p_value = float(np.clip(numerator_estimate / denominator_estimate, 0.0, 1.0))
    lower_denominator_for_ratio = tail_lower + non_tail_upper
    upper_denominator_for_ratio = tail_upper + non_tail_lower
    p_lower = (
        0.0
        if lower_denominator_for_ratio <= 0.0
        else float(np.clip(tail_lower / lower_denominator_for_ratio, 0.0, 1.0))
    )
    p_upper = (
        1.0
        if upper_denominator_for_ratio <= 0.0
        else float(np.clip(tail_upper / upper_denominator_for_ratio, 0.0, 1.0))
    )
    return BlackBoxBoundedSelectivePValueResult(
        selected_feature=selected_feature,
        selected_index=int(selected_index),
        p_value=p_value,
        p_lower=p_lower,
        p_upper=p_upper,
        numerator_estimate=float(numerator_estimate),
        denominator_estimate=float(denominator_estimate),
        numerator_lower=float(tail_lower),
        numerator_upper=float(tail_upper),
        denominator_lower=float(denominator_lower),
        denominator_upper=float(denominator_upper),
        confidence_level=float(confidence_level),
        per_node_alpha=float(per_node_alpha),
        interval_method="clopper_pearson_bonferroni",
        node_estimates=tuple(node_estimates),
    )


def run_randomized_transcript_llm_workflow(
    statistics: NDArray[np.float64],
    *,
    feature_names: Sequence[str],
    tau: float,
    rng: np.random.Generator,
    selector: TranscriptSelector,
    top_k: int | None = None,
    precision: NDArray[np.float64] | None = None,
    null_mean: NDArray[np.float64] | None = None,
    outer_nodes: int = 41,
    hermite_nodes: int = 31,
    prompt_mode: str = "rank1",
) -> LLMWorkflowResult:
    statistics = _validate_statistics_and_names(statistics, feature_names)
    transcript = build_randomized_transcript(
        statistics,
        feature_names=feature_names,
        tau=tau,
        rng=rng,
        top_k=top_k,
    )
    prompt = render_hypothesis_prompt(transcript, prompt_mode=prompt_mode)
    selector_response = selector.select(prompt, transcript)
    index_by_feature = _feature_index_map(feature_names)
    if selector_response.selected_feature not in index_by_feature:
        raise ValueError("selected feature is not in feature_names")

    selected_index = index_by_feature[selector_response.selected_feature]
    transcript_features = {entry.feature_name for entry in transcript.entries}
    if selector_response.selected_feature not in transcript_features:
        raise ValueError("selected feature is not in the randomized transcript")
    protocol_followed = selector_response.selected_rank == 1
    protocol_violation = (
        None if protocol_followed else "selector did not choose transcript rank 1"
    )

    naive_p_value = float(stats.norm.sf(statistics[selected_index]))
    if precision is None:
        p_value_result = randomized_transcript_quadrature_p_value(
            statistics,
            selected_index=selected_index,
            tau=tau,
            outer_nodes=outer_nodes,
            hermite_nodes=hermite_nodes,
        )
    else:
        if null_mean is None:
            null_mean = np.zeros_like(statistics, dtype=np.float64)
        selected_null_mean = np.asarray(null_mean, dtype=np.float64).copy()
        selected_null_mean[selected_index] = 0.0
        conditional_mean, conditional_sd = conditional_gaussian_parameters(
            statistics,
            precision=precision,
            selected_index=selected_index,
            null_mean=selected_null_mean,
        )
        p_value_result = randomized_transcript_conditional_quadrature_p_value(
            statistics,
            selected_index=selected_index,
            tau=tau,
            conditional_mean=conditional_mean,
            conditional_sd=conditional_sd,
            outer_nodes=outer_nodes,
            hermite_nodes=hermite_nodes,
        )

    return LLMWorkflowResult(
        selected_feature=selector_response.selected_feature,
        selected_index=int(selected_index),
        naive_p_value=naive_p_value,
        selective_p_value=p_value_result.p_value,
        selective_numerator=p_value_result.numerator,
        selective_denominator=p_value_result.denominator,
        prompt=prompt,
        transcript=transcript,
        selector_response=selector_response,
        protocol_followed=protocol_followed,
        protocol_violation=protocol_violation,
    )

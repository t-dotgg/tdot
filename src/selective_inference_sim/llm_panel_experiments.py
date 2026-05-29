from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy import stats

from selective_inference_sim.correlated_gaussian import draw_correlated_gaussian_statistics
from selective_inference_sim.llm_demo_panels import create_llm_demo_statistics_panel
from selective_inference_sim.llm_workflow import (
    TranscriptSelector,
    run_randomized_transcript_llm_workflow,
)


def _feature_order_from_transcript(result) -> str:
    return "|".join(entry.feature_name for entry in result.transcript.entries)


def _sample_split_baseline(
    mean: np.ndarray,
    covariance: np.ndarray,
    *,
    feature_names: Sequence[str],
    signal_gene: str,
    tau: float,
    rng: np.random.Generator,
) -> dict[str, int | float | str | bool]:
    selection_statistics = draw_correlated_gaussian_statistics(
        mean,
        covariance=covariance,
        rng=rng,
    ).statistics
    inference_statistics = draw_correlated_gaussian_statistics(
        mean,
        covariance=covariance,
        rng=rng,
    ).statistics
    transcript_scores = selection_statistics + rng.normal(
        loc=0.0,
        scale=tau,
        size=selection_statistics.shape[0],
    )
    selected_index = int(
        sorted(
            range(selection_statistics.shape[0]),
            key=lambda index: (-float(transcript_scores[index]), index),
        )[0]
    )
    selected_feature = str(feature_names[selected_index])
    p_value = float(stats.norm.sf(inference_statistics[selected_index]))
    return {
        "sample_split_selected_feature": selected_feature,
        "sample_split_selected_index": selected_index,
        "sample_split_selection_score": float(transcript_scores[selected_index]),
        "sample_split_inference_z": float(inference_statistics[selected_index]),
        "sample_split_p_value": p_value,
        "sample_split_signal_selected": selected_feature == signal_gene,
    }


def run_llm_panel_experiment(
    expression_matrix: pd.DataFrame,
    *,
    selector: TranscriptSelector,
    p: int,
    effect_sizes: Sequence[float],
    reps: int,
    alpha: float,
    shrinkage: float,
    seed: int,
    tau: float | None = None,
    tau_values: Sequence[float] | None = None,
    signal_index: int = 0,
    top_k: int | None = None,
    outer_nodes: int = 15,
    hermite_nodes: int = 11,
    fail_on_violation: bool = False,
) -> pd.DataFrame:
    if reps < 1:
        raise ValueError("reps must be at least 1")
    if not effect_sizes:
        raise ValueError("effect_sizes must contain at least one value")
    if alpha <= 0.0 or alpha >= 1.0:
        raise ValueError("alpha must be between 0 and 1")
    if tau_values is None:
        if tau is None:
            raise ValueError("either tau or tau_values must be provided")
        tau_values = (tau,)
    if not tau_values:
        raise ValueError("tau_values must contain at least one value")
    for tau_value in tau_values:
        if tau_value <= 0.0:
            raise ValueError("tau values must be positive")

    seed_rng = np.random.default_rng(seed)
    rows: list[dict[str, int | float | str | bool | None]] = []
    for effect_size in effect_sizes:
        for rep in range(reps):
            panel_seed = int(seed_rng.integers(0, np.iinfo(np.int32).max))
            panel = create_llm_demo_statistics_panel(
                expression_matrix,
                p=p,
                effect_size=float(effect_size),
                shrinkage=shrinkage,
                seed=panel_seed,
                signal_index=signal_index,
            )
            feature_names = tuple(panel.statistics["feature"].astype(str))
            statistics = panel.statistics["z"].to_numpy(dtype=np.float64)
            signal_gene = str(panel.metadata["signal_gene"])
            for tau_value in tau_values:
                transcript_seed = int(seed_rng.integers(0, np.iinfo(np.int32).max))
                sample_split_seed = int(seed_rng.integers(0, np.iinfo(np.int32).max))
                result = run_randomized_transcript_llm_workflow(
                    statistics,
                    feature_names=feature_names,
                    tau=float(tau_value),
                    rng=np.random.default_rng(transcript_seed),
                    selector=selector,
                    top_k=top_k,
                    precision=np.linalg.inv(panel.covariance),
                    null_mean=panel.mean,
                    outer_nodes=outer_nodes,
                    hermite_nodes=hermite_nodes,
                )
                if fail_on_violation and not result.protocol_followed:
                    raise RuntimeError(str(result.protocol_violation))
                rank1_feature = result.transcript.entries[0].feature_name
                sample_split = _sample_split_baseline(
                    panel.mean,
                    panel.covariance,
                    feature_names=feature_names,
                    signal_gene=signal_gene,
                    tau=float(tau_value),
                    rng=np.random.default_rng(sample_split_seed),
                )
                rows.append(
                    {
                        "effect_size": float(effect_size),
                        "rep": int(rep),
                        "panel_seed": panel_seed,
                        "transcript_seed": transcript_seed,
                        "sample_split_seed": sample_split_seed,
                        "p": int(p),
                        "shrinkage": float(shrinkage),
                        "tau": float(tau_value),
                        "signal_gene": signal_gene,
                        "signal_index": int(panel.metadata["signal_index"]),
                        "selected_feature": result.selected_feature,
                        "selected_index": result.selected_index,
                        "selected_rank": result.selector_response.selected_rank,
                        "protocol_followed": result.protocol_followed,
                        "protocol_violation": result.protocol_violation,
                        "naive_p_value": result.naive_p_value,
                        "selective_p_value": result.selective_p_value,
                        "naive_reject": result.naive_p_value <= alpha,
                        "selective_reject": result.selective_p_value <= alpha,
                        "signal_selected": result.selected_feature == signal_gene,
                        "rank1_feature": rank1_feature,
                        "rank1_score": float(result.transcript.entries[0].transcript_score),
                        "transcript_order": _feature_order_from_transcript(result),
                        **sample_split,
                        "sample_split_reject": (
                            float(sample_split["sample_split_p_value"]) <= alpha
                        ),
                    }
                )
    return pd.DataFrame(rows)


def summarize_llm_panel_experiment(results: pd.DataFrame) -> pd.DataFrame:
    if results.empty:
        raise ValueError("results must not be empty")
    grouped = results.groupby(["effect_size", "tau"], sort=True)
    return grouped.agg(
        reps=("rep", "count"),
        protocol_follow_rate=("protocol_followed", "mean"),
        naive_reject_rate=("naive_reject", "mean"),
        selective_reject_rate=("selective_reject", "mean"),
        sample_split_reject_rate=("sample_split_reject", "mean"),
        signal_selection_rate=("signal_selected", "mean"),
        sample_split_signal_selection_rate=("sample_split_signal_selected", "mean"),
    ).reset_index()

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from selective_inference_sim.gaussian_stats import draw_gaussian_statistics, make_mean_vector
from selective_inference_sim.randomized_transcripts import (
    GaussianInferenceResult,
    gaussian_naive_inference,
    gaussian_sample_split_inference,
    randomized_transcript_inference,
)


def _row(
    *,
    experiment: str,
    result: GaussianInferenceResult,
    rep: int,
    alpha: float,
    tau: float | None,
    effect_size: float,
    signal_index: int,
) -> dict[str, int | float | str | bool | None]:
    return {
        "experiment": experiment,
        "method": result.method,
        "p": result.p,
        "rep": rep,
        "tau": tau,
        "feature_index": result.feature_index,
        "p_value": result.p_value,
        "rejected": result.p_value <= alpha,
        "effect_size": effect_size,
        "selected_is_signal": result.feature_index == signal_index,
        "mc_accepted": result.mc_accepted,
        "mc_total": result.mc_total,
    }


def _draw_split_statistics(
    means: np.ndarray,
    *,
    exploration_fraction: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    if exploration_fraction <= 0.0 or exploration_fraction >= 1.0:
        raise ValueError("exploration_fraction must be between 0 and 1")

    selection_means = means * np.sqrt(exploration_fraction)
    inference_means = means * np.sqrt(1.0 - exploration_fraction)
    selection = draw_gaussian_statistics(selection_means, rng=rng).statistics
    inference = draw_gaussian_statistics(inference_means, rng=rng).statistics
    return selection, inference


def run_randomized_transcript_null_experiment(
    *,
    p_values: Sequence[int],
    tau_values: Sequence[float],
    reps: int,
    alpha: float,
    seed: int,
    exploration_fraction: float = 0.5,
    target_acceptances: int = 2_000,
    batch_size: int = 20_000,
    max_draws: int = 2_000_000,
) -> pd.DataFrame:
    if reps < 1:
        raise ValueError("reps must be at least 1")

    rows: list[dict[str, int | float | str | bool | None]] = []
    seed_rng = np.random.default_rng(seed)

    for p in p_values:
        means = make_mean_vector(p=p)
        for rep in range(reps):
            full_rng = np.random.default_rng(int(seed_rng.integers(0, np.iinfo(np.int32).max)))
            split_rng = np.random.default_rng(int(seed_rng.integers(0, np.iinfo(np.int32).max)))
            full_statistics = draw_gaussian_statistics(means, rng=full_rng).statistics
            selection_statistics, inference_statistics = _draw_split_statistics(
                means,
                exploration_fraction=exploration_fraction,
                rng=split_rng,
            )

            rows.append(
                _row(
                    experiment="randomized_null",
                    result=gaussian_naive_inference(full_statistics),
                    rep=rep,
                    alpha=alpha,
                    tau=None,
                    effect_size=0.0,
                    signal_index=0,
                )
            )
            rows.append(
                _row(
                    experiment="randomized_null",
                    result=gaussian_sample_split_inference(
                        selection_statistics,
                        inference_statistics,
                    ),
                    rep=rep,
                    alpha=alpha,
                    tau=None,
                    effect_size=0.0,
                    signal_index=0,
                )
            )

            for tau in tau_values:
                rt_rng = np.random.default_rng(int(seed_rng.integers(0, np.iinfo(np.int32).max)))
                rows.append(
                    _row(
                        experiment="randomized_null",
                        result=randomized_transcript_inference(
                            full_statistics,
                            tau=tau,
                            rng=rt_rng,
                            target_acceptances=target_acceptances,
                            batch_size=batch_size,
                            max_draws=max_draws,
                        ),
                        rep=rep,
                        alpha=alpha,
                        tau=tau,
                        effect_size=0.0,
                        signal_index=0,
                    )
                )

    return pd.DataFrame(rows)


def run_randomized_transcript_power_experiment(
    *,
    p: int,
    effect_sizes: Sequence[float],
    tau_values: Sequence[float],
    reps: int,
    alpha: float,
    seed: int,
    signal_index: int = 0,
    exploration_fraction: float = 0.5,
    target_acceptances: int = 2_000,
    batch_size: int = 20_000,
    max_draws: int = 2_000_000,
) -> pd.DataFrame:
    if reps < 1:
        raise ValueError("reps must be at least 1")

    rows: list[dict[str, int | float | str | bool | None]] = []
    seed_rng = np.random.default_rng(seed)

    for effect_size in effect_sizes:
        means = make_mean_vector(
            p=p,
            nonzero_indices=(signal_index,),
            effect_size=effect_size,
        )
        for rep in range(reps):
            full_rng = np.random.default_rng(int(seed_rng.integers(0, np.iinfo(np.int32).max)))
            split_rng = np.random.default_rng(int(seed_rng.integers(0, np.iinfo(np.int32).max)))
            full_statistics = draw_gaussian_statistics(means, rng=full_rng).statistics
            selection_statistics, inference_statistics = _draw_split_statistics(
                means,
                exploration_fraction=exploration_fraction,
                rng=split_rng,
            )

            rows.append(
                _row(
                    experiment="randomized_power",
                    result=gaussian_naive_inference(full_statistics),
                    rep=rep,
                    alpha=alpha,
                    tau=None,
                    effect_size=effect_size,
                    signal_index=signal_index,
                )
            )
            rows.append(
                _row(
                    experiment="randomized_power",
                    result=gaussian_sample_split_inference(
                        selection_statistics,
                        inference_statistics,
                    ),
                    rep=rep,
                    alpha=alpha,
                    tau=None,
                    effect_size=effect_size,
                    signal_index=signal_index,
                )
            )

            for tau in tau_values:
                rt_rng = np.random.default_rng(int(seed_rng.integers(0, np.iinfo(np.int32).max)))
                rows.append(
                    _row(
                        experiment="randomized_power",
                        result=randomized_transcript_inference(
                            full_statistics,
                            tau=tau,
                            rng=rt_rng,
                            target_acceptances=target_acceptances,
                            batch_size=batch_size,
                            max_draws=max_draws,
                        ),
                        rep=rep,
                        alpha=alpha,
                        tau=tau,
                        effect_size=effect_size,
                        signal_index=signal_index,
                    )
                )

    return pd.DataFrame(rows)

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from selective_inference_sim.gaussian_stats import draw_gaussian_statistics, make_mean_vector
from selective_inference_sim.randomized_experiments import _draw_split_statistics
from selective_inference_sim.randomized_transcripts import (
    GaussianInferenceResult,
    gaussian_naive_inference,
    gaussian_sample_split_inference,
    randomized_transcript_inference,
)
from selective_inference_sim.repeated_transcripts import repeated_randomized_transcript_inference


def _row(
    *,
    experiment: str,
    result: GaussianInferenceResult,
    rep: int,
    alpha: float,
    tau: float | None,
    transcript_count: int | None,
    effect_size: float,
    signal_index: int,
) -> dict[str, int | float | str | bool | None]:
    return {
        "experiment": experiment,
        "method": result.method,
        "p": result.p,
        "rep": rep,
        "tau": tau,
        "transcript_count": transcript_count,
        "feature_index": result.feature_index,
        "p_value": result.p_value,
        "rejected": result.p_value <= alpha,
        "effect_size": effect_size,
        "selected_is_signal": result.feature_index == signal_index,
        "mc_accepted": result.mc_accepted,
        "mc_total": result.mc_total,
    }


def _append_all_methods(
    rows: list[dict[str, int | float | str | bool | None]],
    *,
    experiment: str,
    full_statistics: np.ndarray,
    selection_statistics: np.ndarray,
    inference_statistics: np.ndarray,
    tau_values: Sequence[float],
    transcript_counts: Sequence[int],
    rep: int,
    alpha: float,
    effect_size: float,
    signal_index: int,
    seed_rng: np.random.Generator,
    target_acceptances: int,
    batch_size: int,
    max_draws: int,
) -> None:
    rows.append(
        _row(
            experiment=experiment,
            result=gaussian_naive_inference(full_statistics),
            rep=rep,
            alpha=alpha,
            tau=None,
            transcript_count=None,
            effect_size=effect_size,
            signal_index=signal_index,
        )
    )
    rows.append(
        _row(
            experiment=experiment,
            result=gaussian_sample_split_inference(selection_statistics, inference_statistics),
            rep=rep,
            alpha=alpha,
            tau=None,
            transcript_count=None,
            effect_size=effect_size,
            signal_index=signal_index,
        )
    )

    for tau in tau_values:
        rt_rng = np.random.default_rng(int(seed_rng.integers(0, np.iinfo(np.int32).max)))
        rows.append(
            _row(
                experiment=experiment,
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
                transcript_count=1,
                effect_size=effect_size,
                signal_index=signal_index,
            )
        )

        for transcript_count in transcript_counts:
            repeated_rng = np.random.default_rng(
                int(seed_rng.integers(0, np.iinfo(np.int32).max))
            )
            rows.append(
                _row(
                    experiment=experiment,
                    result=repeated_randomized_transcript_inference(
                        full_statistics,
                        tau=tau,
                        transcript_count=transcript_count,
                        rng=repeated_rng,
                        target_acceptances=target_acceptances,
                        batch_size=batch_size,
                        max_draws=max_draws,
                    ),
                    rep=rep,
                    alpha=alpha,
                    tau=tau,
                    transcript_count=transcript_count,
                    effect_size=effect_size,
                    signal_index=signal_index,
                )
            )


def run_repeated_transcript_null_experiment(
    *,
    p_values: Sequence[int],
    tau_values: Sequence[float],
    transcript_counts: Sequence[int],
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
            _append_all_methods(
                rows,
                experiment="repeated_null",
                full_statistics=full_statistics,
                selection_statistics=selection_statistics,
                inference_statistics=inference_statistics,
                tau_values=tau_values,
                transcript_counts=transcript_counts,
                rep=rep,
                alpha=alpha,
                effect_size=0.0,
                signal_index=0,
                seed_rng=seed_rng,
                target_acceptances=target_acceptances,
                batch_size=batch_size,
                max_draws=max_draws,
            )

    return pd.DataFrame(rows)


def run_repeated_transcript_power_experiment(
    *,
    p: int,
    effect_sizes: Sequence[float],
    tau_values: Sequence[float],
    transcript_counts: Sequence[int],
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
            _append_all_methods(
                rows,
                experiment="repeated_power",
                full_statistics=full_statistics,
                selection_statistics=selection_statistics,
                inference_statistics=inference_statistics,
                tau_values=tau_values,
                transcript_counts=transcript_counts,
                rep=rep,
                alpha=alpha,
                effect_size=effect_size,
                signal_index=signal_index,
                seed_rng=seed_rng,
                target_acceptances=target_acceptances,
                batch_size=batch_size,
                max_draws=max_draws,
            )

    return pd.DataFrame(rows)

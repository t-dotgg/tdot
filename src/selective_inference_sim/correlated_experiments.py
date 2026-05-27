from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from selective_inference_sim.correlated_gaussian import (
    ar1_covariance,
    block_covariance,
    conditional_gaussian_parameters,
    draw_correlated_gaussian_statistics,
    equicorrelation_covariance,
    factor_covariance,
)
from selective_inference_sim.deterministic_experiments import (
    _split_repetition_counts,
    _spawn_child_seeds,
)
from selective_inference_sim.deterministic_transcripts import (
    randomized_transcript_conditional_quadrature_p_value,
    repeated_transcript_conditional_quadrature_p_value,
)
from selective_inference_sim.gaussian_stats import make_mean_vector
from selective_inference_sim.randomized_experiments import _draw_split_statistics
from selective_inference_sim.randomized_transcripts import (
    GaussianInferenceResult,
    gaussian_naive_inference,
    gaussian_sample_split_inference,
    select_randomized_transcript,
)
from selective_inference_sim.repeated_transcripts import select_repeated_randomized_transcripts


DEFAULT_SINGLE_TAU_VALUES = (0.5,)
DEFAULT_REPEATED_CONFIGS = ((1.0, 3), (1.0, 5))


def _covariance_for_kind(kind: str, *, p: int) -> np.ndarray:
    if kind == "equicorrelation":
        return equicorrelation_covariance(p=p, rho=0.3)
    if kind == "ar1":
        return ar1_covariance(p=p, rho=0.6)
    if kind == "block":
        return block_covariance(p=p, block_size=min(10, p), rho=0.5)
    if kind == "factor":
        return factor_covariance(p=p, factor_count=min(3, p), loading_scale=0.45)
    raise ValueError(f"unknown covariance kind: {kind}")


def _row(
    *,
    experiment: str,
    covariance_kind: str,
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
        "covariance_kind": covariance_kind,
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
    }


def _null_mean_for_selected(mean: np.ndarray, *, selected_index: int) -> np.ndarray:
    null_mean = mean.copy()
    null_mean[selected_index] = 0.0
    return null_mean


def _conditional_single_inference(
    statistics: np.ndarray,
    *,
    tau: float,
    rng: np.random.Generator,
    precision: np.ndarray,
    null_mean: np.ndarray,
    outer_nodes: int,
    hermite_nodes: int,
) -> GaussianInferenceResult:
    selection = select_randomized_transcript(statistics, tau=tau, rng=rng)
    conditional_mean, conditional_sd = conditional_gaussian_parameters(
        statistics,
        precision=precision,
        selected_index=selection.feature_index,
        null_mean=_null_mean_for_selected(null_mean, selected_index=selection.feature_index),
    )
    p_value_result = randomized_transcript_conditional_quadrature_p_value(
        statistics,
        selected_index=selection.feature_index,
        tau=tau,
        conditional_mean=conditional_mean,
        conditional_sd=conditional_sd,
        outer_nodes=outer_nodes,
        hermite_nodes=hermite_nodes,
    )
    return GaussianInferenceResult(
        method="randomized_transcript_conditional_quadrature",
        feature_index=selection.feature_index,
        p_value=p_value_result.p_value,
        p=int(statistics.shape[0]),
        tau=float(tau),
    )


def _conditional_repeated_inference(
    statistics: np.ndarray,
    *,
    tau: float,
    transcript_count: int,
    rng: np.random.Generator,
    precision: np.ndarray,
    null_mean: np.ndarray,
    outer_nodes: int,
    hermite_nodes: int,
) -> GaussianInferenceResult:
    selection = select_repeated_randomized_transcripts(
        statistics,
        tau=tau,
        transcript_count=transcript_count,
        rng=rng,
    )
    conditional_mean, conditional_sd = conditional_gaussian_parameters(
        statistics,
        precision=precision,
        selected_index=selection.feature_index,
        null_mean=_null_mean_for_selected(null_mean, selected_index=selection.feature_index),
    )
    p_value_result = repeated_transcript_conditional_quadrature_p_value(
        statistics,
        selected_index=selection.feature_index,
        tau=tau,
        transcript_count=transcript_count,
        conditional_mean=conditional_mean,
        conditional_sd=conditional_sd,
        outer_nodes=outer_nodes,
        hermite_nodes=hermite_nodes,
    )
    return GaussianInferenceResult(
        method="repeated_transcript_conditional_quadrature",
        feature_index=selection.feature_index,
        p_value=p_value_result.p_value,
        p=int(statistics.shape[0]),
        tau=float(tau),
    )


def _draw_correlated_split_statistics(
    mean: np.ndarray,
    *,
    covariance: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    selection = draw_correlated_gaussian_statistics(mean, covariance=covariance, rng=rng)
    inference = draw_correlated_gaussian_statistics(mean, covariance=covariance, rng=rng)
    return selection.statistics, inference.statistics


def _append_methods(
    rows: list[dict[str, int | float | str | bool | None]],
    *,
    experiment: str,
    covariance_kind: str,
    full_statistics: np.ndarray,
    selection_statistics: np.ndarray,
    inference_statistics: np.ndarray,
    precision: np.ndarray,
    mean: np.ndarray,
    single_tau_values: Sequence[float],
    repeated_configs: Sequence[tuple[float, int]],
    rep: int,
    alpha: float,
    effect_size: float,
    signal_index: int,
    seed_rng: np.random.Generator,
    outer_nodes: int,
    hermite_nodes: int,
) -> None:
    rows.append(
        _row(
            experiment=experiment,
            covariance_kind=covariance_kind,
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
            covariance_kind=covariance_kind,
            result=gaussian_sample_split_inference(selection_statistics, inference_statistics),
            rep=rep,
            alpha=alpha,
            tau=None,
            transcript_count=None,
            effect_size=effect_size,
            signal_index=signal_index,
        )
    )

    for tau in single_tau_values:
        method_rng = np.random.default_rng(int(seed_rng.integers(0, np.iinfo(np.int32).max)))
        rows.append(
            _row(
                experiment=experiment,
                covariance_kind=covariance_kind,
                result=_conditional_single_inference(
                    full_statistics,
                    tau=tau,
                    rng=method_rng,
                    precision=precision,
                    null_mean=mean,
                    outer_nodes=outer_nodes,
                    hermite_nodes=hermite_nodes,
                ),
                rep=rep,
                alpha=alpha,
                tau=tau,
                transcript_count=1,
                effect_size=effect_size,
                signal_index=signal_index,
            )
        )

    for tau, transcript_count in repeated_configs:
        method_rng = np.random.default_rng(int(seed_rng.integers(0, np.iinfo(np.int32).max)))
        rows.append(
            _row(
                experiment=experiment,
                covariance_kind=covariance_kind,
                result=_conditional_repeated_inference(
                    full_statistics,
                    tau=tau,
                    transcript_count=transcript_count,
                    rng=method_rng,
                    precision=precision,
                    null_mean=mean,
                    outer_nodes=outer_nodes,
                    hermite_nodes=hermite_nodes,
                ),
                rep=rep,
                alpha=alpha,
                tau=tau,
                transcript_count=transcript_count,
                effect_size=effect_size,
                signal_index=signal_index,
            )
        )


def run_correlated_synthetic_null_experiment(
    *,
    covariance_kinds: Sequence[str],
    p: int,
    reps: int,
    jobs: int,
    alpha: float,
    seed: int,
    single_tau_values: Sequence[float] = DEFAULT_SINGLE_TAU_VALUES,
    repeated_configs: Sequence[tuple[float, int]] = DEFAULT_REPEATED_CONFIGS,
    outer_nodes: int = 15,
    hermite_nodes: int = 11,
) -> pd.DataFrame:
    if jobs != 1:
        return _run_parallel_null(
            covariance_kinds=covariance_kinds,
            p=p,
            reps=reps,
            jobs=jobs,
            alpha=alpha,
            seed=seed,
            single_tau_values=single_tau_values,
            repeated_configs=repeated_configs,
            outer_nodes=outer_nodes,
            hermite_nodes=hermite_nodes,
        )
    if reps < 1:
        raise ValueError("reps must be at least 1")

    rows: list[dict[str, int | float | str | bool | None]] = []
    seed_rng = np.random.default_rng(seed)
    mean = make_mean_vector(p=p)

    for covariance_kind in covariance_kinds:
        covariance = _covariance_for_kind(covariance_kind, p=p)
        precision = np.linalg.inv(covariance)
        for rep in range(reps):
            full_rng = np.random.default_rng(int(seed_rng.integers(0, np.iinfo(np.int32).max)))
            split_rng = np.random.default_rng(int(seed_rng.integers(0, np.iinfo(np.int32).max)))
            full_statistics = draw_correlated_gaussian_statistics(
                mean,
                covariance=covariance,
                rng=full_rng,
            ).statistics
            selection_statistics, inference_statistics = _draw_correlated_split_statistics(
                mean,
                covariance=covariance,
                rng=split_rng,
            )
            _append_methods(
                rows,
                experiment="correlated_null",
                covariance_kind=covariance_kind,
                full_statistics=full_statistics,
                selection_statistics=selection_statistics,
                inference_statistics=inference_statistics,
                precision=precision,
                mean=mean,
                single_tau_values=single_tau_values,
                repeated_configs=repeated_configs,
                rep=rep,
                alpha=alpha,
                effect_size=0.0,
                signal_index=0,
                seed_rng=seed_rng,
                outer_nodes=outer_nodes,
                hermite_nodes=hermite_nodes,
            )

    return pd.DataFrame(rows)


def run_correlated_synthetic_power_experiment(
    *,
    covariance_kinds: Sequence[str],
    p: int,
    effect_sizes: Sequence[float],
    reps: int,
    jobs: int,
    alpha: float,
    seed: int,
    signal_index: int = 0,
    single_tau_values: Sequence[float] = DEFAULT_SINGLE_TAU_VALUES,
    repeated_configs: Sequence[tuple[float, int]] = DEFAULT_REPEATED_CONFIGS,
    outer_nodes: int = 15,
    hermite_nodes: int = 11,
) -> pd.DataFrame:
    if jobs != 1:
        return _run_parallel_power(
            covariance_kinds=covariance_kinds,
            p=p,
            effect_sizes=effect_sizes,
            reps=reps,
            jobs=jobs,
            alpha=alpha,
            seed=seed,
            signal_index=signal_index,
            single_tau_values=single_tau_values,
            repeated_configs=repeated_configs,
            outer_nodes=outer_nodes,
            hermite_nodes=hermite_nodes,
        )
    if reps < 1:
        raise ValueError("reps must be at least 1")

    rows: list[dict[str, int | float | str | bool | None]] = []
    seed_rng = np.random.default_rng(seed)

    for covariance_kind in covariance_kinds:
        covariance = _covariance_for_kind(covariance_kind, p=p)
        precision = np.linalg.inv(covariance)
        for effect_size in effect_sizes:
            mean = make_mean_vector(
                p=p,
                nonzero_indices=(signal_index,),
                effect_size=effect_size,
            )
            for rep in range(reps):
                full_rng = np.random.default_rng(
                    int(seed_rng.integers(0, np.iinfo(np.int32).max))
                )
                split_rng = np.random.default_rng(
                    int(seed_rng.integers(0, np.iinfo(np.int32).max))
                )
                full_statistics = draw_correlated_gaussian_statistics(
                    mean,
                    covariance=covariance,
                    rng=full_rng,
                ).statistics
                selection_statistics, inference_statistics = _draw_correlated_split_statistics(
                    mean,
                    covariance=covariance,
                    rng=split_rng,
                )
                _append_methods(
                    rows,
                    experiment="correlated_power",
                    covariance_kind=covariance_kind,
                    full_statistics=full_statistics,
                    selection_statistics=selection_statistics,
                    inference_statistics=inference_statistics,
                    precision=precision,
                    mean=mean,
                    single_tau_values=single_tau_values,
                    repeated_configs=repeated_configs,
                    rep=rep,
                    alpha=alpha,
                    effect_size=effect_size,
                    signal_index=signal_index,
                    seed_rng=seed_rng,
                    outer_nodes=outer_nodes,
                    hermite_nodes=hermite_nodes,
                )

    return pd.DataFrame(rows)


def _run_null_chunk(task: dict[str, object]) -> pd.DataFrame:
    results = run_correlated_synthetic_null_experiment(
        covariance_kinds=task["covariance_kinds"],
        p=task["p"],
        reps=task["reps"],
        jobs=1,
        alpha=task["alpha"],
        seed=task["seed"],
        single_tau_values=task["single_tau_values"],
        repeated_configs=task["repeated_configs"],
        outer_nodes=task["outer_nodes"],
        hermite_nodes=task["hermite_nodes"],
    )
    if task["rep_offset"] == 0:
        return results
    shifted = results.copy()
    shifted["rep"] = shifted["rep"] + task["rep_offset"]
    return shifted


def _run_power_chunk(task: dict[str, object]) -> pd.DataFrame:
    results = run_correlated_synthetic_power_experiment(
        covariance_kinds=task["covariance_kinds"],
        p=task["p"],
        effect_sizes=task["effect_sizes"],
        reps=task["reps"],
        jobs=1,
        alpha=task["alpha"],
        seed=task["seed"],
        signal_index=task["signal_index"],
        single_tau_values=task["single_tau_values"],
        repeated_configs=task["repeated_configs"],
        outer_nodes=task["outer_nodes"],
        hermite_nodes=task["hermite_nodes"],
    )
    if task["rep_offset"] == 0:
        return results
    shifted = results.copy()
    shifted["rep"] = shifted["rep"] + task["rep_offset"]
    return shifted


def _map_chunks(worker, tasks: list[dict[str, object]]) -> list[pd.DataFrame]:
    try:
        with ProcessPoolExecutor(max_workers=len(tasks)) as executor:
            return list(executor.map(worker, tasks))
    except (NotImplementedError, PermissionError):
        return [worker(task) for task in tasks]


def _run_parallel_null(
    *,
    covariance_kinds: Sequence[str],
    p: int,
    reps: int,
    jobs: int,
    alpha: float,
    seed: int,
    single_tau_values: Sequence[float],
    repeated_configs: Sequence[tuple[float, int]],
    outer_nodes: int,
    hermite_nodes: int,
) -> pd.DataFrame:
    chunk_counts = _split_repetition_counts(reps=reps, jobs=jobs)
    child_seeds = _spawn_child_seeds(seed=seed, count=len(chunk_counts))
    tasks: list[dict[str, object]] = []
    rep_offset = 0
    for chunk_reps, child_seed in zip(chunk_counts, child_seeds, strict=True):
        tasks.append(
            {
                "covariance_kinds": tuple(covariance_kinds),
                "p": p,
                "reps": chunk_reps,
                "alpha": alpha,
                "seed": child_seed,
                "single_tau_values": tuple(single_tau_values),
                "repeated_configs": tuple(repeated_configs),
                "outer_nodes": outer_nodes,
                "hermite_nodes": hermite_nodes,
                "rep_offset": rep_offset,
            }
        )
        rep_offset += chunk_reps
    return pd.concat(_map_chunks(_run_null_chunk, tasks), ignore_index=True)


def _run_parallel_power(
    *,
    covariance_kinds: Sequence[str],
    p: int,
    effect_sizes: Sequence[float],
    reps: int,
    jobs: int,
    alpha: float,
    seed: int,
    signal_index: int,
    single_tau_values: Sequence[float],
    repeated_configs: Sequence[tuple[float, int]],
    outer_nodes: int,
    hermite_nodes: int,
) -> pd.DataFrame:
    chunk_counts = _split_repetition_counts(reps=reps, jobs=jobs)
    child_seeds = _spawn_child_seeds(seed=seed, count=len(chunk_counts))
    tasks: list[dict[str, object]] = []
    rep_offset = 0
    for chunk_reps, child_seed in zip(chunk_counts, child_seeds, strict=True):
        tasks.append(
            {
                "covariance_kinds": tuple(covariance_kinds),
                "p": p,
                "effect_sizes": tuple(effect_sizes),
                "reps": chunk_reps,
                "alpha": alpha,
                "seed": child_seed,
                "signal_index": signal_index,
                "single_tau_values": tuple(single_tau_values),
                "repeated_configs": tuple(repeated_configs),
                "outer_nodes": outer_nodes,
                "hermite_nodes": hermite_nodes,
                "rep_offset": rep_offset,
            }
        )
        rep_offset += chunk_reps
    return pd.concat(_map_chunks(_run_power_chunk, tasks), ignore_index=True)

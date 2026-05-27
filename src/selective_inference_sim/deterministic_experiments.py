from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from selective_inference_sim.deterministic_transcripts import (
    randomized_transcript_quadrature_inference,
    repeated_transcript_quadrature_inference,
)
from selective_inference_sim.gaussian_stats import draw_gaussian_statistics, make_mean_vector
from selective_inference_sim.randomized_experiments import _draw_split_statistics
from selective_inference_sim.randomized_transcripts import (
    GaussianInferenceResult,
    gaussian_naive_inference,
    gaussian_sample_split_inference,
)


def _split_repetition_counts(*, reps: int, jobs: int) -> tuple[int, ...]:
    if reps < 1:
        raise ValueError("reps must be at least 1")
    if jobs < 1:
        raise ValueError("jobs must be at least 1")

    worker_count = min(reps, jobs)
    base_count, remainder = divmod(reps, worker_count)
    return tuple(base_count + int(index < remainder) for index in range(worker_count))


def _spawn_child_seeds(*, seed: int, count: int) -> tuple[int, ...]:
    seed_sequence = np.random.SeedSequence(seed)
    return tuple(
        int(child.generate_state(1, dtype=np.uint32)[0])
        for child in seed_sequence.spawn(count)
    )


def _apply_rep_offset(results: pd.DataFrame, *, rep_offset: int) -> pd.DataFrame:
    if rep_offset == 0:
        return results
    offset_results = results.copy()
    offset_results["rep"] = offset_results["rep"] + rep_offset
    return offset_results


def _run_null_chunk(task: dict[str, object]) -> pd.DataFrame:
    results = run_deterministic_transcript_null_experiment(
        p_values=task["p_values"],
        tau_values=task["tau_values"],
        transcript_counts=task["transcript_counts"],
        single_tau_values=task["single_tau_values"],
        repeated_configs=task["repeated_configs"],
        reps=task["reps"],
        alpha=task["alpha"],
        seed=task["seed"],
        exploration_fraction=task["exploration_fraction"],
        outer_nodes=task["outer_nodes"],
        hermite_nodes=task["hermite_nodes"],
    )
    return _apply_rep_offset(results, rep_offset=task["rep_offset"])


def _run_power_chunk(task: dict[str, object]) -> pd.DataFrame:
    results = run_deterministic_transcript_power_experiment(
        p=task["p"],
        effect_sizes=task["effect_sizes"],
        tau_values=task["tau_values"],
        transcript_counts=task["transcript_counts"],
        single_tau_values=task["single_tau_values"],
        repeated_configs=task["repeated_configs"],
        reps=task["reps"],
        alpha=task["alpha"],
        seed=task["seed"],
        signal_index=task["signal_index"],
        exploration_fraction=task["exploration_fraction"],
        outer_nodes=task["outer_nodes"],
        hermite_nodes=task["hermite_nodes"],
    )
    return _apply_rep_offset(results, rep_offset=task["rep_offset"])


def _map_chunks(worker, tasks: list[dict[str, object]]) -> list[pd.DataFrame]:
    try:
        with ProcessPoolExecutor(max_workers=len(tasks)) as executor:
            return list(executor.map(worker, tasks))
    except (NotImplementedError, PermissionError):
        return [worker(task) for task in tasks]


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
    }


def _append_methods(
    rows: list[dict[str, int | float | str | bool | None]],
    *,
    experiment: str,
    full_statistics: np.ndarray,
    selection_statistics: np.ndarray,
    inference_statistics: np.ndarray,
    tau_values: Sequence[float],
    transcript_counts: Sequence[int],
    single_tau_values: Sequence[float] | None = None,
    repeated_configs: Sequence[tuple[float, int]] | None = None,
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

    method_grid: list[tuple[str, float, int | None]] = []
    if single_tau_values is None and repeated_configs is None:
        for tau in tau_values:
            method_grid.append(("single", tau, None))
            method_grid.extend(
                ("repeated", tau, transcript_count)
                for transcript_count in transcript_counts
            )
    else:
        method_grid.extend(("single", tau, None) for tau in tuple(single_tau_values or ()))
        method_grid.extend(
            ("repeated", tau, transcript_count)
            for tau, transcript_count in tuple(repeated_configs or ())
        )

    for method_kind, tau, transcript_count in method_grid:
        method_rng = np.random.default_rng(int(seed_rng.integers(0, np.iinfo(np.int32).max)))
        if method_kind == "single":
            result = randomized_transcript_quadrature_inference(
                full_statistics,
                tau=tau,
                rng=method_rng,
                outer_nodes=outer_nodes,
                hermite_nodes=hermite_nodes,
            )
            row_transcript_count = 1
        else:
            if transcript_count is None:
                raise RuntimeError("repeated transcript method requires transcript_count")
            result = repeated_transcript_quadrature_inference(
                full_statistics,
                tau=tau,
                transcript_count=transcript_count,
                rng=method_rng,
                outer_nodes=outer_nodes,
                hermite_nodes=hermite_nodes,
            )
            row_transcript_count = transcript_count

        rows.append(
            _row(
                experiment=experiment,
                result=result,
                rep=rep,
                alpha=alpha,
                tau=tau,
                transcript_count=row_transcript_count,
                effect_size=effect_size,
                signal_index=signal_index,
            )
        )


def run_deterministic_transcript_null_experiment(
    *,
    p_values: Sequence[int],
    tau_values: Sequence[float],
    transcript_counts: Sequence[int],
    single_tau_values: Sequence[float] | None = None,
    repeated_configs: Sequence[tuple[float, int]] | None = None,
    reps: int,
    alpha: float,
    seed: int,
    exploration_fraction: float = 0.5,
    outer_nodes: int = 31,
    hermite_nodes: int = 25,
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
            _append_methods(
                rows,
                experiment="deterministic_null",
                full_statistics=full_statistics,
                selection_statistics=selection_statistics,
                inference_statistics=inference_statistics,
                tau_values=tau_values,
                transcript_counts=transcript_counts,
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


def run_parallel_deterministic_transcript_null_experiment(
    *,
    p_values: Sequence[int],
    tau_values: Sequence[float],
    transcript_counts: Sequence[int],
    single_tau_values: Sequence[float] | None = None,
    repeated_configs: Sequence[tuple[float, int]] | None = None,
    reps: int,
    jobs: int,
    alpha: float,
    seed: int,
    exploration_fraction: float = 0.5,
    outer_nodes: int = 31,
    hermite_nodes: int = 25,
) -> pd.DataFrame:
    if jobs == 1:
        return run_deterministic_transcript_null_experiment(
            p_values=p_values,
            tau_values=tau_values,
            transcript_counts=transcript_counts,
            single_tau_values=single_tau_values,
            repeated_configs=repeated_configs,
            reps=reps,
            alpha=alpha,
            seed=seed,
            exploration_fraction=exploration_fraction,
            outer_nodes=outer_nodes,
            hermite_nodes=hermite_nodes,
        )

    chunk_counts = _split_repetition_counts(reps=reps, jobs=jobs)
    child_seeds = _spawn_child_seeds(seed=seed, count=len(chunk_counts))
    tasks: list[dict[str, object]] = []
    rep_offset = 0
    for chunk_reps, child_seed in zip(chunk_counts, child_seeds, strict=True):
        tasks.append(
            {
                "p_values": tuple(p_values),
                "tau_values": tuple(tau_values),
                "transcript_counts": tuple(transcript_counts),
                "single_tau_values": None
                if single_tau_values is None
                else tuple(single_tau_values),
                "repeated_configs": None
                if repeated_configs is None
                else tuple(repeated_configs),
                "reps": chunk_reps,
                "alpha": alpha,
                "seed": child_seed,
                "exploration_fraction": exploration_fraction,
                "outer_nodes": outer_nodes,
                "hermite_nodes": hermite_nodes,
                "rep_offset": rep_offset,
            }
        )
        rep_offset += chunk_reps

    frames = _map_chunks(_run_null_chunk, tasks)
    return pd.concat(frames, ignore_index=True)


def run_deterministic_transcript_power_experiment(
    *,
    p: int,
    effect_sizes: Sequence[float],
    tau_values: Sequence[float],
    transcript_counts: Sequence[int],
    single_tau_values: Sequence[float] | None = None,
    repeated_configs: Sequence[tuple[float, int]] | None = None,
    reps: int,
    alpha: float,
    seed: int,
    signal_index: int = 0,
    exploration_fraction: float = 0.5,
    outer_nodes: int = 31,
    hermite_nodes: int = 25,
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
            _append_methods(
                rows,
                experiment="deterministic_power",
                full_statistics=full_statistics,
                selection_statistics=selection_statistics,
                inference_statistics=inference_statistics,
                tau_values=tau_values,
                transcript_counts=transcript_counts,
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


def run_parallel_deterministic_transcript_power_experiment(
    *,
    p: int,
    effect_sizes: Sequence[float],
    tau_values: Sequence[float],
    transcript_counts: Sequence[int],
    single_tau_values: Sequence[float] | None = None,
    repeated_configs: Sequence[tuple[float, int]] | None = None,
    reps: int,
    jobs: int,
    alpha: float,
    seed: int,
    signal_index: int = 0,
    exploration_fraction: float = 0.5,
    outer_nodes: int = 31,
    hermite_nodes: int = 25,
) -> pd.DataFrame:
    if jobs == 1:
        return run_deterministic_transcript_power_experiment(
            p=p,
            effect_sizes=effect_sizes,
            tau_values=tau_values,
            transcript_counts=transcript_counts,
            single_tau_values=single_tau_values,
            repeated_configs=repeated_configs,
            reps=reps,
            alpha=alpha,
            seed=seed,
            signal_index=signal_index,
            exploration_fraction=exploration_fraction,
            outer_nodes=outer_nodes,
            hermite_nodes=hermite_nodes,
        )

    chunk_counts = _split_repetition_counts(reps=reps, jobs=jobs)
    child_seeds = _spawn_child_seeds(seed=seed, count=len(chunk_counts))
    tasks: list[dict[str, object]] = []
    rep_offset = 0
    for chunk_reps, child_seed in zip(chunk_counts, child_seeds, strict=True):
        tasks.append(
            {
                "p": p,
                "effect_sizes": tuple(effect_sizes),
                "tau_values": tuple(tau_values),
                "transcript_counts": tuple(transcript_counts),
                "single_tau_values": None
                if single_tau_values is None
                else tuple(single_tau_values),
                "repeated_configs": None
                if repeated_configs is None
                else tuple(repeated_configs),
                "reps": chunk_reps,
                "alpha": alpha,
                "seed": child_seed,
                "signal_index": signal_index,
                "exploration_fraction": exploration_fraction,
                "outer_nodes": outer_nodes,
                "hermite_nodes": hermite_nodes,
                "rep_offset": rep_offset,
            }
        )
        rep_offset += chunk_reps

    frames = _map_chunks(_run_power_chunk, tasks)
    return pd.concat(frames, ignore_index=True)

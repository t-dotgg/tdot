from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from selective_inference_sim.data import generate_gaussian_linear_data
from selective_inference_sim.protocols import (
    InferenceResult,
    naive_inference,
    sample_split_inference,
)


def _result_row(
    *,
    experiment: str,
    method_result: InferenceResult,
    n: int,
    p: int,
    rep: int,
    alpha: float,
    effect_size: float | None = None,
) -> dict[str, int | float | str | bool | None]:
    return {
        "experiment": experiment,
        "method": method_result.method,
        "n": n,
        "p": p,
        "rep": rep,
        "feature_index": method_result.feature_index,
        "p_value": method_result.p_value,
        "rejected": method_result.p_value <= alpha,
        "exploration_n": method_result.exploration_n,
        "inference_n": method_result.inference_n,
        "effect_size": effect_size,
    }


def run_null_experiment(
    *,
    n: int,
    p_values: Sequence[int],
    reps: int,
    alpha: float,
    seed: int,
    exploration_fraction: float = 0.5,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, int | float | str | bool | None]] = []

    for p in p_values:
        for rep in range(reps):
            data_seed = int(rng.integers(0, np.iinfo(np.int32).max))
            split_seed = int(rng.integers(0, np.iinfo(np.int32).max))
            data = generate_gaussian_linear_data(n=n, p=p, rng=np.random.default_rng(data_seed))

            rows.append(
                _result_row(
                    experiment="null",
                    method_result=naive_inference(data),
                    n=n,
                    p=p,
                    rep=rep,
                    alpha=alpha,
                )
            )
            rows.append(
                _result_row(
                    experiment="null",
                    method_result=sample_split_inference(
                        data,
                        exploration_fraction=exploration_fraction,
                        rng=np.random.default_rng(split_seed),
                    ),
                    n=n,
                    p=p,
                    rep=rep,
                    alpha=alpha,
                )
            )

    result = pd.DataFrame(rows)
    return result.drop(columns=["effect_size"])


def run_power_experiment(
    *,
    n: int,
    p: int,
    effect_sizes: Sequence[float],
    reps: int,
    alpha: float,
    seed: int,
    exploration_fraction: float = 0.5,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, int | float | str | bool | None]] = []

    for effect_size in effect_sizes:
        for rep in range(reps):
            data_seed = int(rng.integers(0, np.iinfo(np.int32).max))
            split_seed = int(rng.integers(0, np.iinfo(np.int32).max))
            data = generate_gaussian_linear_data(
                n=n,
                p=p,
                nonzero_indices=(0,),
                effect_size=effect_size,
                rng=np.random.default_rng(data_seed),
            )

            rows.append(
                _result_row(
                    experiment="power",
                    method_result=naive_inference(data),
                    n=n,
                    p=p,
                    rep=rep,
                    alpha=alpha,
                    effect_size=effect_size,
                )
            )
            rows.append(
                _result_row(
                    experiment="power",
                    method_result=sample_split_inference(
                        data,
                        exploration_fraction=exploration_fraction,
                        rng=np.random.default_rng(split_seed),
                    ),
                    n=n,
                    p=p,
                    rep=rep,
                    alpha=alpha,
                    effect_size=effect_size,
                )
            )

    return pd.DataFrame(rows)

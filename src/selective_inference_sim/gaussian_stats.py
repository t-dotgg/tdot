from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import stats


@dataclass(frozen=True)
class GaussianStatisticSample:
    statistics: NDArray[np.float64]
    means: NDArray[np.float64]


def make_mean_vector(
    *,
    p: int,
    nonzero_indices: Iterable[int] = (),
    effect_size: float = 0.0,
) -> NDArray[np.float64]:
    if p < 1:
        raise ValueError("p must be at least 1")

    means = np.zeros(p, dtype=np.float64)
    for index in nonzero_indices:
        if index < 0 or index >= p:
            raise ValueError(f"nonzero index {index} is outside 0..{p - 1}")
        means[index] = effect_size
    return means


def draw_gaussian_statistics(
    means: NDArray[np.float64],
    *,
    rng: np.random.Generator,
) -> GaussianStatisticSample:
    if means.ndim != 1:
        raise ValueError("means must be one-dimensional")
    if means.shape[0] < 1:
        raise ValueError("means must contain at least one entry")

    statistics = rng.normal(loc=means, scale=1.0, size=means.shape[0])
    return GaussianStatisticSample(
        statistics=statistics.astype(np.float64),
        means=means.astype(np.float64, copy=True),
    )


def one_sided_gaussian_p_value(statistic: float) -> float:
    return float(stats.norm.sf(statistic))

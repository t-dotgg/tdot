from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class SimulatedData:
    x: NDArray[np.float64]
    y: NDArray[np.float64]
    beta: NDArray[np.float64]


def generate_gaussian_linear_data(
    *,
    n: int,
    p: int,
    nonzero_indices: Iterable[int] = (),
    effect_size: float = 0.0,
    noise_sd: float = 1.0,
    rng: np.random.Generator,
) -> SimulatedData:
    if n < 3:
        raise ValueError("n must be at least 3 for correlation tests")
    if p < 1:
        raise ValueError("p must be at least 1")
    if noise_sd <= 0:
        raise ValueError("noise_sd must be positive")

    x = rng.normal(loc=0.0, scale=1.0, size=(n, p))
    beta = np.zeros(p, dtype=np.float64)

    for index in nonzero_indices:
        if index < 0 or index >= p:
            raise ValueError(f"nonzero index {index} is outside 0..{p - 1}")
        beta[index] = effect_size

    signal = x @ beta
    noise = rng.normal(loc=0.0, scale=noise_sd, size=n)
    y = signal + noise

    return SimulatedData(x=x.astype(np.float64), y=y.astype(np.float64), beta=beta)

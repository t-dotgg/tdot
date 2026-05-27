from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class CorrelatedGaussianDraw:
    statistics: NDArray[np.float64]
    mean: NDArray[np.float64]
    covariance: NDArray[np.float64]


def _validate_dimension(*, p: int) -> None:
    if p < 2:
        raise ValueError("p must be at least 2")


def _as_correlation(covariance: NDArray[np.float64]) -> NDArray[np.float64]:
    scales = np.sqrt(np.diag(covariance))
    return covariance / np.outer(scales, scales)


def _validate_covariance(covariance: NDArray[np.float64]) -> NDArray[np.float64]:
    covariance = np.asarray(covariance, dtype=np.float64)
    if covariance.ndim != 2 or covariance.shape[0] != covariance.shape[1]:
        raise ValueError("covariance must be a square matrix")
    if not np.allclose(covariance, covariance.T):
        raise ValueError("covariance must be symmetric")
    if np.linalg.eigvalsh(covariance).min() <= 0.0:
        raise ValueError("covariance must be positive definite")
    return covariance


def equicorrelation_covariance(*, p: int, rho: float) -> NDArray[np.float64]:
    _validate_dimension(p=p)
    if rho <= -1.0 / (p - 1) or rho >= 1.0:
        raise ValueError("rho must be inside the positive-definite equicorrelation range")
    covariance = np.full((p, p), rho, dtype=np.float64)
    np.fill_diagonal(covariance, 1.0)
    return covariance


def ar1_covariance(*, p: int, rho: float) -> NDArray[np.float64]:
    _validate_dimension(p=p)
    if abs(rho) >= 1.0:
        raise ValueError("rho must satisfy abs(rho) < 1")
    indices = np.arange(p)
    return rho ** np.abs(indices[:, np.newaxis] - indices[np.newaxis, :])


def block_covariance(*, p: int, block_size: int, rho: float) -> NDArray[np.float64]:
    _validate_dimension(p=p)
    if block_size < 1:
        raise ValueError("block_size must be at least 1")
    if rho <= -1.0 / max(block_size - 1, 1) or rho >= 1.0:
        raise ValueError("rho must keep each block positive definite")

    covariance = np.eye(p, dtype=np.float64)
    for start in range(0, p, block_size):
        end = min(start + block_size, p)
        covariance[start:end, start:end] = rho
        np.fill_diagonal(covariance[start:end, start:end], 1.0)
    return covariance


def factor_covariance(
    *,
    p: int,
    factor_count: int,
    loading_scale: float,
    uniqueness: float = 1.0,
) -> NDArray[np.float64]:
    _validate_dimension(p=p)
    if factor_count < 1:
        raise ValueError("factor_count must be at least 1")
    if loading_scale <= 0.0:
        raise ValueError("loading_scale must be positive")
    if uniqueness <= 0.0:
        raise ValueError("uniqueness must be positive")

    grid = np.linspace(0.0, 1.0, p, endpoint=False)
    loadings = np.empty((p, factor_count), dtype=np.float64)
    for factor_index in range(factor_count):
        frequency = factor_index + 1
        loadings[:, factor_index] = loading_scale * np.cos(2.0 * np.pi * frequency * grid)

    covariance = loadings @ loadings.T + uniqueness * np.eye(p, dtype=np.float64)
    return _as_correlation(covariance)


def draw_correlated_gaussian_statistics(
    mean: NDArray[np.float64],
    *,
    covariance: NDArray[np.float64],
    rng: np.random.Generator,
) -> CorrelatedGaussianDraw:
    mean = np.asarray(mean, dtype=np.float64)
    covariance = _validate_covariance(covariance)
    if mean.ndim != 1:
        raise ValueError("mean must be one-dimensional")
    if covariance.shape[0] != mean.shape[0]:
        raise ValueError("mean and covariance dimensions must match")

    statistics = rng.multivariate_normal(mean=mean, cov=covariance)
    return CorrelatedGaussianDraw(
        statistics=statistics.astype(np.float64),
        mean=mean,
        covariance=covariance,
    )


def conditional_gaussian_parameters(
    statistics: NDArray[np.float64],
    *,
    precision: NDArray[np.float64],
    selected_index: int,
    null_mean: NDArray[np.float64],
) -> tuple[float, float]:
    statistics = np.asarray(statistics, dtype=np.float64)
    precision = np.asarray(precision, dtype=np.float64)
    null_mean = np.asarray(null_mean, dtype=np.float64)
    if statistics.ndim != 1:
        raise ValueError("statistics must be one-dimensional")
    if precision.shape != (statistics.shape[0], statistics.shape[0]):
        raise ValueError("precision shape must match statistics")
    if null_mean.shape != statistics.shape:
        raise ValueError("null_mean shape must match statistics")
    if selected_index < 0 or selected_index >= statistics.shape[0]:
        raise ValueError("selected_index must be inside the statistic vector")

    diagonal = float(precision[selected_index, selected_index])
    if diagonal <= 0.0:
        raise ValueError("precision diagonal must be positive")
    nonselected = np.arange(statistics.shape[0]) != selected_index
    residual = statistics[nonselected] - null_mean[nonselected]
    mean = float(
        null_mean[selected_index]
        - precision[selected_index, nonselected] @ residual / diagonal
    )
    sd = float(np.sqrt(1.0 / diagonal))
    return mean, sd

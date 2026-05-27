from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import stats


@dataclass(frozen=True)
class FeatureTestResult:
    feature_index: int
    statistic: float
    p_value: float


def pearson_test(
    x_column: NDArray[np.float64],
    y: NDArray[np.float64],
    *,
    feature_index: int,
) -> FeatureTestResult:
    if x_column.ndim != 1:
        raise ValueError("x_column must be one-dimensional")
    if y.ndim != 1:
        raise ValueError("y must be one-dimensional")
    if x_column.shape[0] != y.shape[0]:
        raise ValueError("x_column and y must have the same length")
    if x_column.shape[0] < 3:
        raise ValueError("at least 3 observations are required")

    statistic, p_value = stats.pearsonr(x_column, y)
    return FeatureTestResult(
        feature_index=feature_index,
        statistic=float(statistic),
        p_value=float(p_value),
    )


def compute_feature_tests(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
) -> list[FeatureTestResult]:
    if x.ndim != 2:
        raise ValueError("x must be two-dimensional")
    if y.ndim != 1:
        raise ValueError("y must be one-dimensional")
    if x.shape[0] != y.shape[0]:
        raise ValueError("x and y must have the same number of rows")

    return [
        pearson_test(x[:, feature_index], y, feature_index=feature_index)
        for feature_index in range(x.shape[1])
    ]

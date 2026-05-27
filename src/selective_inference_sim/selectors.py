from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from selective_inference_sim.testing import compute_feature_tests


@dataclass(frozen=True)
class SelectionResult:
    feature_index: int
    selected_p_value: float
    all_p_values: tuple[float, ...]


def select_min_pvalue(x: NDArray[np.float64], y: NDArray[np.float64]) -> SelectionResult:
    tests = compute_feature_tests(x, y)
    p_values = tuple(result.p_value for result in tests)
    feature_index = int(np.argmin(np.asarray(p_values)))

    return SelectionResult(
        feature_index=feature_index,
        selected_p_value=p_values[feature_index],
        all_p_values=p_values,
    )

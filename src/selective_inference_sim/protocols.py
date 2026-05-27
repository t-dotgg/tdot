from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from selective_inference_sim.data import SimulatedData
from selective_inference_sim.selectors import select_min_pvalue
from selective_inference_sim.testing import pearson_test


@dataclass(frozen=True)
class InferenceResult:
    method: str
    feature_index: int
    p_value: float
    exploration_n: int
    inference_n: int


def naive_inference(data: SimulatedData) -> InferenceResult:
    selection = select_min_pvalue(data.x, data.y)
    return InferenceResult(
        method="naive",
        feature_index=selection.feature_index,
        p_value=selection.selected_p_value,
        exploration_n=data.x.shape[0],
        inference_n=data.x.shape[0],
    )


def sample_split_inference(
    data: SimulatedData,
    *,
    exploration_fraction: float,
    rng: np.random.Generator,
) -> InferenceResult:
    if exploration_fraction <= 0.0 or exploration_fraction >= 1.0:
        raise ValueError("exploration_fraction must be between 0 and 1")

    n = data.x.shape[0]
    exploration_n = int(round(n * exploration_fraction))
    inference_n = n - exploration_n
    if exploration_n < 3 or inference_n < 3:
        raise ValueError("both split samples must contain at least 3 observations")

    indices = rng.permutation(n)
    exploration_indices = indices[:exploration_n]
    inference_indices = indices[exploration_n:]

    exploration_x = data.x[exploration_indices]
    exploration_y = data.y[exploration_indices]
    inference_x = data.x[inference_indices]
    inference_y = data.y[inference_indices]

    selection = select_min_pvalue(exploration_x, exploration_y)
    fixed_test = pearson_test(
        inference_x[:, selection.feature_index],
        inference_y,
        feature_index=selection.feature_index,
    )

    return InferenceResult(
        method="sample_split",
        feature_index=selection.feature_index,
        p_value=fixed_test.p_value,
        exploration_n=exploration_n,
        inference_n=inference_n,
    )

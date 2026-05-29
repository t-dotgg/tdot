from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from selective_inference_sim.correlated_gaussian import draw_correlated_gaussian_statistics
from selective_inference_sim.gaussian_stats import make_mean_vector
from selective_inference_sim.semisynthetic_experiments import (
    estimate_shrunk_correlation,
    select_top_variable_genes,
)


@dataclass(frozen=True)
class LLMDemoPanel:
    statistics: pd.DataFrame
    metadata: dict[str, int | float | str]
    covariance: np.ndarray
    mean: np.ndarray


def create_llm_demo_statistics_panel(
    expression_matrix: pd.DataFrame,
    *,
    p: int,
    effect_size: float,
    shrinkage: float,
    seed: int,
    signal_gene: str | None = None,
    signal_index: int = 0,
) -> LLMDemoPanel:
    panel = select_top_variable_genes(expression_matrix, p=p)
    if signal_gene is not None:
        if signal_gene not in panel.columns:
            raise ValueError(f"signal_gene is not in the selected panel: {signal_gene}")
        signal_index = int(panel.columns.get_loc(signal_gene))
    if signal_index < 0 or signal_index >= panel.shape[1]:
        raise ValueError("signal_index must be inside the selected panel")

    covariance = estimate_shrunk_correlation(panel, shrinkage=shrinkage)
    mean = make_mean_vector(
        p=p,
        nonzero_indices=(signal_index,),
        effect_size=float(effect_size),
    )
    draw = draw_correlated_gaussian_statistics(
        mean,
        covariance=covariance,
        rng=np.random.default_rng(seed),
    )
    signal_gene_name = str(panel.columns[signal_index])
    statistics = pd.DataFrame(
        {
            "feature": [str(feature) for feature in panel.columns],
            "z": draw.statistics.astype(np.float64),
        }
    )
    metadata: dict[str, int | float | str] = {
        "source": "expression_shrunk_correlation",
        "sample_count": int(panel.shape[0]),
        "gene_count": int(panel.shape[1]),
        "p": int(p),
        "effect_size": float(effect_size),
        "shrinkage": float(shrinkage),
        "seed": int(seed),
        "signal_gene": signal_gene_name,
        "signal_index": int(signal_index),
    }
    return LLMDemoPanel(
        statistics=statistics,
        metadata=metadata,
        covariance=covariance,
        mean=mean,
    )

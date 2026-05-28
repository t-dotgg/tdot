from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from selective_inference_sim.correlated_experiments import (
    _append_methods,
    _draw_correlated_split_statistics,
)
from selective_inference_sim.correlated_gaussian import draw_correlated_gaussian_statistics
from selective_inference_sim.gaussian_stats import make_mean_vector

DEFAULT_GDC_SINGLE_TAU_VALUES = (0.5,)
DEFAULT_GDC_REPEATED_CONFIGS = ((0.5, 3), (1.0, 3))


def select_top_variable_genes(matrix: pd.DataFrame, *, p: int) -> pd.DataFrame:
    if p < 2:
        raise ValueError("p must be at least 2")
    if matrix.shape[1] < p:
        raise ValueError("matrix has fewer columns than p")

    variances = matrix.var(axis=0, ddof=1)
    if variances.isna().any():
        raise ValueError("matrix must have at least two samples")
    selected = variances.sort_values(ascending=False, kind="mergesort").head(p).index
    return matrix.loc[:, selected].copy()


def estimate_shrunk_correlation(matrix: pd.DataFrame, *, shrinkage: float) -> np.ndarray:
    if shrinkage < 0.0 or shrinkage > 1.0:
        raise ValueError("shrinkage must be between 0 and 1")
    if matrix.shape[0] < 3:
        raise ValueError("matrix must have at least three samples")
    if matrix.shape[1] < 2:
        raise ValueError("matrix must have at least two genes")

    values = matrix.to_numpy(dtype=np.float64)
    standard_deviations = values.std(axis=0, ddof=1)
    if np.any(standard_deviations <= 0.0):
        raise ValueError("matrix contains a constant gene column")

    centered = values - values.mean(axis=0)
    scaled = centered / standard_deviations
    correlation = np.corrcoef(scaled, rowvar=False)
    if np.isnan(correlation).any():
        raise ValueError("correlation contains NaN values")

    identity = np.eye(correlation.shape[0], dtype=np.float64)
    shrunk = (1.0 - shrinkage) * correlation + shrinkage * identity
    np.fill_diagonal(shrunk, 1.0)
    if np.linalg.eigvalsh(shrunk).min() <= 0.0:
        raise ValueError("shrunk correlation is not positive definite")
    return shrunk


def run_semisynthetic_correlated_experiment(
    expression_matrix: pd.DataFrame,
    *,
    p: int,
    effect_sizes: Sequence[float],
    reps: int,
    alpha: float,
    seed: int,
    shrinkage: float,
    signal_gene: str | None = None,
    signal_index: int = 0,
    single_tau_values: Sequence[float] = DEFAULT_GDC_SINGLE_TAU_VALUES,
    repeated_configs: Sequence[tuple[float, int]] = DEFAULT_GDC_REPEATED_CONFIGS,
    outer_nodes: int = 15,
    hermite_nodes: int = 11,
) -> pd.DataFrame:
    if reps < 1:
        raise ValueError("reps must be at least 1")
    if not effect_sizes:
        raise ValueError("effect_sizes must contain at least one value")

    panel = select_top_variable_genes(expression_matrix, p=p)
    if signal_gene is not None:
        if signal_gene not in panel.columns:
            raise ValueError(f"signal_gene is not in the selected panel: {signal_gene}")
        signal_index = int(panel.columns.get_loc(signal_gene))
    if signal_index < 0 or signal_index >= panel.shape[1]:
        raise ValueError("signal_index must be inside the selected panel")
    signal_gene_name = str(panel.columns[signal_index])

    covariance = estimate_shrunk_correlation(panel, shrinkage=shrinkage)
    precision = np.linalg.inv(covariance)
    seed_rng = np.random.default_rng(seed)
    rows: list[dict[str, int | float | str | bool | None]] = []

    for effect_size in effect_sizes:
        mean = make_mean_vector(
            p=p,
            nonzero_indices=(signal_index,),
            effect_size=float(effect_size),
        )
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

            start = len(rows)
            _append_methods(
                rows,
                experiment="gdc_semisynthetic",
                covariance_kind="expression_shrunk_correlation",
                full_statistics=full_statistics,
                selection_statistics=selection_statistics,
                inference_statistics=inference_statistics,
                precision=precision,
                mean=mean,
                single_tau_values=single_tau_values,
                repeated_configs=repeated_configs,
                rep=rep,
                alpha=alpha,
                effect_size=float(effect_size),
                signal_index=signal_index,
                seed_rng=seed_rng,
                outer_nodes=outer_nodes,
                hermite_nodes=hermite_nodes,
            )
            for row in rows[start:]:
                row["source"] = "gdc_tcga_expression"
                row["sample_count"] = int(panel.shape[0])
                row["gene_count"] = int(panel.shape[1])
                row["shrinkage"] = float(shrinkage)
                row["signal_gene"] = signal_gene_name
                row["selected_gene"] = str(panel.columns[int(row["feature_index"])])

    return pd.DataFrame(rows)

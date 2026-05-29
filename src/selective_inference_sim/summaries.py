from __future__ import annotations

from collections.abc import Sequence

import pandas as pd
from scipy import stats


def binomial_wilson_interval(
    *,
    successes: int,
    trials: int,
    confidence: float = 0.95,
) -> tuple[float, float]:
    if trials <= 0:
        raise ValueError("trials must be positive")
    if successes < 0 or successes > trials:
        raise ValueError("successes must be between 0 and trials")
    if confidence <= 0.0 or confidence >= 1.0:
        raise ValueError("confidence must be between 0 and 1")

    alpha = 1.0 - confidence
    z = float(stats.norm.ppf(1.0 - alpha / 2.0))
    phat = successes / trials
    denominator = 1.0 + z**2 / trials
    center = (phat + z**2 / (2.0 * trials)) / denominator
    half_width = z * ((phat * (1.0 - phat) / trials + z**2 / (4.0 * trials**2)) ** 0.5)
    half_width /= denominator

    low = 0.0 if successes == 0 else max(0.0, center - half_width)
    high = 1.0 if successes == trials else min(1.0, center + half_width)

    return low, high


def summarize_rejection_rates(
    results: pd.DataFrame,
    *,
    group_columns: Sequence[str],
    rate_column: str,
    confidence: float = 0.95,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []

    for group_key, group in results.groupby(list(group_columns), sort=True):
        if not isinstance(group_key, tuple):
            group_key = (group_key,)

        reps = int(group.shape[0])
        successes = int(group["rejected"].sum())
        rate = successes / reps
        ci_low, ci_high = binomial_wilson_interval(
            successes=successes,
            trials=reps,
            confidence=confidence,
        )

        row = {column: value for column, value in zip(group_columns, group_key, strict=True)}
        row.update(
            {
                "reps": reps,
                rate_column: rate,
                f"{rate_column}_ci_low": ci_low,
                f"{rate_column}_ci_high": ci_high,
                "mean_p_value": float(group["p_value"].mean()),
            }
        )
        rows.append(row)

    return pd.DataFrame(rows)


def summarize_selection_accuracy(
    results: pd.DataFrame,
    *,
    group_columns: Sequence[str],
    confidence: float = 0.95,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []

    for group_key, group in results.groupby(list(group_columns), sort=True):
        if not isinstance(group_key, tuple):
            group_key = (group_key,)

        reps = int(group.shape[0])
        successes = int(group["selected_is_signal"].sum())
        rate = successes / reps
        ci_low, ci_high = binomial_wilson_interval(
            successes=successes,
            trials=reps,
            confidence=confidence,
        )

        row = {column: value for column, value in zip(group_columns, group_key, strict=True)}
        row.update(
            {
                "reps": reps,
                "selection_accuracy": rate,
                "selection_accuracy_ci_low": ci_low,
                "selection_accuracy_ci_high": ci_high,
            }
        )
        rows.append(row)

    return pd.DataFrame(rows)


def summarize_true_signal_rejections(
    results: pd.DataFrame,
    *,
    group_columns: Sequence[str],
    confidence: float = 0.95,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []

    for group_key, group in results.groupby(list(group_columns), sort=True):
        if not isinstance(group_key, tuple):
            group_key = (group_key,)

        reps = int(group.shape[0])
        successes = int((group["selected_is_signal"] & group["rejected"]).sum())
        rate = successes / reps
        ci_low, ci_high = binomial_wilson_interval(
            successes=successes,
            trials=reps,
            confidence=confidence,
        )

        row = {column: value for column, value in zip(group_columns, group_key, strict=True)}
        row.update(
            {
                "reps": reps,
                "true_signal_rejection": rate,
                "true_signal_rejection_ci_low": ci_low,
                "true_signal_rejection_ci_high": ci_high,
            }
        )
        rows.append(row)

    return pd.DataFrame(rows)

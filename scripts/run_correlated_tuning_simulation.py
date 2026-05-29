from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

os.environ.setdefault("MPLCONFIGDIR", ".matplotlib-cache")
os.environ.setdefault("XDG_CACHE_HOME", ".cache")

import pandas as pd

from selective_inference_sim.correlated_experiments import (
    run_correlated_synthetic_null_experiment,
    run_correlated_synthetic_power_experiment,
)
from selective_inference_sim.summaries import (
    summarize_rejection_rates,
    summarize_selection_accuracy,
)


def _method_label(results: pd.DataFrame) -> pd.DataFrame:
    formatted = results.copy()

    def label(row: pd.Series) -> str:
        if row["method"] == "randomized_transcript_conditional_quadrature":
            return f"single_tau_{row['tau']}"
        if row["method"] == "repeated_transcript_conditional_quadrature":
            return f"repeated_tau_{row['tau']}_m_{int(row['transcript_count'])}"
        return str(row["method"])

    formatted["method"] = formatted.apply(label, axis=1)
    return formatted


def _parse_float_tuple(value: str) -> tuple[float, ...]:
    return tuple(float(item.strip()) for item in value.split(",") if item.strip())


def _parse_int_tuple(value: str) -> tuple[int, ...]:
    return tuple(int(item.strip()) for item in value.split(",") if item.strip())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20260529)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--p", type=int, default=50)
    parser.add_argument("--outer-nodes", type=int, default=15)
    parser.add_argument("--hermite-nodes", type=int, default=11)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--single-taus", type=str, default="0.25,0.5,1.0")
    parser.add_argument("--repeated-taus", type=str, default="0.25,0.5,1.0")
    parser.add_argument("--transcript-counts", type=str, default="3,5")
    args = parser.parse_args()

    tables_dir = Path("outputs/tables")
    tables_dir.mkdir(parents=True, exist_ok=True)

    covariance_kinds = ("equicorrelation", "ar1", "block", "factor")
    single_tau_values = _parse_float_tuple(args.single_taus)
    repeated_tau_values = _parse_float_tuple(args.repeated_taus)
    transcript_counts = _parse_int_tuple(args.transcript_counts)
    repeated_configs = tuple(
        (tau, transcript_count)
        for tau in repeated_tau_values
        for transcript_count in transcript_counts
    )

    null_results = run_correlated_synthetic_null_experiment(
        covariance_kinds=covariance_kinds,
        p=args.p,
        reps=args.reps,
        jobs=args.jobs,
        alpha=args.alpha,
        seed=args.seed,
        single_tau_values=single_tau_values,
        repeated_configs=repeated_configs,
        outer_nodes=args.outer_nodes,
        hermite_nodes=args.hermite_nodes,
    )
    null_results.to_csv(tables_dir / "correlated_tuning_null.csv", index=False)
    null_summary = summarize_rejection_rates(
        _method_label(null_results),
        group_columns=("covariance_kind", "method"),
        rate_column="type1_error",
    )
    null_summary.to_csv(tables_dir / "correlated_tuning_null_summary.csv", index=False)

    power_results = run_correlated_synthetic_power_experiment(
        covariance_kinds=covariance_kinds,
        p=args.p,
        effect_sizes=(0.0, 2.0, 3.0, 4.0),
        reps=args.reps,
        jobs=args.jobs,
        alpha=args.alpha,
        seed=args.seed + 1,
        single_tau_values=single_tau_values,
        repeated_configs=repeated_configs,
        outer_nodes=args.outer_nodes,
        hermite_nodes=args.hermite_nodes,
    )
    power_results.to_csv(tables_dir / "correlated_tuning_power.csv", index=False)
    power_labeled = _method_label(power_results)
    power_summary = summarize_rejection_rates(
        power_labeled,
        group_columns=("covariance_kind", "method", "effect_size"),
        rate_column="power",
    )
    power_summary.to_csv(tables_dir / "correlated_tuning_power_summary.csv", index=False)

    selection_summary = summarize_selection_accuracy(
        power_labeled,
        group_columns=("covariance_kind", "method", "effect_size"),
    )
    selection_summary.to_csv(
        tables_dir / "correlated_tuning_selection_summary.csv",
        index=False,
    )


if __name__ == "__main__":
    main()

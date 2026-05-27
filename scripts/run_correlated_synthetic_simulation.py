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
from selective_inference_sim.summaries import summarize_rejection_rates


def _method_label(results: pd.DataFrame) -> pd.DataFrame:
    formatted = results.copy()

    def label(row: pd.Series) -> str:
        if row["method"] == "randomized_transcript_conditional_quadrature":
            return f"conditional_single_tau_{row['tau']}"
        if row["method"] == "repeated_transcript_conditional_quadrature":
            return f"conditional_repeated_tau_{row['tau']}_m_{int(row['transcript_count'])}"
        return str(row["method"])

    formatted["method"] = formatted.apply(label, axis=1)
    return formatted


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20260528)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--p", type=int, default=50)
    parser.add_argument("--outer-nodes", type=int, default=15)
    parser.add_argument("--hermite-nodes", type=int, default=11)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()

    tables_dir = Path("outputs/tables")
    tables_dir.mkdir(parents=True, exist_ok=True)

    covariance_kinds = ("equicorrelation", "ar1", "block", "factor")

    null_results = run_correlated_synthetic_null_experiment(
        covariance_kinds=covariance_kinds,
        p=args.p,
        reps=args.reps,
        jobs=args.jobs,
        alpha=args.alpha,
        seed=args.seed,
        outer_nodes=args.outer_nodes,
        hermite_nodes=args.hermite_nodes,
    )
    null_results.to_csv(tables_dir / "correlated_synthetic_null.csv", index=False)
    null_summary = summarize_rejection_rates(
        _method_label(null_results),
        group_columns=("covariance_kind", "method"),
        rate_column="type1_error",
    )
    null_summary.to_csv(tables_dir / "correlated_synthetic_null_summary.csv", index=False)

    power_results = run_correlated_synthetic_power_experiment(
        covariance_kinds=covariance_kinds,
        p=args.p,
        effect_sizes=(0.0, 2.0, 3.0, 4.0),
        reps=args.reps,
        jobs=args.jobs,
        alpha=args.alpha,
        seed=args.seed + 1,
        outer_nodes=args.outer_nodes,
        hermite_nodes=args.hermite_nodes,
    )
    power_results.to_csv(tables_dir / "correlated_synthetic_power.csv", index=False)
    power_summary = summarize_rejection_rates(
        _method_label(power_results),
        group_columns=("covariance_kind", "method", "effect_size"),
        rate_column="power",
    )
    power_summary.to_csv(tables_dir / "correlated_synthetic_power_summary.csv", index=False)


if __name__ == "__main__":
    main()

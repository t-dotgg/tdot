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

from selective_inference_sim.deterministic_experiments import (
    run_parallel_deterministic_transcript_null_experiment,
    run_parallel_deterministic_transcript_power_experiment,
)
from selective_inference_sim.summaries import summarize_rejection_rates


TAU_VALUES = (0.5, 1.0)
TRANSCRIPT_COUNTS = (3, 5)
FINAL_SINGLE_TAU_VALUES = (0.5,)
FINAL_REPEATED_CONFIGS = ((1.0, 3), (1.0, 5))
EFFECT_SIZES = (0.0, 2.0, 3.0, 4.0)


def _method_label(results: pd.DataFrame) -> pd.DataFrame:
    formatted = results.copy()

    def label(row: pd.Series) -> str:
        if row["method"] == "randomized_transcript_quadrature":
            return f"quadrature_single_tau_{row['tau']}"
        if row["method"] == "repeated_transcript_quadrature":
            return f"quadrature_repeated_tau_{row['tau']}_m_{int(row['transcript_count'])}"
        return str(row["method"])

    formatted["method"] = formatted.apply(label, axis=1)
    return formatted


def _run_final_grid(
    *,
    reps: int,
    seed: int,
    alpha: float,
    outer_nodes: int,
    hermite_nodes: int,
    jobs: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    null_results = run_parallel_deterministic_transcript_null_experiment(
        p_values=(50,),
        tau_values=TAU_VALUES,
        transcript_counts=TRANSCRIPT_COUNTS,
        single_tau_values=FINAL_SINGLE_TAU_VALUES,
        repeated_configs=FINAL_REPEATED_CONFIGS,
        reps=reps,
        jobs=jobs,
        alpha=alpha,
        seed=seed,
        outer_nodes=outer_nodes,
        hermite_nodes=hermite_nodes,
    )
    null_summary = summarize_rejection_rates(
        _method_label(null_results),
        group_columns=("method", "p"),
        rate_column="type1_error",
    )

    power_results = run_parallel_deterministic_transcript_power_experiment(
        p=50,
        effect_sizes=EFFECT_SIZES,
        tau_values=TAU_VALUES,
        transcript_counts=TRANSCRIPT_COUNTS,
        single_tau_values=FINAL_SINGLE_TAU_VALUES,
        repeated_configs=FINAL_REPEATED_CONFIGS,
        reps=reps,
        jobs=jobs,
        alpha=alpha,
        seed=seed + 1,
        outer_nodes=outer_nodes,
        hermite_nodes=hermite_nodes,
    )
    power_summary = summarize_rejection_rates(
        _method_label(power_results),
        group_columns=("method", "effect_size"),
        rate_column="power",
    )
    return null_results, null_summary, power_results, power_summary


def _add_quadrature_columns(
    summary: pd.DataFrame,
    *,
    outer_nodes: int,
    hermite_nodes: int,
) -> pd.DataFrame:
    annotated = summary.copy()
    annotated.insert(0, "outer_nodes", outer_nodes)
    annotated.insert(1, "hermite_nodes", hermite_nodes)
    return annotated


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps", type=int, default=1000)
    parser.add_argument("--robustness-reps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20260527)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--outer-nodes", type=int, default=15)
    parser.add_argument("--hermite-nodes", type=int, default=11)
    parser.add_argument("--robust-outer-nodes", type=int, default=25)
    parser.add_argument("--robust-hermite-nodes", type=int, default=17)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()

    tables_dir = Path("outputs/tables")
    tables_dir.mkdir(parents=True, exist_ok=True)

    null_results, null_summary, power_results, power_summary = _run_final_grid(
        reps=args.reps,
        seed=args.seed,
        alpha=args.alpha,
        outer_nodes=args.outer_nodes,
        hermite_nodes=args.hermite_nodes,
        jobs=args.jobs,
    )
    null_results.to_csv(tables_dir / "deterministic_final_grid_null.csv", index=False)
    null_summary.to_csv(
        tables_dir / "deterministic_final_grid_null_summary.csv",
        index=False,
    )
    power_results.to_csv(tables_dir / "deterministic_final_grid_power.csv", index=False)
    power_summary.to_csv(
        tables_dir / "deterministic_final_grid_power_summary.csv",
        index=False,
    )

    robustness_null_summaries: list[pd.DataFrame] = []
    robustness_power_summaries: list[pd.DataFrame] = []
    for outer_nodes, hermite_nodes in (
        (args.outer_nodes, args.hermite_nodes),
        (args.robust_outer_nodes, args.robust_hermite_nodes),
    ):
        _, robust_null_summary, _, robust_power_summary = _run_final_grid(
            reps=args.robustness_reps,
            seed=args.seed,
            alpha=args.alpha,
            outer_nodes=outer_nodes,
            hermite_nodes=hermite_nodes,
            jobs=args.jobs,
        )
        robustness_null_summaries.append(
            _add_quadrature_columns(
                robust_null_summary,
                outer_nodes=outer_nodes,
                hermite_nodes=hermite_nodes,
            )
        )
        robustness_power_summaries.append(
            _add_quadrature_columns(
                robust_power_summary,
                outer_nodes=outer_nodes,
                hermite_nodes=hermite_nodes,
            )
        )

    pd.concat(robustness_null_summaries, ignore_index=True).to_csv(
        tables_dir / "deterministic_quadrature_robustness_null_summary.csv",
        index=False,
    )
    pd.concat(robustness_power_summaries, ignore_index=True).to_csv(
        tables_dir / "deterministic_quadrature_robustness_power_summary.csv",
        index=False,
    )


if __name__ == "__main__":
    main()

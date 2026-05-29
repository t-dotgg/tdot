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

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from selective_inference_sim.deterministic_experiments import (
    run_parallel_deterministic_transcript_null_experiment,
    run_parallel_deterministic_transcript_power_experiment,
)
from selective_inference_sim.summaries import summarize_rejection_rates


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


def _plot_rate(
    summary: pd.DataFrame,
    *,
    x_column: str,
    y_column: str,
    output_path: Path,
    ylabel: str,
    title: str,
) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for method, group in summary.groupby("method"):
        group = group.sort_values(x_column)
        ci_low_column = f"{y_column}_ci_low"
        ci_high_column = f"{y_column}_ci_high"
        yerr = [
            group[y_column] - group[ci_low_column],
            group[ci_high_column] - group[y_column],
        ]
        ax.errorbar(
            group[x_column],
            group[y_column],
            yerr=yerr,
            marker="o",
            capsize=3,
            label=method,
        )
    ax.axhline(0.05, color="black", linestyle="--", linewidth=1, label="nominal 0.05")
    ax.set_xlabel(x_column)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20260527)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--outer-nodes", type=int, default=31)
    parser.add_argument("--hermite-nodes", type=int, default=25)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()

    tables_dir = Path("outputs/tables")
    figures_dir = Path("outputs/figures")
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    tau_values = (0.5, 1.0)
    transcript_counts = (3, 5)

    null_results = run_parallel_deterministic_transcript_null_experiment(
        p_values=(10, 25, 50),
        tau_values=tau_values,
        transcript_counts=transcript_counts,
        reps=args.reps,
        jobs=args.jobs,
        alpha=args.alpha,
        seed=args.seed,
        outer_nodes=args.outer_nodes,
        hermite_nodes=args.hermite_nodes,
    )
    null_results.to_csv(tables_dir / "deterministic_transcript_null.csv", index=False)

    null_summary = summarize_rejection_rates(
        _method_label(null_results),
        group_columns=("method", "p"),
        rate_column="type1_error",
    )
    null_summary.to_csv(tables_dir / "deterministic_transcript_null_summary.csv", index=False)

    power_results = run_parallel_deterministic_transcript_power_experiment(
        p=50,
        effect_sizes=(0.0, 2.0, 3.0, 4.0),
        tau_values=tau_values,
        transcript_counts=transcript_counts,
        reps=args.reps,
        jobs=args.jobs,
        alpha=args.alpha,
        seed=args.seed + 1,
        outer_nodes=args.outer_nodes,
        hermite_nodes=args.hermite_nodes,
    )
    power_results.to_csv(tables_dir / "deterministic_transcript_power.csv", index=False)

    power_summary = summarize_rejection_rates(
        _method_label(power_results),
        group_columns=("method", "effect_size"),
        rate_column="power",
    )
    power_summary.to_csv(tables_dir / "deterministic_transcript_power_summary.csv", index=False)

    _plot_rate(
        null_summary,
        x_column="p",
        y_column="type1_error",
        output_path=figures_dir / "deterministic_transcript_type1_by_p.png",
        ylabel="Empirical Type I error",
        title="Deterministic transcript Type I error",
    )
    _plot_rate(
        power_summary,
        x_column="effect_size",
        y_column="power",
        output_path=figures_dir / "deterministic_transcript_power_by_effect.png",
        ylabel="Empirical rejection rate",
        title="Deterministic transcript power",
    )


if __name__ == "__main__":
    main()

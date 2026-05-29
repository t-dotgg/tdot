# ruff: noqa: E402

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

from selective_inference_sim.semisynthetic_experiments import (
    DEFAULT_GDC_REPEATED_CONFIGS,
    DEFAULT_GDC_SINGLE_TAU_VALUES,
    run_semisynthetic_correlated_experiment,
)
from selective_inference_sim.summaries import (
    summarize_rejection_rates,
    summarize_selection_accuracy,
    summarize_true_signal_rejections,
)


def _parse_float_tuple(value: str) -> tuple[float, ...]:
    return tuple(float(item.strip()) for item in value.split(",") if item.strip())


def _parse_repeated_configs(value: str) -> tuple[tuple[float, int], ...]:
    configs: list[tuple[float, int]] = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        tau, transcript_count = item.split(":", maxsplit=1)
        configs.append((float(tau), int(transcript_count)))
    return tuple(configs)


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


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run semi-synthetic selective-inference simulations from GDC expression data."
    )
    parser.add_argument("--expression-matrix", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/tables"))
    parser.add_argument("--p", type=int, default=50)
    parser.add_argument("--reps", type=int, default=200)
    parser.add_argument("--effect-sizes", default="0.0,2.0,3.0,4.0")
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=20260530)
    parser.add_argument("--shrinkage", type=float, default=0.2)
    parser.add_argument("--signal-gene")
    parser.add_argument(
        "--single-taus",
        default=",".join(str(value) for value in DEFAULT_GDC_SINGLE_TAU_VALUES),
    )
    parser.add_argument(
        "--repeated-configs",
        default=",".join(
            f"{tau}:{transcript_count}"
            for tau, transcript_count in DEFAULT_GDC_REPEATED_CONFIGS
        ),
    )
    parser.add_argument("--outer-nodes", type=int, default=15)
    parser.add_argument("--hermite-nodes", type=int, default=11)
    args = parser.parse_args()

    expression_matrix = pd.read_csv(args.expression_matrix, index_col=0)
    results = run_semisynthetic_correlated_experiment(
        expression_matrix,
        p=args.p,
        effect_sizes=_parse_float_tuple(args.effect_sizes),
        reps=args.reps,
        alpha=args.alpha,
        seed=args.seed,
        shrinkage=args.shrinkage,
        signal_gene=args.signal_gene,
        single_tau_values=_parse_float_tuple(args.single_taus),
        repeated_configs=_parse_repeated_configs(args.repeated_configs),
        outer_nodes=args.outer_nodes,
        hermite_nodes=args.hermite_nodes,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output_dir / "gdc_semisynthetic_results.csv", index=False)
    labeled = _method_label(results)

    null_results = labeled.loc[labeled["effect_size"] == 0.0].copy()
    null_summary = summarize_rejection_rates(
        null_results,
        group_columns=("method",),
        rate_column="type1_error",
    )
    null_summary.to_csv(args.output_dir / "gdc_semisynthetic_null_summary.csv", index=False)

    selected_rejection_summary = summarize_rejection_rates(
        labeled,
        group_columns=("method", "effect_size"),
        rate_column="selected_hypothesis_rejection",
    )
    selected_rejection_summary.to_csv(
        args.output_dir / "gdc_semisynthetic_selected_rejection_summary.csv",
        index=False,
    )
    selected_rejection_summary.to_csv(
        args.output_dir / "gdc_semisynthetic_power_summary.csv",
        index=False,
    )

    selection_summary = summarize_selection_accuracy(
        labeled,
        group_columns=("method", "effect_size"),
    )
    selection_summary.to_csv(
        args.output_dir / "gdc_semisynthetic_selection_summary.csv",
        index=False,
    )

    nonnull_results = labeled.loc[labeled["effect_size"] != 0.0].copy()
    true_signal_summary = summarize_true_signal_rejections(
        nonnull_results,
        group_columns=("method", "effect_size"),
    )
    true_signal_summary.to_csv(
        args.output_dir / "gdc_semisynthetic_true_signal_rejection_summary.csv",
        index=False,
    )


if __name__ == "__main__":
    main()

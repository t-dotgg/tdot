# ruff: noqa: E402

from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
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


def _parse_int_tuple(value: str) -> tuple[int, ...]:
    return tuple(int(item.strip()) for item in value.split(",") if item.strip())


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


def _run_one_config(
    *,
    expression_matrix_path: Path,
    p: int,
    shrinkage: float,
    seed: int,
    reps: int,
    effect_sizes: tuple[float, ...],
    alpha: float,
    single_tau_values: tuple[float, ...],
    repeated_configs: tuple[tuple[float, int], ...],
    outer_nodes: int,
    hermite_nodes: int,
) -> pd.DataFrame:
    expression_matrix = pd.read_csv(expression_matrix_path, index_col=0)
    results = run_semisynthetic_correlated_experiment(
        expression_matrix,
        p=p,
        effect_sizes=effect_sizes,
        reps=reps,
        alpha=alpha,
        seed=seed,
        shrinkage=shrinkage,
        single_tau_values=single_tau_values,
        repeated_configs=repeated_configs,
        outer_nodes=outer_nodes,
        hermite_nodes=hermite_nodes,
    )
    results["grid_p"] = p
    results["grid_shrinkage"] = shrinkage
    results["grid_seed"] = seed
    results["grid_reps_per_seed"] = reps
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a p/shrinkage/seed robustness grid on GDC semi-synthetic data."
    )
    parser.add_argument("--expression-matrix", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--p-values", default="25,50,100")
    parser.add_argument("--shrinkages", default="0.1,0.2,0.5")
    parser.add_argument("--seeds", default="20260601,20260602,20260603")
    parser.add_argument("--reps", type=int, default=300)
    parser.add_argument("--effect-sizes", default="0.0,2.0,3.0")
    parser.add_argument("--alpha", type=float, default=0.05)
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
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()

    p_values = _parse_int_tuple(args.p_values)
    shrinkages = _parse_float_tuple(args.shrinkages)
    seeds = _parse_int_tuple(args.seeds)
    effect_sizes = _parse_float_tuple(args.effect_sizes)
    single_tau_values = _parse_float_tuple(args.single_taus)
    repeated_configs = _parse_repeated_configs(args.repeated_configs)

    tasks = [
        {
            "expression_matrix_path": args.expression_matrix,
            "p": p,
            "shrinkage": shrinkage,
            "seed": seed,
            "reps": args.reps,
            "effect_sizes": effect_sizes,
            "alpha": args.alpha,
            "single_tau_values": single_tau_values,
            "repeated_configs": repeated_configs,
            "outer_nodes": args.outer_nodes,
            "hermite_nodes": args.hermite_nodes,
        }
        for p in p_values
        for shrinkage in shrinkages
        for seed in seeds
    ]

    frames: list[pd.DataFrame] = []
    if args.jobs == 1:
        for task in tasks:
            print(
                "running "
                f"p={task['p']} shrinkage={task['shrinkage']} seed={task['seed']}",
                flush=True,
            )
            frames.append(_run_one_config(**task))
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as executor:
            futures = {executor.submit(_run_one_config, **task): task for task in tasks}
            for future in as_completed(futures):
                task = futures[future]
                print(
                    "finished "
                    f"p={task['p']} shrinkage={task['shrinkage']} seed={task['seed']}",
                    flush=True,
                )
                frames.append(future.result())

    results = pd.concat(frames, ignore_index=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output_dir / "gdc_robustness_results.csv", index=False)

    labeled = _method_label(results)
    null_results = labeled.loc[labeled["effect_size"] == 0.0].copy()
    null_summary = summarize_rejection_rates(
        null_results,
        group_columns=("grid_p", "grid_shrinkage", "method"),
        rate_column="type1_error",
    )
    null_summary.to_csv(
        args.output_dir / "gdc_robustness_null_summary_by_config.csv",
        index=False,
    )

    selected_rejection_summary = summarize_rejection_rates(
        labeled,
        group_columns=("grid_p", "grid_shrinkage", "method", "effect_size"),
        rate_column="selected_hypothesis_rejection",
    )
    selected_rejection_summary.to_csv(
        args.output_dir / "gdc_robustness_selected_rejection_summary_by_config.csv",
        index=False,
    )
    selected_rejection_summary.to_csv(
        args.output_dir / "gdc_robustness_power_summary_by_config.csv",
        index=False,
    )

    selection_summary = summarize_selection_accuracy(
        labeled,
        group_columns=("grid_p", "grid_shrinkage", "method", "effect_size"),
    )
    selection_summary.to_csv(
        args.output_dir / "gdc_robustness_selection_summary_by_config.csv",
        index=False,
    )

    nonnull_results = labeled.loc[labeled["effect_size"] != 0.0].copy()
    true_signal_summary = summarize_true_signal_rejections(
        nonnull_results,
        group_columns=("grid_p", "grid_shrinkage", "method", "effect_size"),
    )
    true_signal_summary.to_csv(
        args.output_dir / "gdc_robustness_true_signal_rejection_summary_by_config.csv",
        index=False,
    )


if __name__ == "__main__":
    main()

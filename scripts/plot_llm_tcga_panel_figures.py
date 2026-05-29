# ruff: noqa: E402

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Iterable, Sequence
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
import numpy as np
import pandas as pd

REQUIRED_COLUMNS = {
    "effect_size",
    "tau",
    "reps",
    "naive_reject_rate",
    "selective_reject_rate",
    "sample_split_reject_rate",
    "signal_selection_rate",
    "sample_split_signal_selection_rate",
}

REJECTION_METHODS = (
    ("Naive selected p", "naive_reject_rate", "#8a8f98"),
    ("Exact RTC", "selective_reject_rate", "#1f77b4"),
    ("Sample split", "sample_split_reject_rate", "#2ca02c"),
)
SELECTION_METHODS = (
    ("Exact RTC", "signal_selection_rate", "#1f77b4"),
    ("Sample split", "sample_split_signal_selection_rate", "#2ca02c"),
)


def _parse_formats(value: str) -> tuple[str, ...]:
    formats = tuple(item.strip().lower() for item in value.split(",") if item.strip())
    if not formats:
        raise argparse.ArgumentTypeError("formats must contain at least one format")
    unsupported = sorted(set(formats) - {"png", "pdf"})
    if unsupported:
        raise argparse.ArgumentTypeError(
            f"unsupported figure format(s): {', '.join(unsupported)}"
        )
    return formats


def _validate_summary(summary: pd.DataFrame) -> None:
    missing = sorted(REQUIRED_COLUMNS - set(summary.columns))
    if missing:
        raise ValueError(f"summary CSV is missing required columns: {', '.join(missing)}")
    if summary.empty:
        raise ValueError("summary CSV must not be empty")
    if (summary["reps"] <= 0).any():
        raise ValueError("reps must be positive")


def _binomial_error(summary: pd.DataFrame, rate_column: str) -> np.ndarray:
    rate = summary[rate_column].to_numpy(dtype=float)
    reps = summary["reps"].to_numpy(dtype=float)
    return 1.96 * np.sqrt(np.clip(rate * (1.0 - rate) / reps, 0.0, None))


def _format_tau(value: float) -> str:
    return f"{value:g}"


def _set_rate_axis(ax: plt.Axes, *, ylabel: str | None = None) -> None:
    ax.set_ylim(-0.02, 1.02)
    ax.grid(True, axis="y", color="#d9d9d9", linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if ylabel is not None:
        ax.set_ylabel(ylabel)


def _save(fig: plt.Figure, *, output_dir: Path, name: str, formats: Iterable[str]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for figure_format in formats:
        fig.savefig(output_dir / f"{name}.{figure_format}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_null_type1(
    summary: pd.DataFrame,
    *,
    output_dir: Path,
    formats: Sequence[str],
    alpha: float,
    null_effect: float,
) -> None:
    null_summary = summary[np.isclose(summary["effect_size"], null_effect)].copy()
    if null_summary.empty:
        raise ValueError(f"summary CSV does not contain null effect {null_effect:g}")
    null_summary = null_summary.sort_values("tau")

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for label, rate_column, color in REJECTION_METHODS:
        yerr = _binomial_error(null_summary, rate_column)
        ax.errorbar(
            null_summary["tau"],
            null_summary[rate_column],
            yerr=yerr,
            marker="o",
            capsize=3,
            linewidth=2,
            color=color,
            label=label,
        )
    ax.axhline(alpha, color="black", linestyle="--", linewidth=1.1, label="Nominal 0.05")
    ax.set_xlabel("Transcript randomization scale (tau)")
    _set_rate_axis(ax, ylabel="Empirical Type I error")
    ax.set_title("Null calibration after LLM transcript selection")
    ax.legend(frameon=False)
    _save(
        fig,
        output_dir=output_dir,
        name="figure1_null_type1_by_tau",
        formats=formats,
    )


def _plot_power(
    summary: pd.DataFrame,
    *,
    output_dir: Path,
    formats: Sequence[str],
    null_effect: float,
) -> None:
    power_summary = summary[~np.isclose(summary["effect_size"], null_effect)].copy()
    if power_summary.empty:
        raise ValueError("summary CSV must contain at least one non-null effect")
    taus = sorted(power_summary["tau"].unique())
    fig, axes = plt.subplots(
        1,
        len(taus),
        figsize=(4.0 * len(taus), 4.4),
        sharey=True,
        squeeze=False,
    )
    for ax, tau_value in zip(axes.ravel(), taus, strict=True):
        tau_summary = power_summary[np.isclose(power_summary["tau"], tau_value)].sort_values(
            "effect_size"
        )
        for label, rate_column, color in REJECTION_METHODS:
            ax.errorbar(
                tau_summary["effect_size"],
                tau_summary[rate_column],
                yerr=_binomial_error(tau_summary, rate_column),
                marker="o",
                capsize=3,
                linewidth=2,
                color=color,
                label=label,
            )
        ax.set_title(f"tau = {_format_tau(float(tau_value))}")
        ax.set_xlabel("Planted effect size")
        _set_rate_axis(ax)
    axes.ravel()[0].set_ylabel("Empirical rejection rate")
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
    fig.suptitle("Power curves by effect size and transcript randomization", y=1.04)
    _save(
        fig,
        output_dir=output_dir,
        name="figure2_power_by_effect_and_tau",
        formats=formats,
    )


def _plot_signal_selection(
    summary: pd.DataFrame,
    *,
    output_dir: Path,
    formats: Sequence[str],
) -> None:
    effects = sorted(summary["effect_size"].unique())
    fig, axes = plt.subplots(
        1,
        len(effects),
        figsize=(3.8 * len(effects), 4.4),
        sharey=True,
        squeeze=False,
    )
    for ax, effect_size in zip(axes.ravel(), effects, strict=True):
        effect_summary = summary[
            np.isclose(summary["effect_size"], effect_size)
        ].sort_values("tau")
        for label, rate_column, color in SELECTION_METHODS:
            ax.errorbar(
                effect_summary["tau"],
                effect_summary[rate_column],
                yerr=_binomial_error(effect_summary, rate_column),
                marker="o",
                capsize=3,
                linewidth=2,
                color=color,
                label=label,
            )
        ax.set_title(f"effect = {effect_size:g}")
        ax.set_xlabel("Transcript randomization scale (tau)")
        _set_rate_axis(ax)
    axes.ravel()[0].set_ylabel("Planted signal selection rate")
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
    fig.suptitle("Planted signal selection across transcript randomization", y=1.04)
    _save(
        fig,
        output_dir=output_dir,
        name="figure3_signal_selection_by_tau",
        formats=formats,
    )


def write_llm_tcga_panel_figures(
    summary: pd.DataFrame,
    *,
    output_dir: Path,
    formats: Sequence[str] = ("png", "pdf"),
    alpha: float = 0.05,
    null_effect: float = 0.0,
) -> None:
    _validate_summary(summary)
    _plot_null_type1(
        summary,
        output_dir=output_dir,
        formats=formats,
        alpha=alpha,
        null_effect=null_effect,
    )
    _plot_power(
        summary,
        output_dir=output_dir,
        formats=formats,
        null_effect=null_effect,
    )
    _plot_signal_selection(summary, output_dir=output_dir, formats=formats)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot manuscript figures from repeated LLM TCGA panel summaries."
    )
    parser.add_argument("--summary-csv", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/llm_tcga_panel_figures"),
    )
    parser.add_argument("--formats", type=_parse_formats, default=("png", "pdf"))
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--null-effect", type=float, default=0.0)
    args = parser.parse_args()

    summary = pd.read_csv(args.summary_csv)
    try:
        write_llm_tcga_panel_figures(
            summary,
            output_dir=args.output_dir,
            formats=args.formats,
            alpha=args.alpha,
            null_effect=args.null_effect,
        )
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

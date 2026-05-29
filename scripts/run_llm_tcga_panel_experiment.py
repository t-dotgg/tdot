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

from selective_inference_sim.llm_panel_experiments import (
    run_llm_panel_experiment,
    summarize_llm_panel_experiment,
)
from selective_inference_sim.llm_workflow import LocalTranscriptSelector, OpenAIResponsesSelector


def _parse_float_tuple(value: str) -> tuple[float, ...]:
    return tuple(float(item.strip()) for item in value.split(",") if item.strip())


def _build_selector(args: argparse.Namespace, parser: argparse.ArgumentParser):
    if args.selector == "local":
        return LocalTranscriptSelector()

    if not args.model:
        parser.error("--model is required when --selector openai")
    if not os.environ.get("OPENAI_API_KEY"):
        parser.error("OPENAI_API_KEY must be set when --selector openai")
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise SystemExit(
            "The OpenAI Python SDK is required for --selector openai. "
            "Install it with `python -m pip install openai`."
        ) from exc
    return OpenAIResponsesSelector(
        client=OpenAI(),
        model=args.model,
        temperature=args.temperature,
        seed=args.openai_seed,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run repeated exact-weight LLM transcript experiments on TCGA panels."
    )
    parser.add_argument("--expression-matrix", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/llm_tcga_panel_experiment"),
    )
    parser.add_argument("--selector", choices=("local", "openai"), default="local")
    parser.add_argument("--model")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--openai-seed", type=int)
    parser.add_argument("--p", type=int, default=10)
    parser.add_argument("--reps", type=int, default=50)
    parser.add_argument("--effect-sizes", default="0.0,2.0,2.5,3.0")
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--tau", type=float, default=0.5)
    parser.add_argument("--tau-values")
    parser.add_argument("--shrinkage", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=20260528)
    parser.add_argument("--signal-index", type=int, default=0)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--outer-nodes", type=int, default=15)
    parser.add_argument("--hermite-nodes", type=int, default=11)
    parser.add_argument("--fail-on-violation", action="store_true")
    args = parser.parse_args()

    expression_matrix = pd.read_csv(args.expression_matrix, index_col=0)
    selector = _build_selector(args, parser)
    tau_values = (
        _parse_float_tuple(args.tau_values)
        if args.tau_values is not None
        else (args.tau,)
    )
    results = run_llm_panel_experiment(
        expression_matrix,
        selector=selector,
        p=args.p,
        effect_sizes=_parse_float_tuple(args.effect_sizes),
        reps=args.reps,
        alpha=args.alpha,
        tau_values=tau_values,
        shrinkage=args.shrinkage,
        seed=args.seed,
        signal_index=args.signal_index,
        top_k=args.top_k,
        outer_nodes=args.outer_nodes,
        hermite_nodes=args.hermite_nodes,
        fail_on_violation=args.fail_on_violation,
    )
    summary = summarize_llm_panel_experiment(results)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output_dir / "llm_tcga_panel_experiment_results.csv", index=False)
    summary.to_csv(args.output_dir / "llm_tcga_panel_experiment_summary.csv", index=False)


if __name__ == "__main__":
    main()

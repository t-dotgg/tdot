# ruff: noqa: E402

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

os.environ.setdefault("MPLCONFIGDIR", ".matplotlib-cache")
os.environ.setdefault("XDG_CACHE_HOME", ".cache")

import numpy as np
import pandas as pd

from selective_inference_sim.llm_workflow import (
    LocalTranscriptSelector,
    OpenAIResponsesSelector,
    bounded_selection_weight_p_value,
    estimate_selection_weight,
    estimated_selection_weight_p_value,
    run_randomized_transcript_llm_workflow,
)


def _load_statistics(path: Path) -> tuple[tuple[str, ...], np.ndarray]:
    table = pd.read_csv(path)
    missing = {"feature", "z"} - set(table.columns)
    if missing:
        missing_columns = ", ".join(sorted(missing))
        raise ValueError(f"statistics CSV is missing required columns: {missing_columns}")
    if table["feature"].duplicated().any():
        raise ValueError("statistics CSV must contain unique feature names")
    feature_names = tuple(str(value) for value in table["feature"])
    statistics = table["z"].to_numpy(dtype=np.float64)
    return feature_names, statistics


def _parse_int_tuple(value: str) -> tuple[int, ...]:
    return tuple(int(item.strip()) for item in value.split(",") if item.strip())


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
        selection_mode="scoring" if args.prompt_mode == "scoring" else "selected_feature",
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a logged randomized-transcript LLM selection demo."
    )
    parser.add_argument("--statistics-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/llm_transcript_demo"))
    parser.add_argument("--selector", choices=("local", "openai"), default="local")
    parser.add_argument("--model")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--openai-seed", type=int)
    parser.add_argument("--tau", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=20260528)
    parser.add_argument("--top-k", type=int)
    parser.add_argument(
        "--prompt-mode",
        choices=("rank1", "freeform", "scoring"),
        default="rank1",
    )
    parser.add_argument("--outer-nodes", type=int, default=41)
    parser.add_argument("--hermite-nodes", type=int, default=31)
    parser.add_argument("--require-rank-one", action="store_true")
    parser.add_argument("--estimate-selection-weight", action="store_true")
    parser.add_argument("--bounded-selection-weight", action="store_true")
    parser.add_argument("--weight-draws", type=int, default=100)
    parser.add_argument("--weight-outer-nodes", type=int, default=21)
    parser.add_argument("--weight-node-draws")
    parser.add_argument("--weight-confidence-level", type=float, default=0.95)
    args = parser.parse_args()

    feature_names, statistics = _load_statistics(args.statistics_csv)
    selector = _build_selector(args, parser)
    result = run_randomized_transcript_llm_workflow(
        statistics,
        feature_names=feature_names,
        tau=args.tau,
        rng=np.random.default_rng(args.seed),
        selector=selector,
        top_k=args.top_k,
        outer_nodes=args.outer_nodes,
        hermite_nodes=args.hermite_nodes,
        prompt_mode=args.prompt_mode,
    )
    payload = result.to_log_dict()
    payload["prompt_mode"] = args.prompt_mode
    if args.require_rank_one and not result.protocol_followed:
        parser.error(str(result.protocol_violation))

    if args.estimate_selection_weight or args.bounded_selection_weight:
        weight_rng = np.random.default_rng(args.seed + 1)
        p_value_rng = np.random.default_rng(args.seed + 2)
    if args.estimate_selection_weight:
        weight_estimate = estimate_selection_weight(
            statistics,
            feature_names=feature_names,
            selected_feature=result.selected_feature,
            tau=args.tau,
            selector=selector,
            rng=weight_rng,
            draws=args.weight_draws,
            top_k=args.top_k,
            prompt_mode=args.prompt_mode,
        )
        estimated_p_value = estimated_selection_weight_p_value(
            statistics,
            feature_names=feature_names,
            selected_feature=result.selected_feature,
            tau=args.tau,
            selector=selector,
            rng=p_value_rng,
            weight_draws=args.weight_draws,
            top_k=args.top_k,
            outer_nodes=args.weight_outer_nodes,
            prompt_mode=args.prompt_mode,
        )
        payload["estimated_selection_weight"] = weight_estimate.to_log_dict()
        payload["estimated_selective_p_value"] = estimated_p_value.to_log_dict()
    if args.bounded_selection_weight:
        node_weight_draws = (
            _parse_int_tuple(args.weight_node_draws)
            if args.weight_node_draws is not None
            else None
        )
        bounded_p_value = bounded_selection_weight_p_value(
            statistics,
            feature_names=feature_names,
            selected_feature=result.selected_feature,
            tau=args.tau,
            selector=selector,
            rng=p_value_rng,
            weight_draws=args.weight_draws,
            node_weight_draws=node_weight_draws,
            top_k=args.top_k,
            outer_nodes=args.weight_outer_nodes,
            confidence_level=args.weight_confidence_level,
            prompt_mode=args.prompt_mode,
        )
        payload["bounded_selective_p_value"] = bounded_p_value.to_log_dict()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / "llm_transcript_demo_result.json"
    output_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()

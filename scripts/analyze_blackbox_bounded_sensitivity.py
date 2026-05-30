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

from selective_inference_sim.blackbox_sensitivity import (
    bounded_confidence_sensitivity,
    bounded_perturbation_sensitivity,
)


def _parse_float_tuple(value: str) -> tuple[float, ...]:
    return tuple(float(item.strip()) for item in value.split(",") if item.strip())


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


def _selected_feature(payload: dict) -> str:
    bounded = payload.get("bounded_selective_p_value", {})
    return str(bounded.get("selected_feature") or payload["selected_feature"])


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze saved black-box bounded selection-weight sensitivity."
    )
    parser.add_argument("--statistics-csv", type=Path, required=True)
    parser.add_argument("--result-json", type=Path, action="append", required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--confidence-levels", default="0.8,0.9,0.95,0.99")
    parser.add_argument("--perturbations", default="0.05,0.1,0.2")
    parser.add_argument("--integration-bound", type=float, default=8.0)
    args = parser.parse_args()

    feature_names, statistics = _load_statistics(args.statistics_csv)
    confidence_levels = _parse_float_tuple(args.confidence_levels)
    perturbations = _parse_float_tuple(args.perturbations)

    rows: list[dict] = []
    for result_path in args.result_json:
        payload = json.loads(result_path.read_text())
        bounded = payload["bounded_selective_p_value"]
        source = result_path.parent.name or result_path.stem
        selected_feature = _selected_feature(payload)
        node_estimates = bounded["node_estimates"]
        rows.extend(
            row.to_dict()
            for row in bounded_confidence_sensitivity(
                statistics,
                feature_names=feature_names,
                selected_feature=selected_feature,
                node_estimates=node_estimates,
                confidence_levels=confidence_levels,
                integration_bound=args.integration_bound,
                source=source,
            )
        )
        rows.extend(
            row.to_dict()
            for row in bounded_perturbation_sensitivity(
                statistics,
                feature_names=feature_names,
                selected_feature=selected_feature,
                node_estimates=node_estimates,
                perturbations=perturbations,
                integration_bound=args.integration_bound,
                source=source,
            )
        )

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output_csv, index=False)


if __name__ == "__main__":
    main()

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

import pandas as pd

from selective_inference_sim.llm_demo_panels import create_llm_demo_statistics_panel


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare a TCGA-derived feature,z panel for the LLM transcript demo."
    )
    parser.add_argument("--expression-matrix", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/llm_demo_panel"))
    parser.add_argument("--p", type=int, default=10)
    parser.add_argument("--effect-size", type=float, default=2.5)
    parser.add_argument("--shrinkage", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=20260528)
    parser.add_argument("--signal-gene")
    parser.add_argument("--signal-index", type=int, default=0)
    parser.add_argument("--output-prefix", default="llm_demo_panel")
    args = parser.parse_args()

    expression_matrix = pd.read_csv(args.expression_matrix, index_col=0)
    panel = create_llm_demo_statistics_panel(
        expression_matrix,
        p=args.p,
        effect_size=args.effect_size,
        shrinkage=args.shrinkage,
        seed=args.seed,
        signal_gene=args.signal_gene,
        signal_index=args.signal_index,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    panel.statistics.to_csv(
        args.output_dir / f"{args.output_prefix}_statistics.csv",
        index=False,
    )
    (args.output_dir / f"{args.output_prefix}_metadata.json").write_text(
        json.dumps(panel.metadata, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    main()

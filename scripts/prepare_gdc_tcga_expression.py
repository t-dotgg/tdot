# ruff: noqa: E402

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from urllib.parse import urlencode

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

os.environ.setdefault("MPLCONFIGDIR", ".matplotlib-cache")
os.environ.setdefault("XDG_CACHE_HOME", ".cache")

from selective_inference_sim.gdc_expression import (
    build_expression_matrix,
    file_records_from_gdc_sample_sheet,
    write_expression_matrix,
)

GDC_FILES_ENDPOINT = "https://api.gdc.cancer.gov/files"
GDC_METADATA_FIELDS = (
    "file_id",
    "file_name",
    "cases.submitter_id",
    "cases.samples.submitter_id",
    "cases.samples.sample_type",
    "cases.project.project_id",
    "analysis.workflow_type",
)


def make_star_counts_filter(*, project: str, sample_type: str) -> dict[str, object]:
    return {
        "op": "and",
        "content": [
            {
                "op": "=",
                "content": {
                    "field": "cases.project.project_id",
                    "value": [project],
                },
            },
            {
                "op": "=",
                "content": {
                    "field": "cases.samples.sample_type",
                    "value": [sample_type],
                },
            },
            {
                "op": "=",
                "content": {
                    "field": "files.data_type",
                    "value": ["Gene Expression Quantification"],
                },
            },
            {
                "op": "=",
                "content": {
                    "field": "analysis.workflow_type",
                    "value": ["STAR - Counts"],
                },
            },
            {
                "op": "=",
                "content": {
                    "field": "files.access",
                    "value": ["open"],
                },
            },
        ],
    }


def make_manifest_url(filters: dict[str, object]) -> str:
    query = urlencode({"filters": json.dumps(filters), "return_type": "manifest"})
    return f"{GDC_FILES_ENDPOINT}?{query}"


def make_metadata_url(filters: dict[str, object], *, size: int) -> str:
    query = urlencode(
        {
            "filters": json.dumps(filters),
            "format": "TSV",
            "fields": ",".join(GDC_METADATA_FIELDS),
            "size": str(size),
        },
        safe=",.",
    )
    return f"{GDC_FILES_ENDPOINT}?{query}"


def _gene_type(value: str) -> str | None:
    return None if value.lower() == "all" else value


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare a TCGA/GDC STAR-Counts expression matrix for semi-synthetic runs."
    )
    parser.add_argument("--project", default="TCGA-BRCA")
    parser.add_argument("--sample-type", default="Primary Tumor")
    parser.add_argument("--write-filter-json", type=Path)
    parser.add_argument("--write-manifest-url", type=Path)
    parser.add_argument("--write-metadata-url", type=Path)
    parser.add_argument("--metadata-size", type=int, default=2000)
    parser.add_argument("--sample-sheet", type=Path)
    parser.add_argument("--download-dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--top-variable-genes", type=int)
    parser.add_argument("--value-column", default="tpm_unstranded")
    parser.add_argument("--gene-type", default="protein_coding")
    parser.add_argument("--file-id-column", default="File ID")
    parser.add_argument("--file-name-column", default="File Name")
    parser.add_argument("--sample-id-column", default="Sample ID")
    parser.add_argument(
        "--duplicate-sample-policy",
        choices=("error", "first_file_id"),
        default="error",
        help=(
            "How to handle multiple files for one sample ID. "
            "first_file_id keeps the lexicographically first file_id per sample."
        ),
    )
    args = parser.parse_args()

    filters = make_star_counts_filter(project=args.project, sample_type=args.sample_type)
    if args.write_filter_json is not None:
        args.write_filter_json.parent.mkdir(parents=True, exist_ok=True)
        args.write_filter_json.write_text(json.dumps(filters, indent=2) + "\n")
    if args.write_manifest_url is not None:
        args.write_manifest_url.parent.mkdir(parents=True, exist_ok=True)
        args.write_manifest_url.write_text(make_manifest_url(filters) + "\n")
    if args.write_metadata_url is not None:
        args.write_metadata_url.parent.mkdir(parents=True, exist_ok=True)
        metadata_url = make_metadata_url(filters, size=args.metadata_size)
        args.write_metadata_url.write_text(metadata_url + "\n")

    build_args = (args.sample_sheet, args.download_dir, args.output)
    if all(value is None for value in build_args):
        return
    if any(value is None for value in build_args):
        parser.error("--sample-sheet, --download-dir, and --output must be provided together")

    records = file_records_from_gdc_sample_sheet(
        args.sample_sheet,
        download_dir=args.download_dir,
        file_id_column=args.file_id_column,
        file_name_column=args.file_name_column,
        sample_id_column=args.sample_id_column,
        duplicate_sample_policy=args.duplicate_sample_policy,
    )
    matrix = build_expression_matrix(
        records,
        value_column=args.value_column,
        gene_type=_gene_type(args.gene_type),
        top_variable_genes=args.top_variable_genes,
    )
    write_expression_matrix(matrix, args.output)
    print(f"wrote expression matrix with shape {matrix.shape} to {args.output}")


if __name__ == "__main__":
    main()

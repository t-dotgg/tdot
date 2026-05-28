from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

FileRecord = tuple[str, str | Path]


def _strip_ensembl_version(gene_ids: pd.Series) -> pd.Series:
    return gene_ids.astype(str).str.split(".", n=1).str[0]


def read_star_counts_file(
    path: str | Path,
    *,
    value_column: str = "tpm_unstranded",
    gene_type: str | None = "protein_coding",
    log2_transform: bool = True,
) -> pd.Series:
    """Read one GDC STAR-Counts file as a gene-indexed expression vector."""
    frame = pd.read_csv(path, sep="\t", comment="#")
    required = {"gene_id", "gene_name", "gene_type", value_column}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"missing required columns: {missing}")

    if gene_type is not None:
        frame = frame.loc[frame["gene_type"] == gene_type].copy()
    values = pd.to_numeric(frame[value_column], errors="coerce")
    if values.isna().any():
        raise ValueError(f"{value_column} contains non-numeric values")
    if (values < 0.0).any():
        raise ValueError(f"{value_column} contains negative values")

    expression = pd.Series(
        values.to_numpy(dtype=np.float64),
        index=_strip_ensembl_version(frame["gene_id"]),
        name=Path(path).stem,
    )
    if expression.index.has_duplicates:
        expression = expression.groupby(level=0).mean()
    if log2_transform:
        expression = np.log2(expression + 1.0)
    return expression.sort_index()


def build_expression_matrix(
    file_records: Sequence[FileRecord],
    *,
    value_column: str = "tpm_unstranded",
    gene_type: str | None = "protein_coding",
    top_variable_genes: int | None = None,
) -> pd.DataFrame:
    """Build a sample-by-gene matrix from local GDC STAR-Counts files."""
    if not file_records:
        raise ValueError("file_records must contain at least one sample")
    if top_variable_genes is not None and top_variable_genes < 1:
        raise ValueError("top_variable_genes must be positive")

    rows = {}
    for sample_id, path in file_records:
        if sample_id in rows:
            raise ValueError(f"duplicate sample_id: {sample_id}")
        rows[sample_id] = read_star_counts_file(
            path,
            value_column=value_column,
            gene_type=gene_type,
        )

    matrix = pd.DataFrame.from_dict(rows, orient="index")
    matrix.index.name = "sample_id"
    matrix = matrix.dropna(axis=1)
    if matrix.empty:
        raise ValueError("no common genes found across STAR-Counts files")

    if top_variable_genes is not None and top_variable_genes < matrix.shape[1]:
        variances = matrix.var(axis=0, ddof=1)
        selected = variances.sort_values(ascending=False).head(top_variable_genes).index
        matrix = matrix.loc[:, selected]

    return matrix.sort_index(axis=1)


def file_records_from_gdc_sample_sheet(
    sample_sheet_path: str | Path,
    *,
    download_dir: str | Path,
    file_id_column: str = "File ID",
    file_name_column: str = "File Name",
    sample_id_column: str = "Sample ID",
    duplicate_sample_policy: str = "error",
) -> list[tuple[str, Path]]:
    if duplicate_sample_policy not in {"error", "first_file_id"}:
        raise ValueError(
            "duplicate_sample_policy must be one of: error, first_file_id"
        )
    sample_sheet = pd.read_csv(sample_sheet_path, sep="\t")
    required = {file_id_column, file_name_column, sample_id_column}
    missing = sorted(required.difference(sample_sheet.columns))
    if missing:
        raise ValueError(f"sample sheet missing required columns: {missing}")

    if duplicate_sample_policy == "first_file_id":
        sample_sheet = sample_sheet.sort_values(
            by=[sample_id_column, file_id_column, file_name_column],
            kind="mergesort",
        )

    download_dir = Path(download_dir)
    records: list[tuple[str, Path]] = []
    seen_samples: set[str] = set()
    for row in sample_sheet.to_dict("records"):
        sample_id = str(row[sample_id_column])
        if sample_id in seen_samples:
            if duplicate_sample_policy == "first_file_id":
                continue
            raise ValueError(f"duplicate sample_id in sample sheet: {sample_id}")
        seen_samples.add(sample_id)

        file_id = str(row[file_id_column])
        file_name = str(row[file_name_column])
        nested_path = download_dir / file_id / file_name
        flat_path = download_dir / file_name
        if nested_path.exists():
            path = nested_path
        elif flat_path.exists():
            path = flat_path
        else:
            raise FileNotFoundError(
                f"could not find downloaded file for {sample_id}: "
                f"{nested_path} or {flat_path}"
            )
        records.append((sample_id, path))
    return records


def write_expression_matrix(matrix: pd.DataFrame, output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    matrix.to_csv(output_path)

from __future__ import annotations

import pandas as pd
import pytest

from selective_inference_sim.gdc_expression import (
    build_expression_matrix,
    file_records_from_gdc_sample_sheet,
    read_star_counts_file,
    write_expression_matrix,
)


def _write_star_counts(path, rows: list[dict[str, object]]) -> None:
    frame = pd.DataFrame(rows)
    path.write_text("# gdc metadata line\n" + frame.to_csv(sep="\t", index=False))


def test_read_star_counts_file_filters_gene_type_and_log_transforms_tpm(tmp_path):
    path = tmp_path / "sample.tsv"
    _write_star_counts(
        path,
        [
            {
                "gene_id": "ENSG1.1",
                "gene_name": "GENE1",
                "gene_type": "protein_coding",
                "tpm_unstranded": 3.0,
            },
            {
                "gene_id": "ENSG2.1",
                "gene_name": "GENE2",
                "gene_type": "lncRNA",
                "tpm_unstranded": 7.0,
            },
        ],
    )

    expression = read_star_counts_file(path, gene_type="protein_coding")

    assert list(expression.index) == ["ENSG1"]
    assert expression.loc["ENSG1"] == pytest.approx(2.0)


def test_read_star_counts_file_rejects_missing_required_columns(tmp_path):
    path = tmp_path / "bad.tsv"
    pd.DataFrame({"gene_id": ["ENSG1.1"], "tpm_unstranded": [1.0]}).to_csv(
        path,
        sep="\t",
        index=False,
    )

    with pytest.raises(ValueError, match="missing required columns"):
        read_star_counts_file(path)


def test_build_expression_matrix_intersects_genes_and_keeps_requested_top_variable_genes(tmp_path):
    sample_a = tmp_path / "sample_a.tsv"
    sample_b = tmp_path / "sample_b.tsv"
    sample_c = tmp_path / "sample_c.tsv"
    rows = [
        {
            "gene_id": "ENSG1.1",
            "gene_name": "LOWVAR",
            "gene_type": "protein_coding",
            "tpm_unstranded": 1.0,
        },
        {
            "gene_id": "ENSG2.1",
            "gene_name": "HIGHVAR",
            "gene_type": "protein_coding",
            "tpm_unstranded": 2.0,
        },
        {
            "gene_id": "ENSG3.1",
            "gene_name": "MEDVAR",
            "gene_type": "protein_coding",
            "tpm_unstranded": 4.0,
        },
    ]
    _write_star_counts(sample_a, rows)
    _write_star_counts(
        sample_b,
        [
            {**rows[0], "tpm_unstranded": 1.0},
            {**rows[1], "tpm_unstranded": 20.0},
            {**rows[2], "tpm_unstranded": 5.0},
        ],
    )
    _write_star_counts(
        sample_c,
        [
            {**rows[0], "tpm_unstranded": 1.0},
            {**rows[1], "tpm_unstranded": 50.0},
            {**rows[2], "tpm_unstranded": 8.0},
        ],
    )

    matrix = build_expression_matrix(
        [
            ("sample-a", sample_a),
            ("sample-b", sample_b),
            ("sample-c", sample_c),
        ],
        top_variable_genes=2,
    )

    assert list(matrix.index) == ["sample-a", "sample-b", "sample-c"]
    assert matrix.shape == (3, 2)
    assert "ENSG2" in matrix.columns
    assert "ENSG3" in matrix.columns
    assert "ENSG1" not in matrix.columns


def test_write_expression_matrix_round_trips_csv(tmp_path):
    matrix = pd.DataFrame(
        {"ENSG1": [1.0, 2.0], "ENSG2": [3.0, 4.0]},
        index=pd.Index(["sample-a", "sample-b"], name="sample_id"),
    )
    output_path = tmp_path / "expression.csv"

    write_expression_matrix(matrix, output_path)

    reloaded = pd.read_csv(output_path, index_col=0)
    pd.testing.assert_frame_equal(reloaded, matrix)


def test_file_records_from_gdc_sample_sheet_finds_gdc_client_download_paths(tmp_path):
    download_dir = tmp_path / "gdc"
    downloaded_file = download_dir / "file-uuid-1" / "counts.tsv"
    downloaded_file.parent.mkdir(parents=True)
    downloaded_file.write_text("placeholder")
    sample_sheet = tmp_path / "sample_sheet.tsv"
    pd.DataFrame(
        {
            "File ID": ["file-uuid-1"],
            "File Name": ["counts.tsv"],
            "Sample ID": ["TCGA-XX-0001-01A"],
        }
    ).to_csv(sample_sheet, sep="\t", index=False)

    records = file_records_from_gdc_sample_sheet(sample_sheet, download_dir=download_dir)

    assert records == [("TCGA-XX-0001-01A", downloaded_file)]


def test_file_records_from_gdc_sample_sheet_rejects_duplicate_sample_ids_by_default(
    tmp_path,
):
    download_dir = tmp_path / "gdc"
    for file_id in ("file-uuid-1", "file-uuid-2"):
        downloaded_file = download_dir / file_id / "counts.tsv"
        downloaded_file.parent.mkdir(parents=True)
        downloaded_file.write_text("placeholder")
    sample_sheet = tmp_path / "sample_sheet.tsv"
    pd.DataFrame(
        {
            "File ID": ["file-uuid-1", "file-uuid-2"],
            "File Name": ["counts.tsv", "counts.tsv"],
            "Sample ID": ["TCGA-XX-0001-01A", "TCGA-XX-0001-01A"],
        }
    ).to_csv(sample_sheet, sep="\t", index=False)

    with pytest.raises(ValueError, match="duplicate sample_id"):
        file_records_from_gdc_sample_sheet(sample_sheet, download_dir=download_dir)


def test_file_records_from_gdc_sample_sheet_keeps_first_file_id_for_duplicates(
    tmp_path,
):
    download_dir = tmp_path / "gdc"
    lower_file = download_dir / "file-uuid-1" / "counts.tsv"
    higher_file = download_dir / "file-uuid-2" / "counts.tsv"
    for downloaded_file in (lower_file, higher_file):
        downloaded_file.parent.mkdir(parents=True)
        downloaded_file.write_text("placeholder")
    sample_sheet = tmp_path / "sample_sheet.tsv"
    pd.DataFrame(
        {
            "File ID": ["file-uuid-2", "file-uuid-1"],
            "File Name": ["counts.tsv", "counts.tsv"],
            "Sample ID": ["TCGA-XX-0001-01A", "TCGA-XX-0001-01A"],
        }
    ).to_csv(sample_sheet, sep="\t", index=False)

    records = file_records_from_gdc_sample_sheet(
        sample_sheet,
        download_dir=download_dir,
        duplicate_sample_policy="first_file_id",
    )

    assert records == [("TCGA-XX-0001-01A", lower_file)]

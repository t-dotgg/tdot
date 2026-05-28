from __future__ import annotations

import json
import subprocess
import sys

import pandas as pd


def test_prepare_gdc_script_writes_tcga_star_counts_filter(tmp_path):
    output_path = tmp_path / "filter.json"
    metadata_url_path = tmp_path / "metadata_url.txt"

    subprocess.run(
        [
            sys.executable,
            "scripts/prepare_gdc_tcga_expression.py",
            "--write-filter-json",
            str(output_path),
            "--write-metadata-url",
            str(metadata_url_path),
            "--project",
            "TCGA-BRCA",
            "--sample-type",
            "Primary Tumor",
        ],
        check=True,
    )

    payload = json.loads(output_path.read_text())
    serialized = json.dumps(payload)
    assert "TCGA-BRCA" in serialized
    assert "Gene Expression Quantification" in serialized
    assert "STAR - Counts" in serialized
    assert "Primary Tumor" in serialized
    metadata_url = metadata_url_path.read_text()
    assert "format=TSV" in metadata_url
    assert "cases.samples.submitter_id" in metadata_url


def test_gdc_semisynthetic_runner_writes_summary_tables(tmp_path):
    matrix = pd.DataFrame(
        {
            "gene_a": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
            "gene_b": [5.0, 4.0, 3.0, 2.0, 1.0, 0.0],
            "gene_c": [1.0, 1.4, 0.8, 1.7, 0.9, 1.9],
            "gene_d": [2.0, 2.2, 2.1, 2.4, 2.3, 2.5],
        },
        index=pd.Index([f"s{i}" for i in range(6)], name="sample_id"),
    )
    matrix_path = tmp_path / "expression.csv"
    output_dir = tmp_path / "tables"
    matrix.to_csv(matrix_path)

    subprocess.run(
        [
            sys.executable,
            "scripts/run_gdc_semisynthetic_simulation.py",
            "--expression-matrix",
            str(matrix_path),
            "--output-dir",
            str(output_dir),
            "--p",
            "3",
            "--reps",
            "1",
            "--effect-sizes",
            "0.0,1.5",
            "--seed",
            "321",
            "--shrinkage",
            "0.3",
            "--single-taus",
            "0.5",
            "--repeated-configs",
            "0.5:3",
            "--outer-nodes",
            "7",
            "--hermite-nodes",
            "5",
        ],
        check=True,
    )

    assert (output_dir / "gdc_semisynthetic_results.csv").exists()
    assert (output_dir / "gdc_semisynthetic_null_summary.csv").exists()
    assert (output_dir / "gdc_semisynthetic_selected_rejection_summary.csv").exists()
    assert (output_dir / "gdc_semisynthetic_power_summary.csv").exists()
    assert (output_dir / "gdc_semisynthetic_selection_summary.csv").exists()
    assert (output_dir / "gdc_semisynthetic_true_signal_rejection_summary.csv").exists()


def test_gdc_robustness_grid_runner_writes_summary_tables(tmp_path):
    matrix = pd.DataFrame(
        {
            "gene_a": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
            "gene_b": [5.0, 4.0, 3.0, 2.0, 1.0, 0.0],
            "gene_c": [1.0, 1.4, 0.8, 1.7, 0.9, 1.9],
            "gene_d": [2.0, 2.2, 2.1, 2.4, 2.3, 2.5],
        },
        index=pd.Index([f"s{i}" for i in range(6)], name="sample_id"),
    )
    matrix_path = tmp_path / "expression.csv"
    output_dir = tmp_path / "tables"
    matrix.to_csv(matrix_path)

    subprocess.run(
        [
            sys.executable,
            "scripts/run_gdc_robustness_grid.py",
            "--expression-matrix",
            str(matrix_path),
            "--output-dir",
            str(output_dir),
            "--p-values",
            "3",
            "--shrinkages",
            "0.3",
            "--seeds",
            "321,322",
            "--reps",
            "1",
            "--effect-sizes",
            "0.0,1.5",
            "--single-taus",
            "0.5",
            "--repeated-configs",
            "0.5:3",
            "--outer-nodes",
            "7",
            "--hermite-nodes",
            "5",
        ],
        check=True,
    )

    assert (output_dir / "gdc_robustness_results.csv").exists()
    assert (output_dir / "gdc_robustness_null_summary_by_config.csv").exists()
    assert (output_dir / "gdc_robustness_selected_rejection_summary_by_config.csv").exists()
    assert (output_dir / "gdc_robustness_power_summary_by_config.csv").exists()
    assert (output_dir / "gdc_robustness_selection_summary_by_config.csv").exists()
    assert (output_dir / "gdc_robustness_true_signal_rejection_summary_by_config.csv").exists()

    selected_rejection_summary = pd.read_csv(
        output_dir / "gdc_robustness_selected_rejection_summary_by_config.csv"
    )
    assert set(selected_rejection_summary["grid_p"]) == {3}
    assert set(selected_rejection_summary["grid_shrinkage"]) == {0.3}

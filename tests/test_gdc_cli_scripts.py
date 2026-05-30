from __future__ import annotations

import json
import os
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


def test_llm_transcript_demo_runner_writes_logged_result(tmp_path):
    statistics = pd.DataFrame(
        {
            "feature": ["gene_a", "gene_b", "gene_c"],
            "z": [0.1, 2.2, -0.3],
        }
    )
    statistics_path = tmp_path / "statistics.csv"
    output_dir = tmp_path / "llm_demo"
    statistics.to_csv(statistics_path, index=False)

    subprocess.run(
        [
            sys.executable,
            "scripts/run_llm_transcript_demo.py",
            "--statistics-csv",
            str(statistics_path),
            "--output-dir",
            str(output_dir),
            "--tau",
            "0.01",
            "--seed",
            "42",
            "--outer-nodes",
            "15",
            "--hermite-nodes",
            "11",
            "--estimate-selection-weight",
            "--weight-draws",
            "4",
            "--weight-outer-nodes",
            "5",
        ],
        check=True,
    )

    output_path = output_dir / "llm_transcript_demo_result.json"
    assert output_path.exists()
    payload = json.loads(output_path.read_text())
    assert payload["selected_feature"] == "gene_b"
    assert "RTC_PROMPT_V1" in payload["prompt"]
    assert payload["transcript"]["prompt_id"] == "rtc_prompt_v1"
    assert 0.0 <= payload["naive_p_value"] <= 1.0
    assert 0.0 <= payload["selective_p_value"] <= 1.0
    assert payload["estimated_selection_weight"]["draws"] == 4
    assert payload["estimated_selection_weight"]["selected_feature"] == "gene_b"
    assert payload["estimated_selective_p_value"]["selected_feature"] == "gene_b"
    assert len(payload["estimated_selective_p_value"]["node_estimates"]) == 5


def test_llm_transcript_demo_runner_writes_bounded_black_box_p_value(tmp_path):
    statistics = pd.DataFrame(
        {
            "feature": ["gene_a", "gene_b", "gene_c"],
            "z": [0.1, 2.2, -0.3],
        }
    )
    statistics_path = tmp_path / "statistics.csv"
    output_dir = tmp_path / "llm_demo_bounded"
    statistics.to_csv(statistics_path, index=False)

    subprocess.run(
        [
            sys.executable,
            "scripts/run_llm_transcript_demo.py",
            "--statistics-csv",
            str(statistics_path),
            "--output-dir",
            str(output_dir),
            "--tau",
            "0.01",
            "--seed",
            "42",
            "--prompt-mode",
            "freeform",
            "--bounded-selection-weight",
            "--weight-draws",
            "4",
            "--weight-outer-nodes",
            "5",
            "--weight-node-draws",
            "4,5,6,7,8",
            "--weight-confidence-level",
            "0.9",
        ],
        check=True,
    )

    payload = json.loads((output_dir / "llm_transcript_demo_result.json").read_text())
    bounded = payload["bounded_selective_p_value"]
    assert bounded["selected_feature"] == "gene_b"
    assert 0.0 <= bounded["p_lower"] <= bounded["p_value"] <= bounded["p_upper"] <= 1.0
    assert bounded["confidence_level"] == 0.9
    assert bounded["interval_method"] == "clopper_pearson_bonferroni"
    assert len(bounded["node_estimates"]) == 5
    assert [node["draws"] for node in bounded["node_estimates"]] == [4, 5, 6, 7, 8]


def test_blackbox_bounded_sensitivity_cli_writes_rows(tmp_path):
    statistics = pd.DataFrame(
        {
            "feature": ["gene_a", "gene_b"],
            "z": [1.5, -0.2],
        }
    )
    statistics_path = tmp_path / "statistics.csv"
    result_path = tmp_path / "result.json"
    output_csv = tmp_path / "sensitivity.csv"
    statistics.to_csv(statistics_path, index=False)
    result_path.write_text(
        json.dumps(
            {
                "selected_feature": "gene_a",
                "bounded_selective_p_value": {
                    "node_estimates": [
                        {
                            "candidate_value": -6.196773353931867,
                            "draws": 40,
                            "selection_count": 0,
                        },
                        {
                            "candidate_value": 0.0,
                            "draws": 80,
                            "selection_count": 12,
                        },
                        {
                            "candidate_value": 6.196773353931867,
                            "draws": 40,
                            "selection_count": 40,
                        },
                    ]
                },
            }
        )
    )

    subprocess.run(
        [
            sys.executable,
            "scripts/analyze_blackbox_bounded_sensitivity.py",
            "--statistics-csv",
            str(statistics_path),
            "--result-json",
            str(result_path),
            "--output-csv",
            str(output_csv),
            "--confidence-levels",
            "0.8,0.95",
            "--perturbations",
            "0.05,0.2",
        ],
        check=True,
    )

    output = pd.read_csv(output_csv)
    assert set(output["analysis_type"]) == {"confidence", "perturbation"}
    assert len(output) == 4
    assert output["p_upper"].between(0.0, 1.0).all()
    assert output["p_lower"].between(0.0, 1.0).all()


def test_llm_transcript_demo_runner_supports_openai_selector_with_fake_sdk(tmp_path):
    fake_sdk_dir = tmp_path / "fake_sdk"
    fake_sdk_dir.mkdir()
    (fake_sdk_dir / "openai.py").write_text(
        """
class _Response:
    output_text = '{"selected_feature": "gene_b"}'


class _Responses:
    def create(self, **kwargs):
        if kwargs["model"] != "fake-model":
            raise AssertionError("model was not forwarded")
        if kwargs["temperature"] != 0.0:
            raise AssertionError("temperature was not forwarded")
        if kwargs["seed"] != 123:
            raise AssertionError("seed was not forwarded")
        if kwargs["input"][0]["role"] != "user":
            raise AssertionError("prompt input was not formatted")
        return _Response()


class OpenAI:
    def __init__(self):
        self.responses = _Responses()
""".lstrip()
    )
    statistics = pd.DataFrame(
        {
            "feature": ["gene_a", "gene_b", "gene_c"],
            "z": [0.1, 2.2, -0.3],
        }
    )
    statistics_path = tmp_path / "statistics.csv"
    output_dir = tmp_path / "llm_demo_openai"
    statistics.to_csv(statistics_path, index=False)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(fake_sdk_dir)
    env["OPENAI_API_KEY"] = "fake-key"

    subprocess.run(
        [
            sys.executable,
            "scripts/run_llm_transcript_demo.py",
            "--selector",
            "openai",
            "--model",
            "fake-model",
            "--openai-seed",
            "123",
            "--statistics-csv",
            str(statistics_path),
            "--output-dir",
            str(output_dir),
            "--tau",
            "0.01",
            "--seed",
            "42",
            "--outer-nodes",
            "15",
            "--hermite-nodes",
            "11",
        ],
        check=True,
        env=env,
    )

    payload = json.loads((output_dir / "llm_transcript_demo_result.json").read_text())
    assert payload["selected_feature"] == "gene_b"
    assert payload["selector_response"]["response_text"] == '{"selected_feature": "gene_b"}'


def test_llm_transcript_demo_runner_supports_openai_scoring_protocol(tmp_path):
    fake_sdk_dir = tmp_path / "fake_sdk"
    fake_sdk_dir.mkdir()
    (fake_sdk_dir / "openai.py").write_text(
        """
class _Response:
    output_text = (
        '{"scores":['
        '{"feature":"gene_a","score":10},'
        '{"feature":"gene_b","score":95},'
        '{"feature":"gene_c","score":20}'
        ']}'
    )


class _Responses:
    def create(self, **kwargs):
        if kwargs["text"]["format"]["name"] != "rtc_scored_hypotheses":
            raise AssertionError("scoring schema was not requested")
        if "score every transcript feature" not in kwargs["input"][0]["content"].lower():
            raise AssertionError("scoring prompt was not rendered")
        return _Response()


class OpenAI:
    def __init__(self):
        self.responses = _Responses()
""".lstrip()
    )
    statistics = pd.DataFrame(
        {
            "feature": ["gene_a", "gene_b", "gene_c"],
            "z": [0.1, 2.2, -0.3],
        }
    )
    statistics_path = tmp_path / "statistics.csv"
    output_dir = tmp_path / "llm_demo_openai_scoring"
    statistics.to_csv(statistics_path, index=False)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(fake_sdk_dir)
    env["OPENAI_API_KEY"] = "fake-key"

    subprocess.run(
        [
            sys.executable,
            "scripts/run_llm_transcript_demo.py",
            "--selector",
            "openai",
            "--model",
            "fake-model",
            "--statistics-csv",
            str(statistics_path),
            "--output-dir",
            str(output_dir),
            "--tau",
            "0.01",
            "--seed",
            "42",
            "--prompt-mode",
            "scoring",
            "--outer-nodes",
            "15",
            "--hermite-nodes",
            "11",
        ],
        check=True,
        env=env,
    )

    payload = json.loads((output_dir / "llm_transcript_demo_result.json").read_text())
    assert payload["prompt_mode"] == "scoring"
    assert payload["selected_feature"] == "gene_b"
    assert "scores" in payload["selector_response"]["response_text"]


def test_llm_transcript_demo_runner_can_require_rank_one_protocol(tmp_path):
    fake_sdk_dir = tmp_path / "fake_sdk"
    fake_sdk_dir.mkdir()
    (fake_sdk_dir / "openai.py").write_text(
        """
class _Response:
    output_text = '{"selected_feature": "gene_a"}'


class _Responses:
    def create(self, **kwargs):
        return _Response()


class OpenAI:
    def __init__(self):
        self.responses = _Responses()
""".lstrip()
    )
    statistics = pd.DataFrame(
        {
            "feature": ["gene_a", "gene_b", "gene_c"],
            "z": [0.1, 2.2, -0.3],
        }
    )
    statistics_path = tmp_path / "statistics.csv"
    output_dir = tmp_path / "llm_demo_openai"
    statistics.to_csv(statistics_path, index=False)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(fake_sdk_dir)
    env["OPENAI_API_KEY"] = "fake-key"

    completed = subprocess.run(
        [
            sys.executable,
            "scripts/run_llm_transcript_demo.py",
            "--selector",
            "openai",
            "--model",
            "fake-model",
            "--statistics-csv",
            str(statistics_path),
            "--output-dir",
            str(output_dir),
            "--tau",
            "0.01",
            "--seed",
            "42",
            "--require-rank-one",
        ],
        env=env,
        text=True,
        capture_output=True,
    )

    assert completed.returncode == 2
    assert "selector did not choose transcript rank 1" in completed.stderr


def test_prepare_llm_demo_panel_runner_writes_statistics_and_metadata(tmp_path):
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
    output_dir = tmp_path / "llm_panel"
    matrix.to_csv(matrix_path)

    subprocess.run(
        [
            sys.executable,
            "scripts/prepare_llm_demo_panel.py",
            "--expression-matrix",
            str(matrix_path),
            "--output-dir",
            str(output_dir),
            "--p",
            "3",
            "--effect-size",
            "1.5",
            "--signal-gene",
            "gene_b",
            "--shrinkage",
            "0.3",
            "--seed",
            "123",
        ],
        check=True,
    )

    statistics_path = output_dir / "llm_demo_panel_statistics.csv"
    metadata_path = output_dir / "llm_demo_panel_metadata.json"
    assert statistics_path.exists()
    assert metadata_path.exists()
    statistics = pd.read_csv(statistics_path)
    metadata = json.loads(metadata_path.read_text())
    assert list(statistics.columns) == ["feature", "z"]
    assert len(statistics) == 3
    assert "gene_b" in set(statistics["feature"])
    assert metadata["signal_gene"] == "gene_b"
    assert metadata["effect_size"] == 1.5
    assert metadata["shrinkage"] == 0.3
    assert metadata["seed"] == 123


def test_llm_tcga_panel_experiment_runner_writes_results_and_summaries(tmp_path):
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
    output_dir = tmp_path / "llm_experiment"
    matrix.to_csv(matrix_path)

    subprocess.run(
        [
            sys.executable,
            "scripts/run_llm_tcga_panel_experiment.py",
            "--expression-matrix",
            str(matrix_path),
            "--output-dir",
            str(output_dir),
            "--selector",
            "local",
            "--p",
            "3",
            "--reps",
            "2",
            "--effect-sizes",
            "0.0,1.5",
            "--alpha",
            "0.05",
            "--tau",
            "0.2",
            "--tau-values",
            "0.2,0.4",
            "--shrinkage",
            "0.3",
            "--seed",
            "123",
            "--outer-nodes",
            "7",
            "--hermite-nodes",
            "5",
        ],
        check=True,
    )

    results_path = output_dir / "llm_tcga_panel_experiment_results.csv"
    summary_path = output_dir / "llm_tcga_panel_experiment_summary.csv"
    assert results_path.exists()
    assert summary_path.exists()
    results = pd.read_csv(results_path)
    summary = pd.read_csv(summary_path)
    assert len(results) == 8
    assert {
        "effect_size",
        "rep",
        "tau",
        "panel_seed",
        "selected_feature",
        "selected_rank",
        "protocol_followed",
        "naive_p_value",
        "selective_p_value",
        "naive_reject",
        "selective_reject",
        "signal_selected",
        "sample_split_selected_feature",
        "sample_split_p_value",
        "sample_split_reject",
        "sample_split_signal_selected",
        "rank1_feature",
        "transcript_order",
    }.issubset(results.columns)
    assert set(results["tau"]) == {0.2, 0.4}
    assert set(summary["effect_size"]) == {0.0, 1.5}
    assert set(summary["reps"]) == {2}
    assert set(summary["tau"]) == {0.2, 0.4}


def test_llm_tcga_panel_figure_runner_writes_manuscript_figures(tmp_path):
    summary = pd.DataFrame(
        {
            "effect_size": [0.0, 0.0, 1.5, 1.5],
            "tau": [0.2, 0.4, 0.2, 0.4],
            "reps": [50, 50, 50, 50],
            "protocol_follow_rate": [1.0, 1.0, 1.0, 1.0],
            "naive_reject_rate": [0.24, 0.18, 0.74, 0.68],
            "selective_reject_rate": [0.04, 0.06, 0.48, 0.42],
            "sample_split_reject_rate": [0.04, 0.04, 0.34, 0.28],
            "signal_selection_rate": [0.12, 0.10, 0.72, 0.62],
            "sample_split_signal_selection_rate": [0.10, 0.08, 0.66, 0.54],
        }
    )
    summary_path = tmp_path / "llm_tcga_panel_experiment_summary.csv"
    output_dir = tmp_path / "figures"
    summary.to_csv(summary_path, index=False)

    subprocess.run(
        [
            sys.executable,
            "scripts/plot_llm_tcga_panel_figures.py",
            "--summary-csv",
            str(summary_path),
            "--output-dir",
            str(output_dir),
            "--formats",
            "png",
        ],
        check=True,
    )

    expected_figures = [
        "figure1_null_type1_by_tau.png",
        "figure2_power_by_effect_and_tau.png",
        "figure3_signal_selection_by_tau.png",
    ]
    for figure_name in expected_figures:
        figure_path = output_dir / figure_name
        assert figure_path.exists()
        assert figure_path.read_bytes().startswith(b"\x89PNG")

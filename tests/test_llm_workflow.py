import numpy as np
import pytest

from selective_inference_sim.correlated_gaussian import conditional_gaussian_parameters
from selective_inference_sim.deterministic_transcripts import (
    randomized_transcript_conditional_quadrature_p_value,
)
from selective_inference_sim.llm_workflow import (
    BlackBoxBoundedSelectivePValueResult,
    LocalTranscriptSelector,
    OpenAIResponsesSelector,
    RandomizedTranscript,
    SelectorResponse,
    TranscriptEntry,
    bounded_selection_weight_p_value,
    build_randomized_transcript,
    estimate_selection_weight,
    estimated_selection_weight_p_value,
    render_hypothesis_prompt,
    run_randomized_transcript_llm_workflow,
)


def test_build_randomized_transcript_ranks_visible_noisy_scores():
    statistics = np.array([0.2, 1.4, -0.5, 0.8], dtype=np.float64)
    feature_names = ("gene_a", "gene_b", "gene_c", "gene_d")

    transcript = build_randomized_transcript(
        statistics,
        feature_names=feature_names,
        tau=0.4,
        rng=np.random.default_rng(123),
        top_k=3,
    )

    assert transcript.prompt_id == "rtc_prompt_v1"
    assert [entry.rank for entry in transcript.entries] == [1, 2, 3]
    assert len(transcript.entries) == 3
    scores = [entry.transcript_score for entry in transcript.entries]
    assert scores == sorted(scores, reverse=True)
    assert {entry.feature_name for entry in transcript.entries}.issubset(feature_names)


def test_render_hypothesis_prompt_logs_protocol_and_hides_raw_statistics():
    statistics = np.array([2.12345, 0.4, -0.1], dtype=np.float64)
    transcript = build_randomized_transcript(
        statistics,
        feature_names=("gene_a", "gene_b", "gene_c"),
        tau=0.6,
        rng=np.random.default_rng(2),
        top_k=3,
    )

    prompt = render_hypothesis_prompt(transcript)

    assert "RTC_PROMPT_V1" in prompt
    assert "Select exactly one feature" in prompt
    assert "rank 1" in prompt
    assert "highest randomized score" in prompt
    assert "gene_a" in prompt
    assert "gene_b" in prompt
    assert "2.12345" not in prompt


def test_render_freeform_prompt_does_not_force_rank_one():
    transcript = build_randomized_transcript(
        np.array([1.2, 1.0, 0.4], dtype=np.float64),
        feature_names=("gene_a", "gene_b", "gene_c"),
        tau=0.4,
        rng=np.random.default_rng(3),
        top_k=3,
    )

    prompt = render_hypothesis_prompt(transcript, prompt_mode="freeform")

    assert "RTC_PROMPT_V1" in prompt
    assert "select the rank 1" not in prompt.lower()
    assert "Return JSON" in prompt
    assert "randomized_score" in prompt


def test_render_scoring_prompt_requests_feature_scores_and_frozen_rule():
    transcript = build_randomized_transcript(
        np.array([1.2, 1.0, 0.4], dtype=np.float64),
        feature_names=("gene_a", "gene_b", "gene_c"),
        tau=0.4,
        rng=np.random.default_rng(3),
        top_k=3,
    )

    prompt = render_hypothesis_prompt(transcript, prompt_mode="scoring")

    assert "RTC_PROMPT_V1" in prompt
    assert "score every transcript feature" in prompt.lower()
    assert "0 to 100" in prompt
    assert "select the rank 1" not in prompt.lower()
    assert "scores" in prompt


def test_local_transcript_selector_chooses_top_visible_entry():
    transcript = build_randomized_transcript(
        np.array([0.0, 2.5, 0.2], dtype=np.float64),
        feature_names=("gene_a", "gene_b", "gene_c"),
        tau=0.01,
        rng=np.random.default_rng(8),
        top_k=3,
    )
    selector = LocalTranscriptSelector()

    response = selector.select(render_hypothesis_prompt(transcript), transcript)

    assert response.selected_feature == transcript.entries[0].feature_name
    assert response.selected_rank == 1
    assert response.response_text.startswith("{")


def test_randomized_transcript_llm_workflow_returns_logged_p_values():
    statistics = np.array([0.1, 2.3, -0.4], dtype=np.float64)

    result = run_randomized_transcript_llm_workflow(
        statistics,
        feature_names=("gene_a", "gene_b", "gene_c"),
        tau=0.01,
        rng=np.random.default_rng(42),
        selector=LocalTranscriptSelector(),
        outer_nodes=15,
        hermite_nodes=11,
    )

    assert result.selected_feature == "gene_b"
    assert result.selected_index == 1
    assert 0.0 <= result.naive_p_value <= 1.0
    assert 0.0 <= result.selective_p_value <= 1.0
    assert result.selective_denominator > 0.0
    assert result.transcript.prompt_id == "rtc_prompt_v1"
    assert result.selector_response.selected_feature == "gene_b"
    assert result.protocol_followed is True
    assert result.protocol_violation is None
    assert result.to_log_dict()["selected_feature"] == "gene_b"
    assert result.to_log_dict()["protocol_followed"] is True


def test_randomized_transcript_llm_workflow_marks_rank_one_protocol_violation():
    class SecondRankSelector:
        def select(self, prompt, transcript):
            del prompt
            selected = transcript.entries[1]
            return SelectorResponse(
                selected_feature=selected.feature_name,
                selected_rank=selected.rank,
                response_text=f'{{"selected_feature": "{selected.feature_name}"}}',
            )

    result = run_randomized_transcript_llm_workflow(
        np.array([0.1, 2.3, -0.4], dtype=np.float64),
        feature_names=("gene_a", "gene_b", "gene_c"),
        tau=0.01,
        rng=np.random.default_rng(42),
        selector=SecondRankSelector(),
        outer_nodes=15,
        hermite_nodes=11,
    )

    assert result.selector_response.selected_rank == 2
    assert result.protocol_followed is False
    assert result.protocol_violation == "selector did not choose transcript rank 1"
    assert result.to_log_dict()["protocol_followed"] is False


def test_correlated_workflow_tests_selected_feature_against_null_mean():
    statistics = np.array([2.0, 0.2, -0.4], dtype=np.float64)
    precision = np.eye(3, dtype=np.float64)
    planted_mean = np.array([2.5, 0.0, 0.0], dtype=np.float64)
    selected_null_mean = planted_mean.copy()
    selected_null_mean[0] = 0.0
    conditional_mean, conditional_sd = conditional_gaussian_parameters(
        statistics,
        precision=precision,
        selected_index=0,
        null_mean=selected_null_mean,
    )
    expected = randomized_transcript_conditional_quadrature_p_value(
        statistics,
        selected_index=0,
        tau=0.01,
        conditional_mean=conditional_mean,
        conditional_sd=conditional_sd,
        outer_nodes=15,
        hermite_nodes=11,
    )

    result = run_randomized_transcript_llm_workflow(
        statistics,
        feature_names=("gene_a", "gene_b", "gene_c"),
        tau=0.01,
        rng=np.random.default_rng(42),
        selector=LocalTranscriptSelector(),
        precision=precision,
        null_mean=planted_mean,
        outer_nodes=15,
        hermite_nodes=11,
    )

    assert result.selective_p_value == pytest.approx(expected.p_value)


def test_randomized_transcript_llm_workflow_rejects_unknown_selected_feature():
    class BadSelector:
        def select(self, prompt, transcript):
            del prompt, transcript
            return SelectorResponse(
                selected_feature="not_in_transcript",
                selected_rank=1,
                response_text="{}",
            )

    with pytest.raises(ValueError, match="selected feature is not in feature_names"):
        run_randomized_transcript_llm_workflow(
            np.array([0.1, 0.2], dtype=np.float64),
            feature_names=("gene_a", "gene_b"),
            tau=0.5,
            rng=np.random.default_rng(1),
            selector=BadSelector(),
        )


def test_openai_responses_selector_parses_json_response():
    class FakeResponse:
        output_text = '{"selected_feature": "gene_b"}'

    class FakeResponses:
        def __init__(self):
            self.calls = []

        def create(self, **kwargs):
            self.calls.append(kwargs)
            return FakeResponse()

    class FakeClient:
        def __init__(self):
            self.responses = FakeResponses()

    client = FakeClient()
    transcript = build_randomized_transcript(
        np.array([0.2, 1.3, -0.1], dtype=np.float64),
        feature_names=("gene_a", "gene_b", "gene_c"),
        tau=0.5,
        rng=np.random.default_rng(12),
    )
    selector = OpenAIResponsesSelector(
        client=client,
        model="gpt-test",
        temperature=0.0,
        seed=123,
    )

    response = selector.select(render_hypothesis_prompt(transcript), transcript)

    assert response.selected_feature == "gene_b"
    assert response.selected_rank == next(
        entry.rank for entry in transcript.entries if entry.feature_name == "gene_b"
    )
    assert response.response_text == '{"selected_feature": "gene_b"}'
    call = client.responses.calls[0]
    assert call["model"] == "gpt-test"
    assert call["temperature"] == 0.0
    assert call["seed"] == 123
    assert call["input"][0]["role"] == "user"
    assert "RTC_PROMPT_V1" in call["input"][0]["content"]


def test_openai_responses_selector_applies_scoring_rule_with_rank_tie_break():
    class FakeResponse:
        output_text = """
        {
          "scores": [
            {"feature": "gene_a", "score": 90},
            {"feature": "gene_b", "score": 90},
            {"feature": "gene_c", "score": 15}
          ]
        }
        """

    class FakeResponses:
        def __init__(self):
            self.calls = []

        def create(self, **kwargs):
            self.calls.append(kwargs)
            return FakeResponse()

    class FakeClient:
        def __init__(self):
            self.responses = FakeResponses()

    transcript = RandomizedTranscript(
        prompt_id="rtc_prompt_v1",
        tau=0.5,
        feature_count=3,
        entries=(
            TranscriptEntry(feature_name="gene_b", transcript_score=2.0, rank=1),
            TranscriptEntry(feature_name="gene_a", transcript_score=1.9, rank=2),
            TranscriptEntry(feature_name="gene_c", transcript_score=0.1, rank=3),
        ),
    )
    client = FakeClient()
    selector = OpenAIResponsesSelector(
        client=client,
        model="gpt-test",
        temperature=0.0,
        selection_mode="scoring",
    )

    response = selector.select(
        render_hypothesis_prompt(transcript, prompt_mode="scoring"),
        transcript,
    )

    assert response.selected_feature == "gene_b"
    assert response.selected_rank == 1
    assert "scores" in response.response_text
    schema = client.responses.calls[0]["text"]["format"]["schema"]
    assert "scores" in schema["properties"]
    assert schema["required"] == ["scores"]


def test_openai_responses_selector_omits_seed_when_client_does_not_accept_it():
    class FakeResponse:
        output_text = '{"selected_feature": "gene_b"}'

    class FakeResponses:
        def __init__(self):
            self.call = None

        def create(self, *, model, input, temperature, text):
            self.call = {
                "model": model,
                "input": input,
                "temperature": temperature,
                "text": text,
            }
            return FakeResponse()

    class FakeClient:
        def __init__(self):
            self.responses = FakeResponses()

    client = FakeClient()
    transcript = build_randomized_transcript(
        np.array([0.2, 1.3, -0.1], dtype=np.float64),
        feature_names=("gene_a", "gene_b", "gene_c"),
        tau=0.5,
        rng=np.random.default_rng(12),
    )
    selector = OpenAIResponsesSelector(
        client=client,
        model="gpt-test",
        temperature=0.0,
        seed=123,
    )

    response = selector.select(render_hypothesis_prompt(transcript), transcript)

    assert response.selected_feature == "gene_b"
    assert client.responses.call["model"] == "gpt-test"
    assert "seed" not in client.responses.call


def test_estimate_selection_weight_reports_frequency_and_mc_error():
    statistics = np.array([0.0, 1.8, -0.4], dtype=np.float64)

    result = estimate_selection_weight(
        statistics,
        feature_names=("gene_a", "gene_b", "gene_c"),
        selected_feature="gene_b",
        tau=0.01,
        selector=LocalTranscriptSelector(),
        rng=np.random.default_rng(44),
        draws=12,
    )

    assert result.selected_feature == "gene_b"
    assert result.draws == 12
    assert result.selection_count == 12
    assert result.estimate == pytest.approx(1.0)
    assert result.mc_standard_error == pytest.approx(0.0)
    assert result.selection_frequencies == {"gene_b": 12}
    assert len(result.call_logs) == 12
    assert result.call_logs[0]["selected_feature"] == "gene_b"


def test_estimated_selection_weight_p_value_is_bounded_and_logged():
    statistics = np.array([0.1, 2.0, -0.5], dtype=np.float64)

    result = estimated_selection_weight_p_value(
        statistics,
        feature_names=("gene_a", "gene_b", "gene_c"),
        selected_feature="gene_b",
        tau=0.01,
        selector=LocalTranscriptSelector(),
        rng=np.random.default_rng(9),
        weight_draws=6,
        outer_nodes=7,
    )

    assert result.selected_feature == "gene_b"
    assert result.selected_index == 1
    assert 0.0 <= result.p_value <= 1.0
    assert result.denominator > 0.0
    assert result.numerator <= result.denominator
    assert len(result.node_estimates) == 7
    assert all(node.draws == 6 for node in result.node_estimates)


def test_bounded_selection_weight_p_value_reports_conservative_bounds():
    statistics = np.array([0.1, 1.8, -0.5], dtype=np.float64)

    result = bounded_selection_weight_p_value(
        statistics,
        feature_names=("gene_a", "gene_b", "gene_c"),
        selected_feature="gene_b",
        tau=0.5,
        selector=LocalTranscriptSelector(),
        rng=np.random.default_rng(11),
        weight_draws=12,
        outer_nodes=7,
        confidence_level=0.9,
        prompt_mode="freeform",
    )

    assert isinstance(result, BlackBoxBoundedSelectivePValueResult)
    assert result.selected_feature == "gene_b"
    assert result.selected_index == 1
    assert 0.0 <= result.p_lower <= result.p_value <= result.p_upper <= 1.0
    assert result.denominator_estimate > 0.0
    assert result.denominator_lower >= 0.0
    assert result.denominator_upper >= result.denominator_estimate
    assert len(result.node_estimates) == 7
    assert all(
        node.lower_bound <= node.estimate <= node.upper_bound
        for node in result.node_estimates
    )
    assert result.to_log_dict()["confidence_level"] == 0.9


def test_bounded_selection_weight_p_value_supports_per_node_draws():
    statistics = np.array([0.1, 1.8, -0.5], dtype=np.float64)

    result = bounded_selection_weight_p_value(
        statistics,
        feature_names=("gene_a", "gene_b", "gene_c"),
        selected_feature="gene_b",
        tau=0.5,
        selector=LocalTranscriptSelector(),
        rng=np.random.default_rng(12),
        weight_draws=3,
        node_weight_draws=(3, 4, 5, 6, 7),
        outer_nodes=5,
        confidence_level=0.9,
        prompt_mode="freeform",
    )

    assert [node.draws for node in result.node_estimates] == [3, 4, 5, 6, 7]

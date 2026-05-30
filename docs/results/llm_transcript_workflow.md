# Randomized Transcript LLM Workflow Demo

This is the first logged workflow layer for Randomized Transcript Carving.

The current demo does the following:

1. Starts from a fixed vector of feature-level test statistics.
2. Adds Gaussian transcript noise with scale `tau`.
3. Shows the selector only the randomized transcript scores and feature names.
4. Logs the frozen prompt, transcript entries, selector response, selected feature, naive p-value, and corrected selective p-value.
5. Computes the corrected p-value using the existing randomized-transcript quadrature code.

The demo intentionally uses `LocalTranscriptSelector` instead of an API-backed LLM. This keeps CI deterministic and verifies the workflow contract before adding paid model calls.

What this proves:

- The code now has a concrete protocol boundary between raw statistics, transcript-visible information, selector behavior, and selective inference.
- The transcript log is sufficient to audit what the selector was allowed to see.
- The selected feature is mapped back to the statistic vector before computing naive and selective p-values.

What this does not prove yet:

- It is not a powered free-form LLM selection experiment.
- It does not handle repeated LLM calls, top-k selections, or prompt/model variability yet.

## Selection-Weight Estimation

The workflow now includes an optional `OpenAIResponsesSelector` and empirical selection-weight estimator. The OpenAI selector does not add a required dependency; it accepts an injected client with a `client.responses.create(...)` method and reads `response.output_text`, matching the current Responses API pattern.

The estimator repeatedly rebuilds randomized transcripts from a fixed statistic vector, calls the selector, and reports:

- target selection count
- estimated selection probability
- Monte Carlo standard error
- selected-feature frequencies
- per-call transcript and response logs

The CLI can write these fields with:

```bash
/opt/homebrew/bin/python3.11 scripts/run_llm_transcript_demo.py \
  --statistics-csv path/to/statistics.csv \
  --estimate-selection-weight \
  --weight-draws 100 \
  --weight-outer-nodes 21
```

This also writes a plug-in selective p-value computed by evaluating empirical selection weights at quadrature nodes.

## Exact-Weight Protocol Guard

The primary RTC protocol treats the LLM as a constrained protocol executor: it must select the rank-1 feature in the randomized transcript. Under that rule, the exact randomized-transcript selection weight is available by quadrature, so the reported `selective_p_value` does not depend on repeated black-box LLM calls.

The workflow logs:

- `protocol_followed`
- `protocol_violation`
- selector-selected rank

The CLI can enforce this with `--require-rank-one`. If the selector chooses any transcript entry other than rank 1, the script exits with an error instead of treating the exact-weight p-value as valid.

## API-Backed Smoke Run

The CLI supports an API-backed selector with:

```bash
OPENAI_API_KEY=... /opt/homebrew/bin/python3.11 scripts/run_llm_transcript_demo.py \
  --selector openai \
  --model MODEL_NAME \
  --statistics-csv path/to/statistics.csv \
  --output-dir outputs/llm_transcript_demo_openai \
  --tau 0.5 \
  --seed 20260528 \
  --openai-seed 20260528 \
  --estimate-selection-weight \
  --weight-draws 10 \
  --weight-outer-nodes 7
```

The first network-backed smoke attempt reached the OpenAI API with `gpt-4.1-mini`, but the account returned `insufficient_quota`. After quota was fixed, the OpenAI-backed smoke run succeeded.

The guarded exact-weight smoke command selected `gene_b` at transcript rank 1, with:

- naive p-value: `0.013903447513498597`
- exact randomized-transcript selective p-value: `0.07831253626868236`
- `protocol_followed`: `true`
- `protocol_violation`: `null`

The OpenAI path is also covered by fake-SDK regression tests. Those tests verify model, prompt input, temperature, JSON structured-output config, and seed handling. The installed OpenAI SDK version used in the smoke environment was `2.38.0`; its `responses.create(...)` signature does not accept `seed`, so `OpenAIResponsesSelector` forwards `seed` only when the injected client supports that keyword.

## TCGA-Derived Panel Smoke

`scripts/prepare_llm_demo_panel.py` creates `feature,z` panels from a real expression matrix by:

1. selecting top-variable genes,
2. estimating a shrunk gene-gene correlation matrix,
3. planting an optional Gaussian-statistic signal,
4. drawing correlated z-statistics,
5. writing `llm_demo_panel_statistics.csv` and `llm_demo_panel_metadata.json`.

The first TCGA-derived OpenAI smoke used the full TCGA-BRCA matrix with `1106` samples, `p=10`, effect size `2.5`, shrinkage `0.2`, and signal gene `ENSG00000110484`.

The guarded exact-weight run selected `ENSG00000110484` at transcript rank 1:

- naive p-value: `0.03136236760967072`
- exact randomized-transcript selective p-value: `0.1302254019275747`
- `protocol_followed`: `true`
- `protocol_violation`: `null`

## Repeated TCGA Panel Experiment

`scripts/run_llm_tcga_panel_experiment.py` runs repeated panel draws and writes:

- `llm_tcga_panel_experiment_results.csv`
- `llm_tcga_panel_experiment_summary.csv`

Each result row records effect size, replicate, panel seed, selected feature, selected transcript rank, protocol-follow flag, naive p-value, exact selective p-value, rejection indicators, signal-selection flag, rank-1 feature, and transcript order.

The first local-selector sanity run used the full TCGA-BRCA matrix with `p=10`, `tau=0.5`, shrinkage `0.2`, and `100` reps per effect:

| effect_size | reps | protocol_follow_rate | naive_reject_rate | selective_reject_rate | signal_selection_rate |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.0 | 100 | 1.0 | 0.25 | 0.03 | 0.02 |
| 2.0 | 100 | 1.0 | 0.64 | 0.04 | 0.62 |
| 2.5 | 100 | 1.0 | 0.80 | 0.05 | 0.82 |
| 3.0 | 100 | 1.0 | 0.90 | 0.07 | 0.89 |

This is not yet a final power study, but it establishes the repeated-experiment table and reproduces the expected contrast: naive p-values after transcript selection are inflated under the null, while exact RTC p-values are near nominal in this local-selector run.

The correlated-panel workflow was then fixed to test each selected feature against its null mean, not against the planted alternative mean. After that fix, a `500`-rep local tau-grid was run with `p=10`, shrinkage `0.2`, and `tau in {0.25, 0.5, 1.0}`:

| effect_size | tau | reps | naive_reject_rate | exact_RTC_reject_rate | sample_split_reject_rate | signal_selection_rate |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.0 | 0.25 | 500 | 0.314 | 0.054 | 0.044 | 0.094 |
| 0.0 | 0.50 | 500 | 0.274 | 0.052 | 0.046 | 0.092 |
| 0.0 | 1.00 | 500 | 0.216 | 0.044 | 0.054 | 0.092 |
| 2.0 | 0.25 | 500 | 0.728 | 0.604 | 0.470 | 0.756 |
| 2.0 | 0.50 | 500 | 0.690 | 0.630 | 0.434 | 0.678 |
| 2.0 | 1.00 | 500 | 0.524 | 0.474 | 0.308 | 0.488 |
| 2.5 | 0.25 | 500 | 0.852 | 0.766 | 0.690 | 0.840 |
| 2.5 | 0.50 | 500 | 0.804 | 0.758 | 0.622 | 0.784 |
| 2.5 | 1.00 | 500 | 0.658 | 0.626 | 0.494 | 0.616 |
| 3.0 | 0.25 | 500 | 0.914 | 0.892 | 0.846 | 0.924 |
| 3.0 | 0.50 | 500 | 0.904 | 0.870 | 0.812 | 0.882 |
| 3.0 | 1.00 | 500 | 0.764 | 0.718 | 0.668 | 0.718 |

This was the first manuscript-relevant local table: naive selected p-values are anti-conservative under the null, exact RTC is near nominal, and exact RTC has higher power than the sample-splitting baseline across this TCGA-derived grid.

The larger local grid used `1000` reps, the same shrinkage/effect/tau settings, and both `p=10` and `p=20` panels:

| p | effect_size | tau | reps | naive_reject_rate | exact_RTC_reject_rate | sample_split_reject_rate | signal_selection_rate |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 0.0 | 0.25 | 1000 | 0.306 | 0.042 | 0.045 | 0.082 |
| 10 | 0.0 | 0.50 | 1000 | 0.264 | 0.042 | 0.047 | 0.087 |
| 10 | 0.0 | 1.00 | 1000 | 0.191 | 0.040 | 0.043 | 0.082 |
| 10 | 2.0 | 0.25 | 1000 | 0.709 | 0.560 | 0.500 | 0.724 |
| 10 | 2.0 | 0.50 | 1000 | 0.669 | 0.575 | 0.466 | 0.667 |
| 10 | 2.0 | 1.00 | 1000 | 0.497 | 0.449 | 0.362 | 0.475 |
| 10 | 2.5 | 0.25 | 1000 | 0.828 | 0.757 | 0.718 | 0.845 |
| 10 | 2.5 | 0.50 | 1000 | 0.785 | 0.759 | 0.645 | 0.799 |
| 10 | 2.5 | 1.00 | 1000 | 0.655 | 0.632 | 0.495 | 0.631 |
| 10 | 3.0 | 0.25 | 1000 | 0.929 | 0.888 | 0.840 | 0.912 |
| 10 | 3.0 | 0.50 | 1000 | 0.902 | 0.878 | 0.814 | 0.886 |
| 10 | 3.0 | 1.00 | 1000 | 0.775 | 0.733 | 0.734 | 0.723 |
| 20 | 0.0 | 0.25 | 1000 | 0.495 | 0.043 | 0.045 | 0.032 |
| 20 | 0.0 | 0.50 | 1000 | 0.401 | 0.040 | 0.044 | 0.043 |
| 20 | 0.0 | 1.00 | 1000 | 0.259 | 0.044 | 0.053 | 0.049 |
| 20 | 2.0 | 0.25 | 1000 | 0.747 | 0.449 | 0.422 | 0.593 |
| 20 | 2.0 | 0.50 | 1000 | 0.662 | 0.468 | 0.350 | 0.511 |
| 20 | 2.0 | 1.00 | 1000 | 0.494 | 0.353 | 0.269 | 0.349 |
| 20 | 2.5 | 0.25 | 1000 | 0.867 | 0.683 | 0.621 | 0.769 |
| 20 | 2.5 | 0.50 | 1000 | 0.819 | 0.682 | 0.572 | 0.702 |
| 20 | 2.5 | 1.00 | 1000 | 0.621 | 0.502 | 0.452 | 0.489 |
| 20 | 3.0 | 0.25 | 1000 | 0.945 | 0.857 | 0.813 | 0.895 |
| 20 | 3.0 | 0.50 | 1000 | 0.900 | 0.846 | 0.750 | 0.842 |
| 20 | 3.0 | 1.00 | 1000 | 0.729 | 0.652 | 0.572 | 0.629 |

The larger grid strengthens the empirical claims. Under the null, exact RTC remains close to nominal across both dimensions (`0.040-0.044` for `p=10`, `0.040-0.044` for `p=20`) while naive selected p-values are badly anti-conservative, especially for larger candidate panels. Power decreases when moving from `p=10` to `p=20`, as expected because selection is harder, but exact RTC remains competitive with or stronger than sample splitting across almost all non-null settings.

The corresponding manuscript figures can be regenerated from the summary CSV:

```bash
python scripts/plot_llm_tcga_panel_figures.py \
  --summary-csv outputs/llm_tcga_panel_experiment_local_tau_grid_reps500/llm_tcga_panel_experiment_summary.csv \
  --output-dir outputs/llm_tcga_panel_figures_reps500 \
  --formats png,pdf
```

For the larger grids:

```bash
python scripts/plot_llm_tcga_panel_figures.py \
  --summary-csv outputs/llm_tcga_panel_experiment_local_tau_grid_reps1000_p10/llm_tcga_panel_experiment_summary.csv \
  --output-dir outputs/llm_tcga_panel_figures_reps1000_p10 \
  --formats png,pdf

python scripts/plot_llm_tcga_panel_figures.py \
  --summary-csv outputs/llm_tcga_panel_experiment_local_tau_grid_reps1000_p20/llm_tcga_panel_experiment_summary.csv \
  --output-dir outputs/llm_tcga_panel_figures_reps1000_p20 \
  --formats png,pdf
```

This writes:

- `figure1_null_type1_by_tau`: null Type I error, comparing naive selected p-values, exact RTC, and sample splitting.
- `figure2_power_by_effect_and_tau`: rejection curves by planted effect size, faceted by transcript randomization scale.
- `figure3_signal_selection_by_tau`: planted-signal selection rates across transcript randomization scales.

A small OpenAI repeated smoke used `5` reps each at effects `0.0` and `2.5` (`10` API calls total). With the prompt explicitly instructing the model to choose the rank-1/highest-randomized-score feature, all `10/10` calls followed the rank-1 protocol. Because this run is tiny, its rejection rates are only a smoke-check, not an inferential result.

The follow-up OpenAI protocol audit used `25` reps each at effects `0.0` and `2.5` (`50` API calls total), `p=10`, `tau=0.5`, shrinkage `0.2`, `gpt-4.1-mini`, and temperature `0.0`. The goal was protocol compliance, not a powered inference study:

| effect_size | tau | reps | protocol_follow_rate | selected_rank_1_calls |
| ---: | ---: | ---: | ---: | ---: |
| 0.0 | 0.50 | 25 | 1.0 | 25 |
| 2.5 | 0.50 | 25 | 1.0 | 25 |

Across all `50` calls, the model selected transcript rank 1 every time, with `0` protocol violations.

The manuscript-facing table, figure, caption, and results-paragraph drafts are in
`docs/results/rtc_llm_manuscript_results.md`.

Next steps:

1. Move the manuscript-ready result language into the paper draft.
2. Decide whether to expand the OpenAI audit to `100` calls; the first `50` calls already support the protocol-follow claim.
3. Add a short limitations paragraph explaining that unconstrained black-box LLM selection requires weight estimation and is treated as an extension.

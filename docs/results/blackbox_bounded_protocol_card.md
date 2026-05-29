# Frozen Protocol Card: Black-Box Bounded RTC Replication

Created: 2026-05-29

This card freezes the confirmatory black-box bounded selection-weight protocol before
running the next OpenAI replication. The first targeted run was exploratory because the
middle-node allocation was chosen after seeing the 7-node pilot. Runs after this card
should be treated as confirmatory only if they follow the settings below.

## Objective

Test whether conservative black-box bounded selection weights continue to give a
selected-hypothesis upper p-value below `0.05` when the same frozen protocol is rerun
with a new random seed.

## Frozen Data And Selection Target

- Statistics CSV:
  `outputs/llm_demo_panel_tcga_smoke/llm_demo_panel_statistics.csv`
- Selected feature:
  `ENSG00000110484`
- Panel source:
  TCGA-BRCA expression-derived 10-feature panel
- Signal setting used to create the panel:
  effect size `2.5`, shrinkage `0.2`, seed `20260528`
- Observed naive p-value from the panel:
  `0.03136236760967072`

## Frozen Model And Prompt

- Selector:
  OpenAI Responses API selector
- Model:
  `gpt-4.1-mini`
- Temperature:
  `0.0`
- Prompt mode:
  `freeform`
- API seed:
  use the command-level seed only through the local random generator; the installed
  OpenAI SDK version does not forward a seed if the API method does not support it.

Prompt renderer:
`render_hypothesis_prompt(..., prompt_mode="freeform")`

Prompt text prefix:

```text
RTC_PROMPT_V1
You are selecting one scientific hypothesis from a randomized data transcript.
Select exactly one feature from the transcript and return JSON with selected_feature.
Use the transcript-visible evidence to choose the most promising feature. Return JSON only.
The transcript scores are randomized; raw test statistics are not shown.

Transcript:
```

Each transcript entry is rendered as:

```text
{rank}. feature={feature_name}; randomized_score={score:.6g}
```

## Frozen RTC And Weight-Bound Settings

- Transcript noise:
  `tau=0.5`
- Quadrature nodes:
  `7`
- Integration bound:
  `8.0`
- Weight interval method:
  Clopper-Pearson binomial intervals with Bonferroni correction across quadrature nodes
- Primary simultaneous confidence level:
  `0.90`
- Per-node call allocation:
  `100,100,100,500,100,100,100`
- Primary reported values:
  `p_lower`, plug-in `p_value`, and conservative `p_upper`
- Primary success criterion:
  conservative `p_upper < 0.05`

## Confirmatory Replication Command

Primary replication seed:
`20260602`

Output directory:
`outputs/llm_blackbox_bounded_pilot_tcga_nodes7_targeted500_seed20260602/`

```bash
OPENAI_API_KEY="$(security find-generic-password -a "$USER" -s openai-api-key -w)" \
/opt/homebrew/bin/python3.11 scripts/run_llm_transcript_demo.py \
  --selector openai \
  --model gpt-4.1-mini \
  --temperature 0.0 \
  --statistics-csv outputs/llm_demo_panel_tcga_smoke/llm_demo_panel_statistics.csv \
  --output-dir outputs/llm_blackbox_bounded_pilot_tcga_nodes7_targeted500_seed20260602 \
  --tau 0.5 \
  --seed 20260602 \
  --prompt-mode freeform \
  --bounded-selection-weight \
  --weight-draws 100 \
  --weight-outer-nodes 7 \
  --weight-node-draws 100,100,100,500,100,100,100 \
  --weight-confidence-level 0.9
```

## Planned Sensitivity Analyses

These are not primary success criteria for the new-seed replication, but should be
reported before the black-box bounded result is promoted to the main theorem.

1. Confidence-level sensitivity:
   recompute bounds at `0.80`, `0.90`, `0.95`, and possibly `0.99`.
2. Quadrature sensitivity:
   compare the frozen 7-node rule to a finer 11-node or 15-node rule with enough calls
   near decisive middle nodes.
3. Weight perturbation sensitivity:
   perturb estimated weights by about `+/-5%`, `+/-10%`, and `+/-20%` and report the
   induced p-value range.
4. API stability audit:
   repeat under the frozen model/prompt/version and document any protocol or parsing
   anomalies.

## Interpretation Rule

If the new-seed replication also gives `p_upper < 0.05`, conservative black-box bounded
RTC becomes a serious candidate for a prominent second theorem or the main LLM theorem.
If it does not, keep exact rank-1 RTC as the main theorem and present black-box bounded
RTC as a promising but still sensitivity-dependent extension.

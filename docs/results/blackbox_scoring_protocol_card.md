# Frozen Protocol Card: Structured Free-Form Scoring Selector

Created: 2026-05-30

This card defines the next black-box LLM protocol before any API calls are run under
it. It was created after the pure freeform pick-one protocol showed middle-node
instability in the bounded selection-weight analysis.

## Objective

Preserve a free-form LLM judgment while making the selection event more stable and
auditable. The LLM scores every transcript-visible feature, and a frozen deterministic
rule maps those scores to the selected hypothesis.

## Selection Rule

For each randomized transcript:

1. The LLM returns JSON with a `scores` array.
2. Each transcript feature must appear exactly once.
3. Each score must be numeric and between `0` and `100`.
4. The selected feature is the feature with the highest score.
5. Ties are broken by transcript rank, with lower rank winning.

The LLM is therefore still a black-box evaluator, but the final mapping from evaluation
to selected hypothesis is fixed before inference.

## Prompt Mode

Use:

```bash
--prompt-mode scoring
```

Prompt prefix:

```text
RTC_PROMPT_V1
You are selecting one scientific hypothesis from a randomized data transcript.
Score every transcript feature from 0 to 100 using only transcript-visible evidence.
Return JSON only with scores: an array of objects containing feature and score.
Do not directly choose the final hypothesis; the frozen protocol selects the highest score and breaks ties by transcript rank.
The transcript scores are randomized; raw test statistics are not shown.

Transcript:
```

Each transcript entry is rendered as:

```text
{rank}. feature={feature_name}; randomized_score={score:.6g}
```

## JSON Schema

The OpenAI selector requests structured output named `rtc_scored_hypotheses`:

```json
{
  "scores": [
    {"feature": "ENSG...", "score": 82}
  ]
}
```

The parser rejects missing features, duplicate features, unknown features, non-finite
scores, and scores outside `[0, 100]`.

## Planned Pilot

Use the same TCGA panel as the pure freeform bounded-weight pilot:

- Statistics CSV:
  `outputs/llm_demo_panel_tcga_smoke/llm_demo_panel_statistics.csv`
- Model:
  `gpt-4.1-mini`
- Temperature:
  `0.0`
- Transcript noise:
  `tau=0.5`
- Quadrature:
  `7` nodes, integration bound `8.0`
- Primary interval:
  90% simultaneous Clopper-Pearson/Bonferroni

Start with a small pilot before spending on the full targeted run:

```bash
OPENAI_API_KEY="$(security find-generic-password -a "$USER" -s openai-api-key -w)" \
/opt/homebrew/bin/python3.11 scripts/run_llm_transcript_demo.py \
  --selector openai \
  --model gpt-4.1-mini \
  --temperature 0.0 \
  --statistics-csv outputs/llm_demo_panel_tcga_smoke/llm_demo_panel_statistics.csv \
  --output-dir outputs/llm_blackbox_scoring_pilot_tcga_nodes7_draws30 \
  --tau 0.5 \
  --seed 20260603 \
  --prompt-mode scoring \
  --bounded-selection-weight \
  --weight-draws 30 \
  --weight-outer-nodes 7 \
  --weight-confidence-level 0.9
```

## Interpretation Rule

This protocol is not the exact rank-1 RTC theorem. It is a structured black-box
extension. Validity still comes from estimating or bounding the selection weights for
the frozen scoring selector. The scoring rule should be treated as more than a pilot
only if the middle-node selection probability is more stable than in the pure freeform
pick-one protocol.

## Pilot Result

The small 7-node, 30-call/node scoring pilot was run locally with seed `20260603` and
wrote:

```bash
outputs/llm_blackbox_scoring_pilot_tcga_nodes7_draws30/llm_transcript_demo_result.json
```

Summary:

| prompt mode | calls/node | middle selected | middle estimate | point p-value | p_lower | p_upper |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| scoring | 30 | 3/30 | 0.100 | 0.0448 | 0.0127 | 0.2625 |

For comparison, the earlier pure freeform 30-call/node pilot had middle-node selection
`5/30 = 0.167` and `p_upper = 0.1023`.

This pilot does not show an obvious stability improvement from scoring. The middle-node
estimate is between the two pure-freeform larger runs (`0.088` and `0.128`), and the
conservative upper bound is wide because 30 calls/node leaves the middle-node lower
confidence bound near zero. The scoring protocol remains conceptually cleaner than
pick-one freeform, but the first pilot does not justify a large targeted scoring run by
itself.

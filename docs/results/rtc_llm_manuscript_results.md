# Manuscript Results Package: RTC LLM Workflow

This note converts the 1000-rep RTC/LLM experiments into manuscript-facing figure and
table language. The raw run summaries are documented in `llm_transcript_workflow.md`.

## Core Claim

The empirical section should support three claims:

1. Naive p-values after constrained LLM-assisted transcript selection are
   anti-conservative.
2. Exact RTC p-values recover nominal null calibration after selection.
3. Exact RTC retains substantially more power than sample splitting in most non-null
   settings, while a constrained LLM can execute the rank-1 transcript protocol.

## Recommended Main Figures

### Figure 1: Null Calibration

Source:

```bash
outputs/llm_tcga_panel_figures_reps1000_p10/figure1_null_type1_by_tau.{png,pdf}
outputs/llm_tcga_panel_figures_reps1000_p20/figure1_null_type1_by_tau.{png,pdf}
```

Caption draft:

> Empirical Type I error after transcript-based hypothesis selection in TCGA-derived
> correlated panels. Each point uses 1000 null replicates. Naive selected p-values are
> anti-conservative, with rejection rates ranging from 0.191 to 0.306 for \(p=10\) and
> 0.259 to 0.495 for \(p=20\). Exact RTC p-values remain close to the nominal 0.05
> level across transcript noise scales, with rejection rates between 0.040 and 0.044.
> Sample splitting is also calibrated but gives up information for selection.

### Figure 2: Power Curves

Source:

```bash
outputs/llm_tcga_panel_figures_reps1000_p10/figure2_power_by_effect_and_tau.{png,pdf}
outputs/llm_tcga_panel_figures_reps1000_p20/figure2_power_by_effect_and_tau.{png,pdf}
```

Caption draft:

> Empirical rejection rates under planted alternatives. Exact RTC conditions on the
> randomized transcript selection event and reuses the full statistic for inference,
> while sample splitting uses an independent inference draw after selection. For
> \(p=10\), exact RTC has higher power than sample splitting in nearly all settings,
> for example 0.575 versus 0.466 at effect 2.0 and \(\tau=0.5\), and 0.759 versus
> 0.645 at effect 2.5 and \(\tau=0.5\). For \(p=20\), selection is harder, but exact
> RTC remains competitive and typically stronger than sample splitting.

### Figure 3: Signal Selection

Source:

```bash
outputs/llm_tcga_panel_figures_reps1000_p10/figure3_signal_selection_by_tau.{png,pdf}
outputs/llm_tcga_panel_figures_reps1000_p20/figure3_signal_selection_by_tau.{png,pdf}
```

Caption draft:

> Selection frequency for the planted signal. Signal selection increases with effect
> size and decreases as transcript randomization becomes larger. The \(p=20\) panel is
> more difficult than \(p=10\), as expected, because the planted feature competes
> against more null features.

## Recommended Tables

### Table 1: Null Calibration

Use this as the main calibration table.

| p | tau | naive | exact RTC | sample split |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 0.25 | 0.306 | 0.042 | 0.045 |
| 10 | 0.50 | 0.264 | 0.042 | 0.047 |
| 10 | 1.00 | 0.191 | 0.040 | 0.043 |
| 20 | 0.25 | 0.495 | 0.043 | 0.045 |
| 20 | 0.50 | 0.401 | 0.040 | 0.044 |
| 20 | 1.00 | 0.259 | 0.044 | 0.053 |

Table note:

> Empirical rejection rate at nominal \(\alpha=0.05\) under the global null. Each row
> uses 1000 replicates.

### Table 2: Representative Power

Use the full power curves in Figure 2 and a compact table in the text.

| p | effect | tau | exact RTC | sample split |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 2.0 | 0.50 | 0.575 | 0.466 |
| 10 | 2.5 | 0.50 | 0.759 | 0.645 |
| 10 | 3.0 | 0.50 | 0.878 | 0.814 |
| 20 | 2.0 | 0.50 | 0.468 | 0.350 |
| 20 | 2.5 | 0.50 | 0.682 | 0.572 |
| 20 | 3.0 | 0.50 | 0.846 | 0.750 |

Table note:

> Empirical rejection rates at \(\alpha=0.05\), using 1000 replicates per setting.
> The table reports the middle transcript noise setting \(\tau=0.5\); the figure gives
> the full \(\tau\in\{0.25,0.5,1.0\}\) grid.

### Table 3: OpenAI Protocol-Follow Audit

| model | temperature | p | tau | calls | rank-1 selections | violations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| gpt-4.1-mini | 0.0 | 10 | 0.50 | 50 | 50 | 0 |

Table note:

> The audit tests whether the API-backed LLM follows the constrained rank-1 transcript
> protocol. It is not intended as a powered inference experiment.

## Results Paragraph Draft

In TCGA-derived correlated panels, naive p-values after transcript-based feature
selection were severely anti-conservative. Under the null, naive rejection rates ranged
from 0.191 to 0.306 for \(p=10\) and from 0.259 to 0.495 for \(p=20\), far above the
nominal 0.05 level. In contrast, exact RTC p-values were calibrated across all tested
transcript noise scales, with null rejection rates between 0.040 and 0.044 for both
candidate-panel sizes. Sample splitting was also calibrated, but exact RTC generally
achieved higher power because it conditions on the randomized transcript rather than
discarding information. At \(\tau=0.5\), exact RTC improved power over sample splitting
from 0.466 to 0.575 at effect 2.0 for \(p=10\), from 0.645 to 0.759 at effect 2.5 for
\(p=10\), and from 0.572 to 0.682 at effect 2.5 for \(p=20\). Finally, in a 50-call
OpenAI audit, `gpt-4.1-mini` followed the rank-1 transcript protocol in every call,
supporting the use of the API-backed model as a constrained protocol executor.

## Manuscript Framing

The manuscript should be scoped as:

> Randomized Transcript Carving for valid p-values after constrained LLM-assisted
> hypothesis selection under a randomized transcript protocol.

The main comparison is naive selected p-values versus sample splitting versus exact
RTC. The main text should not present black-box LLM weight estimation as solved or as
the central theorem. The strongest framing is:

- Core method: exact RTC under a pre-specified rank-1 randomized transcript protocol.
- LLM role: protocol executor that receives only randomized transcript information.
- Audit role: verify that the chosen model/prompt follows the rank-1 instruction.
- Extension: unconstrained black-box LLM selection may be handled if selection weights
  are known, sharply bounded, or estimated with additional uncertainty accounted for.

The first conservative black-box bounded-weight pilot is documented in
`blackbox_bounded_weight_pilot.md`. In that pilot, the conservative upper p-value bound
tightened from `0.8676` with `10` calls per node to `0.0652` with `100` calls per node
on a coarse 7-node quadrature grid. A targeted allocation with `500` calls at the
decisive middle node and `100` calls at the other nodes reduced the conservative upper
bound to `0.0477`, but the frozen new-seed replication under the same allocation gave
`p_upper=0.0730`. This supports keeping black-box bounded selection-weight inference as
a serious but unresolved extension/sensitivity analysis for now, while exact rank-1 RTC
remains the main theorem. Offline sensitivity analysis of the saved node counts gives
the same conclusion: the exploratory run stays below `0.05` through the `95%`
confidence setting, but the frozen replication remains above `0.05` even at `80%`,
driven by a lower middle-node selection estimate.

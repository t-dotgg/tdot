# Black-Box Bounded-Weight Pilot

This note records the first conservative black-box LLM selection-weight pilot. The goal
was not to produce a final manuscript p-value, but to test whether conservative
selection-weight intervals plus p-value bounds are computationally and statistically
usable.

## Method

The pilot used the TCGA-derived panel from:

```bash
outputs/llm_demo_panel_tcga_smoke/llm_demo_panel_statistics.csv
```

The OpenAI selector used:

- model: `gpt-4.1-mini`
- temperature: `0.0`
- prompt mode: `freeform`
- transcript noise: `tau=0.5`
- selected feature: `ENSG00000110484`
- selected transcript rank: `1`

For each quadrature node \(v_m\), the code repeatedly rebuilt the randomized transcript
with the selected coordinate set to \(v_m\), called the frozen LLM selector, and
estimated

\[
w_m = P(\widehat j=j\mid V_j=v_m,C_j=c).
\]

The implementation then formed simultaneous Clopper-Pearson intervals with Bonferroni
correction across nodes:

\[
w_m \in [L_m,U_m],
\]

and computed the conservative bound

\[
p_{\max}
=
\frac{\sum_{m:v_m\ge v_{obs}} a_m U_m}
{\sum_{m:v_m\ge v_{obs}} a_m U_m+\sum_{m:v_m<v_{obs}} a_m L_m}.
\]

## Pilot Runs

All runs used `7` quadrature nodes and `90%` simultaneous weight-interval confidence.
The grid is intentionally coarse, so these should be read as feasibility checks rather
than final inference.

| calls per node | total node calls | point p-value | p_lower | p_upper |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 70 | 0.0449 | 0.0054 | 0.8676 |
| 30 | 210 | 0.0274 | 0.0100 | 0.1023 |
| 100 | 700 | 0.0325 | 0.0179 | 0.0652 |

The `100` call-per-node run used the following node counts:

| node value | selected count | calls | estimate | lower | upper |
| ---: | ---: | ---: | ---: | ---: | ---: |
| -7.593 | 0 | 100 | 0.00 | 0.000 | 0.048 |
| -5.932 | 0 | 100 | 0.00 | 0.000 | 0.048 |
| -3.247 | 0 | 100 | 0.00 | 0.000 | 0.048 |
| 0.000 | 14 | 100 | 0.14 | 0.067 | 0.246 |
| 3.247 | 100 | 100 | 1.00 | 0.952 | 1.000 |
| 5.932 | 100 | 100 | 1.00 | 0.952 | 1.000 |
| 7.593 | 100 | 100 | 1.00 | 0.952 | 1.000 |

## Interpretation

The bounded black-box approach is viable but not yet manuscript-ready from this pilot.
The conservative bound tightened from `0.8676` to `0.0652` as calls per node increased
from `10` to `100`, showing that the interval method behaves as intended. However,
`p_upper` did not cross `0.05` in the 7-node, 90% pilot.

The next black-box run should either:

1. increase calls per node further,
2. use a finer quadrature grid with enough calls at the decisive middle nodes, or
3. use an adaptive allocation that spends more calls where the weight interval affects
   \(p_{\max}\) most.

The exact rank-1 RTC result remains the clean main theorem while this black-box bounded
extension is being developed.

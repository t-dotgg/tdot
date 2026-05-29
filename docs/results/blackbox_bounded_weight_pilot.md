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
- freeform selector: not forced to report the rank-1 feature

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
| targeted 100/500 | 1100 | 0.0354 | 0.0257 | 0.0477 |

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

The targeted run used `100` calls at each non-middle node and `500` calls at the
middle node, because the previous run showed that the middle node controlled the
conservative upper p-value bound:

| node value | selected count | calls | estimate | lower | upper |
| ---: | ---: | ---: | ---: | ---: | ---: |
| -7.593 | 0 | 100 | 0.000 | 0.000 | 0.048 |
| -5.932 | 0 | 100 | 0.000 | 0.000 | 0.048 |
| -3.247 | 0 | 100 | 0.000 | 0.000 | 0.048 |
| 0.000 | 64 | 500 | 0.128 | 0.094 | 0.169 |
| 3.247 | 100 | 100 | 1.000 | 0.952 | 1.000 |
| 5.932 | 100 | 100 | 1.000 | 0.952 | 1.000 |
| 7.593 | 100 | 100 | 1.000 | 0.952 | 1.000 |

## Interpretation

The bounded black-box approach is now more than a feasibility check. The conservative
bound tightened from `0.8676` to `0.0652` as calls per node increased from `10` to
`100`, showing that the interval method behaves as intended. The targeted run then
spent additional calls at the decisive middle node and reduced `p_upper` to `0.0477`,
below the nominal `0.05` threshold.

This does not by itself make the black-box result final. It is still based on one
TCGA-derived panel, one seed, a coarse 7-node quadrature rule, and one frozen
model/prompt setting. But it is strong enough to justify treating conservative
black-box bounded selection weights as a serious candidate for the main LLM theorem
or as a prominent second theorem.

The next black-box run should:

1. replicate the targeted allocation with a new seed,
2. test a finer quadrature grid with enough calls at the decisive middle nodes, and
3. use an adaptive allocation that spends more calls where the weight interval affects
   \(p_{\max}\) most.

The exact rank-1 RTC result remains the cleanest theorem. The conservative black-box
bounded result is the strongest upgrade path if the targeted result replicates.

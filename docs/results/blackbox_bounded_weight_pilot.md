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
| frozen replication 100/500 | 1100 | 0.0507 | 0.0348 | 0.0730 |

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

Before running the new-seed replication, the protocol was frozen in
`blackbox_bounded_protocol_card.md`. The frozen replication used the same targeted
allocation with seed `20260602`:

| node value | selected count | calls | estimate | lower | upper |
| ---: | ---: | ---: | ---: | ---: | ---: |
| -7.593 | 0 | 100 | 0.000 | 0.000 | 0.048 |
| -5.932 | 0 | 100 | 0.000 | 0.000 | 0.048 |
| -3.247 | 0 | 100 | 0.000 | 0.000 | 0.048 |
| 0.000 | 44 | 500 | 0.088 | 0.060 | 0.124 |
| 3.247 | 100 | 100 | 1.000 | 0.952 | 1.000 |
| 5.932 | 100 | 100 | 1.000 | 0.952 | 1.000 |
| 7.593 | 100 | 100 | 1.000 | 0.952 | 1.000 |

## Offline Sensitivity Analysis

The saved node counts can be reanalyzed without new API calls:

```bash
/opt/homebrew/bin/python3.11 scripts/analyze_blackbox_bounded_sensitivity.py \
  --statistics-csv outputs/llm_demo_panel_tcga_smoke/llm_demo_panel_statistics.csv \
  --result-json outputs/llm_blackbox_bounded_pilot_tcga_nodes7_targeted500/llm_transcript_demo_result.json \
  --result-json outputs/llm_blackbox_bounded_pilot_tcga_nodes7_targeted500_seed20260602/llm_transcript_demo_result.json \
  --output-csv outputs/llm_blackbox_bounded_sensitivity/sensitivity.csv \
  --confidence-levels 0.8,0.9,0.95,0.99 \
  --perturbations 0.05,0.1,0.2
```

Confidence-level sensitivity:

| run | confidence | point p-value | p_lower | p_upper | middle estimate |
| --- | ---: | ---: | ---: | ---: | ---: |
| exploratory targeted | 0.80 | 0.0354 | 0.0266 | 0.0461 | 0.128 |
| exploratory targeted | 0.90 | 0.0354 | 0.0257 | 0.0477 | 0.128 |
| exploratory targeted | 0.95 | 0.0354 | 0.0250 | 0.0492 | 0.128 |
| exploratory targeted | 0.99 | 0.0354 | 0.0234 | 0.0524 | 0.128 |
| frozen replication | 0.80 | 0.0507 | 0.0362 | 0.0701 | 0.088 |
| frozen replication | 0.90 | 0.0507 | 0.0348 | 0.0730 | 0.088 |
| frozen replication | 0.95 | 0.0507 | 0.0336 | 0.0757 | 0.088 |
| frozen replication | 0.99 | 0.0507 | 0.0312 | 0.0819 | 0.088 |

Relative perturbation sensitivity around the point-estimated weights:

| run | perturbation | point p-value | p_lower | p_upper | middle estimate |
| --- | ---: | ---: | ---: | ---: | ---: |
| exploratory targeted | 0.05 | 0.0354 | 0.0321 | 0.0372 | 0.128 |
| exploratory targeted | 0.10 | 0.0354 | 0.0291 | 0.0392 | 0.128 |
| exploratory targeted | 0.20 | 0.0354 | 0.0239 | 0.0438 | 0.128 |
| frozen replication | 0.05 | 0.0507 | 0.0461 | 0.0532 | 0.088 |
| frozen replication | 0.10 | 0.0507 | 0.0418 | 0.0560 | 0.088 |
| frozen replication | 0.20 | 0.0507 | 0.0344 | 0.0625 | 0.088 |

## Interpretation

The bounded black-box approach is more than a feasibility check, but it is not yet
stable enough to replace the exact rank-1 theorem. The conservative bound tightened
from `0.8676` to `0.0652` as calls per node increased from `10` to `100`, showing that
the interval method behaves as intended. The first targeted run then spent additional
calls at the decisive middle node and reduced `p_upper` to `0.0477`, below the nominal
`0.05` threshold.

However, the frozen new-seed replication did not confirm the crossing: the middle-node
selection rate dropped from `64/500` to `44/500`, and the conservative upper bound rose
to `0.0730`. This means the current black-box bounded result should remain an
extension/sensitivity analysis rather than the main theorem. The result is still
scientifically useful because it identifies the exact bottleneck: the freeform LLM's
selection probability at the central quadrature node is too variable and close to the
threshold. The offline sensitivity analysis reinforces this: confidence-level changes
do not rescue the frozen replication, and the point-estimate perturbation analysis
shows that even modest weight shifts keep the replication near or above `0.05`.

The next black-box run should:

1. avoid a large scoring run unless the protocol is revised or a stronger pilot is
   pre-specified,
2. test a finer quadrature grid with enough calls at the decisive middle nodes,
3. pool or formally plan additional independent calls only under a new frozen protocol,
4. consider additional scoring/ranking constraints only if they are frozen before API
   calls, and
5. use an adaptive allocation that spends more calls where the weight interval affects
   \(p_{\max}\) most.

The exact rank-1 RTC result remains the cleanest main theorem. The conservative
black-box bounded result remains the strongest extension path, but it needs either
stronger stability evidence or a sharper protocol before it can be treated as a
manuscript-level secondary theorem.

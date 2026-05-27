# Repeated Randomized Transcripts Design

## Purpose

This design formalizes option 3: repeated randomized transcripts.

The idea is to show an AI-assisted selector several randomized views of the same candidate evidence, collect the hypotheses it repeatedly favors, and then perform inference after accounting for the whole aggregation rule.

This is a useful extension because real AI-assisted workflows are rarely one-shot. An analyst may rerun prompts, regenerate plots, perturb summaries, ask follow-up questions, or compare several AI-proposed hypotheses before deciding which result to report.

## Relationship To Option 2

Option 2 studies one randomized transcript:

\[
R_j = Z_j + \eta_j.
\]

The selector sees one randomized vector \(R\), chooses \(\widehat j\), and inference conditions on that one selection event.

Option 3 studies many randomized transcripts:

\[
R_j^{(m)} = Z_j + \eta_j^{(m)},\qquad m=1,\ldots,M.
\]

The selector can make a proposal from each transcript. The final hypothesis is chosen by aggregating those proposals.

This is more realistic, but also harder. Repeating randomized transcripts can improve stability and power, but it can also create additional selection bias. The inference method must account for the entire repeated-selection-and-aggregation procedure.

## Core Question

Can repeated randomized AI-facing transcripts produce a more stable or more powerful selected hypothesis while preserving valid post-selection inference?

The working target is:

\[
\Pr_{H_{\widehat j}}\{p_{\mathrm{agg}} \le \alpha \mid \widehat j\} \le \alpha,
\]

where \(\widehat j\) is the final hypothesis selected after aggregating multiple randomized transcript proposals.

## Initial Statistical Model

Use the same Gaussian statistic abstraction as option 2.

For candidate hypotheses \(j = 1,\ldots,p\),

\[
Z_j \sim N(\mu_j, 1).
\]

Under the global null, all \(\mu_j = 0\). Under sparse alternatives, one or a few \(\mu_j\) are positive.

For each transcript replicate \(m = 1,\ldots,M\), generate independent transcript noise:

\[
\eta_j^{(m)} \sim N(0,\tau^2),
\]

and construct:

\[
R_j^{(m)} = Z_j + \eta_j^{(m)}.
\]

The proxy selector chooses one hypothesis from each transcript:

\[
\widehat j_m = \arg\max_j R_j^{(m)}.
\]

The aggregation rule counts selections:

\[
C_j = \sum_{m=1}^M \mathbf{1}\{\widehat j_m = j\},
\]

and chooses:

\[
\widehat j = \arg\max_j C_j.
\]

Ties will be broken by a fixed deterministic rule, such as the smallest feature index, so the selection event is exactly reproducible.

## Proposed Inference Method

The naive repeated-transcript method would choose the most frequently selected hypothesis and then report the ordinary p-value for \(Z_{\widehat j}\). This is invalid because the final hypothesis was selected using repeated randomized evidence from the same underlying statistics.

The corrected method computes a conditional Monte Carlo p-value under the null for the selected hypothesis:

1. Observe the original statistic vector \(Z\).
2. Generate \(M\) randomized transcripts.
3. Select transcript-level winners \(\widehat j_1,\ldots,\widehat j_M\).
4. Aggregate counts and choose final hypothesis \(\widehat j\).
5. Under the selected null, resample candidate statistics and transcript noises.
6. Keep Monte Carlo draws that reproduce the same final selected hypothesis under the same aggregation rule.
7. Compare the observed selected statistic \(Z_{\widehat j}\) to the accepted conditional null draws.

This is a repeated-transcript analog of option 2. The difference is that the conditioning event is no longer a single max event. It is the event that the aggregation rule returns the same final selected hypothesis.

## Methods To Compare

The repeated-transcript experiment will compare:

1. `naive`: select the largest unrandomized statistic and report the ordinary p-value.
2. `sample_split`: select on one independent sample and test on a held-out sample.
3. `randomized_transcript`: option 2, one randomized transcript with selective correction.
4. `repeated_randomized_transcripts`: option 3, aggregate across \(M\) randomized transcripts and correct using conditional Monte Carlo.

Primary metrics:

1. Empirical Type I error under the global null.
2. Power under sparse alternatives.
3. Stability of selected hypotheses across transcript replicates.
4. Sensitivity to candidate count \(p\).
5. Sensitivity to randomization level \(\tau\).
6. Sensitivity to number of transcripts \(M\).
7. Monte Carlo confidence intervals for all rejection-rate estimates.

## Expected Result

The plausible best-case result is:

1. `naive` is anti-conservative.
2. `sample_split` is valid but lower power.
3. `randomized_transcript` is valid and may recover some power.
4. `repeated_randomized_transcripts` is valid and may improve stability or power relative to the one-transcript method.

This is not guaranteed. Repeated transcripts may make the selection event more complicated and reduce conditional Monte Carlo efficiency. The first simulations should therefore treat the result as a research question, not an assumed improvement.

## Theorem Target

The theorem target is conditional validity for an aggregation-based selected hypothesis.

Informal claim:

Given independent Gaussian statistics \(Z_j\), independent transcript noises \(\eta_j^{(m)}\), and a fixed deterministic aggregation rule \(G\), a p-value computed from the conditional null distribution of \(Z_{\widehat j}\) given \(G(R^{(1)},\ldots,R^{(M)}) = \widehat j\) is valid for the selected null hypothesis.

The proof follows the selective-inference template:

1. Define the full randomized transcript array.
2. Define the deterministic aggregation map \(G\).
3. Condition on the event \(G = \widehat j\).
4. Use the conditional null law of \(Z_{\widehat j}\).
5. Show the resulting conditional tail probability is uniform or super-uniform under the selected null.

This theorem is conceptually straightforward but computationally harder than option 2 because the conditioning event is more complex.

## Implementation Scope

This should be implemented only after the one-transcript randomized method is working, unless we intentionally build it as a parallel exploratory branch.

Expected additions:

1. A repeated-transcript selector that generates \(M\) noisy transcript replicates.
2. A deterministic aggregation rule based on plurality selection counts.
3. A conditional Monte Carlo p-value routine for aggregate selection.
4. Simulation experiments varying \(M\), \(\tau\), \(p\), and effect size.
5. Tests for deterministic fixed-seed behavior, tie handling, invalid parameter checks, and small null-calibration smoke tests.
6. Output tables comparing Type I error, power, and selection stability.

The first version should keep the selector simple. More realistic LLM-like behavior can be added after the aggregation validity problem is understood.

## Risks

The main risk is computational. Conditional Monte Carlo can become inefficient if the selected aggregation event is rare.

The second risk is that repeated transcripts may increase selection strength faster than the correction can recover power.

The third risk is presentational. If option 3 is introduced too early, it can distract from the cleaner one-transcript theorem. For that reason, option 3 is best framed as a secondary extension until option 2 has empirical support.

## Publication Value

Option 3 is valuable because it better matches interactive AI-assisted analysis. Analysts often ask an AI system to regenerate, revise, or compare several exploratory outputs before choosing a final hypothesis.

The strongest publication framing would be:

> Repeated randomized transcripts can stabilize AI-assisted hypothesis generation, but valid inference requires conditioning on the full aggregation procedure.

This could become a strong extension if it improves stability or power without losing Type I error control. It is less clean as the first main contribution because the theorem and simulations are more complex than the one-transcript version.

## Success Criteria

This milestone succeeds if it produces:

1. A reproducible repeated-transcript simulation.
2. Empirical Type I error near the nominal level after conditional correction.
3. Power and stability comparisons against option 2 and sample splitting.
4. A clear picture of when repeated transcripts help or hurt.
5. A theorem sketch for aggregation-conditioned validity.
6. A decision on whether option 3 should become a paper extension, appendix result, or future-work section.

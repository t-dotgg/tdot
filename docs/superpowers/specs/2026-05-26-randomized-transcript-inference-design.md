# Randomized Transcript Inference Design

## Purpose

The next contribution studies whether an AI-assisted selector can see randomized information from the data while still allowing valid post-selection inference.

The baseline sample-split protocol is valid because the final test uses untouched holdout data. Its weakness is power: only part of the sample is used for final inference. Randomized transcript inference aims to improve this tradeoff by letting selection use a deliberately randomized transcript and then correcting inference using the known randomization mechanism.

## Core Question

Can we construct p-values that remain valid after a hypothesis is selected from randomized data summaries?

The working target is:

\[
\Pr_{H_{\widehat j}}\{p_{\mathrm{rt}} \le \alpha \mid \widehat j\} \le \alpha,
\]

where \(\widehat j\) is the hypothesis selected after observing a randomized transcript and \(p_{\mathrm{rt}}\) is the randomized-transcript selective p-value.

## Initial Statistical Model

The first version uses a Gaussian test-statistic model rather than a full LLM workflow.

For candidate hypotheses \(j = 1,\ldots,p\), let

\[
Z_j \sim N(\mu_j, 1)
\]

be a standardized association statistic. Under the global null, all \(\mu_j = 0\). Under sparse alternatives, one or a small number of \(\mu_j\) are positive.

The transcript shown to the selector is randomized:

\[
R_j = Z_j + \eta_j,\qquad \eta_j \sim N(0, \tau^2),
\]

with independent randomization noise. The selector observes \(R = (R_1,\ldots,R_p)\) and selects

\[
\widehat j = \arg\max_j R_j.
\]

This is a mathematical proxy for an LLM-assisted analyst seeing noisy correlations, noisy z-statistics, or noisy ranked summaries and then proposing the most interesting hypothesis.

## Proposed Inference Method

For the selected feature \(\widehat j\), the naive method would report the ordinary one-sided p-value from \(Z_{\widehat j}\). This is invalid because \(\widehat j\) was selected using data-dependent information.

The randomized-transcript method conditions on the selection event

\[
R_{\widehat j} \ge R_k \quad \text{for all } k \ne \widehat j.
\]

Because the randomization distribution is known, the selective law of the selected statistic can be characterized or approximated. The implementation will start with a Monte Carlo conditional p-value:

1. Fit the null distribution for the selected hypothesis.
2. Resample candidate statistics and transcript noise under the null.
3. Keep draws that reproduce the same selected index.
4. Compare the observed selected statistic to the accepted null draws.

This gives a simulation-based selective p-value for the first version. If this works, the paper can later replace or supplement it with an analytic truncated-Gaussian derivation.

## Methods To Compare

The randomized transcript experiment will compare:

1. `naive`: select using the unrandomized statistic and report the ordinary selected p-value.
2. `sample_split`: select on one independent sample and test on a held-out sample.
3. `randomized_transcript`: select using \(R_j = Z_j + \eta_j\), then compute a selective p-value using the known transcript randomization.

Primary metrics:

1. Empirical Type I error under the global null.
2. Power under sparse alternatives.
3. Sensitivity to candidate count \(p\).
4. Sensitivity to randomization level \(\tau\).
5. Monte Carlo confidence intervals for all rejection-rate estimates.

## Expected Result

The desired result is:

1. `naive` has inflated Type I error after selection.
2. `sample_split` controls Type I error but has lower power.
3. `randomized_transcript` controls Type I error and recovers some power relative to sample splitting for at least some \(\tau\) values.

The project should treat outcome 3 as empirical, not assumed. If randomized transcript inference controls Type I error but does not improve power, that is still useful because it identifies a limitation. If it improves power while preserving validity, it becomes the strongest candidate for the paper's main methodological contribution.

## Theorem Target

The first theorem target is conditional validity for the Gaussian randomized-selection model.

Informal claim:

Given independent Gaussian test statistics \(Z_j\) and independent Gaussian transcript noise \(\eta_j\), a p-value computed from the conditional null law of \(Z_{\widehat j}\) given the randomized selection event is valid for the selected null hypothesis.

The proof will follow the selective-inference template:

1. Define the selection event induced by the randomized transcript.
2. Condition on that event.
3. Use the conditional null distribution of the selected statistic.
4. Show the resulting tail probability is uniform or super-uniform under the selected null.

## Implementation Scope

The first implementation should add a small, testable simulation layer without changing the existing baseline simulation.

Expected additions:

1. A module for Gaussian statistic simulations.
2. A randomized-transcript selector.
3. A Monte Carlo selective p-value routine.
4. Experiment code comparing `naive`, `sample_split`, and `randomized_transcript`.
5. Tests that verify deterministic behavior under fixed seeds, valid input checks, and approximate null calibration on small simulations.
6. A script that writes tables and figures to ignored `outputs/` paths.

The current Pearson-correlation data simulation remains useful for the baseline. The randomized-transcript contribution starts with the Gaussian statistic abstraction because it gives a cleaner theorem and faster simulation.

## Non-Goals For This Milestone

This milestone will not call an actual LLM.

This milestone will not model the internal reasoning of an LLM.

This milestone will not claim a full solution for arbitrary adaptive scientific workflows.

This milestone will not replace the baseline sample-splitting theorem. It extends the project beyond that baseline.

## Publication Value

This direction is stronger than a noisy-transcript holdout protocol because it is not just sample splitting with extra noise. It directly uses the known randomization mechanism to correct post-selection inference.

It is also cleaner than repeated randomized transcripts because the first theorem can focus on a single selection event. Repeated transcript aggregation may be useful later, but it introduces additional dependence and multiple-testing issues before the central selective-inference result is established.

If successful, this contribution can support a paper claim of the form:

> Randomized AI-facing transcripts can permit valid selected-hypothesis inference while improving the power tradeoff relative to pure holdout inference.

That is the main statistical reason to pursue option 2 first.

## Success Criteria

This milestone succeeds if it produces:

1. A reproducible randomized-transcript simulation.
2. Type I error estimates showing whether the method is calibrated near the nominal level.
3. Power comparisons against sample splitting.
4. Monte Carlo confidence intervals for rejection rates.
5. A written theorem sketch that can be developed into a manuscript section.
6. A clear decision on whether randomized transcript inference is strong enough to become the second major contribution.

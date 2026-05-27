# Valid Inference After LLM-Assisted Hypothesis Generation

## Purpose

This project studies statistical inference after an AI system helps choose the hypothesis to test. The first paper version is simulation-first and theory-first: show that naive p-values fail after LLM-guided hypothesis generation, then give a black-box protocol that restores valid inference without modeling the internals of the LLM.

The intended contribution is not that LLMs can generate hypotheses. That is already an active research area. The contribution is a statistical framework for deciding when p-values, confidence intervals, or false-discovery guarantees remain valid after an LLM has participated in exploratory analysis.

## Core Claim

LLM-assisted hypothesis generation should be treated as a post-selection inference problem. If an LLM sees data-derived summaries, plots, code output, regression tables, or earlier p-values before proposing a hypothesis, then the selected hypothesis is data-dependent. Ordinary p-values computed after that selection are generally anti-conservative.

The project aims to prove and demonstrate:

1. Naive inference after LLM-guided exploration can have Type I error far above the nominal level.
2. A black-box validity protocol can control Type I error even when the LLM is stochastic, interactive, and not mathematically modeled.
3. More powerful variants may be possible through randomized transcripts or sequential error-control methods.

## Mathematical Setup

Let \(X_1,\ldots,X_n \sim P\) be the observed data. An LLM-assisted analyst receives a transcript

\[
T = \{s_1, r_1, s_2, r_2, \ldots\},
\]

where the \(s_i\) are prompts or requests and the \(r_i\) are data-derived outputs such as summaries, plots, correlations, fitted models, or previous p-values.

The LLM-assisted analyst is represented as a randomized black-box selector:

\[
\widehat{H} = A(T, U),
\]

where \(A\) is the AI-assisted workflow, \(U\) is algorithmic randomness, and \(\widehat{H}\) is the selected hypothesis. The key inferential problem is that \(\widehat{H}\) depends on the data through \(T\).

The target guarantee for the first paper is selective Type I error control:

\[
\Pr_{H_{\widehat{H}}}(p_{\widehat{H}} \le \alpha \mid \widehat{H}) \le \alpha.
\]

For sequential variants, the target becomes false discovery rate control over the stream of LLM-proposed hypotheses.

## Baseline Theorem

The first theorem uses sample splitting.

Split the data into an exploration sample \(D_E\) and an inference sample \(D_I\). The LLM-assisted analyst only sees transcripts computed from \(D_E\). It selects \(\widehat{H}\). The final p-value is computed using only \(D_I\).

Because \(D_I\) is independent of the selection transcript, the final p-value is valid conditional on the selected hypothesis, assuming the test itself is valid for a fixed hypothesis:

\[
\Pr_{H_{\widehat{H}}}(p_{\widehat{H}} \le \alpha \mid \widehat{H}) \le \alpha.
\]

This baseline is intentionally simple. It establishes a rigorous foundation for arbitrary black-box LLM selectors, including selectors that are stochastic, prompt-sensitive, or proprietary.

## Main Research Push

The baseline is valid but may be statistically inefficient. A paper that only says "use held-out data" is unlikely to be strong enough for a top statistics journal. The main research push is therefore to improve power while preserving validity.

The first extension to investigate is randomized transcript inference. Instead of showing the LLM exact summaries from the full dataset, the protocol shows randomized summaries, such as noisy correlations, noisy test statistics, or sample-split summaries with known randomization. The inference procedure then accounts for the transcript mechanism when testing the selected hypothesis.

The fallback extension is online FDR control for a stream of LLM-generated hypotheses. In this version, the LLM proposes hypotheses sequentially, and each hypothesis is tested under an online error-control rule. This is less focused on confidence intervals but more natural for agentic AI workflows.

## Simulation Design

The first simulation uses synthetic null data:

\[
X_{ij} \sim N(0,1),
\]

for observations \(i=1,\ldots,n\) and candidate features \(j=1,\ldots,p\). Under the global null, every tested association should be null. A selector chooses the most interesting hypothesis after seeing data summaries.

The initial selector can be a deterministic proxy for LLM behavior: choose the feature with the smallest exploratory p-value, largest absolute correlation, or most favorable regression coefficient. Later simulations can replace this with an actual LLM that receives a natural-language transcript.

Methods to compare:

1. Naive p-value after selection.
2. Bonferroni correction over all candidate hypotheses.
3. Sample-split holdout p-value.
4. Randomized transcript method, if the extension is mathematically tractable.
5. Online FDR method, if the sequential extension is chosen.

Primary metrics:

1. Empirical Type I error at nominal \(\alpha = 0.05\).
2. Power under sparse alternatives.
3. Effect of number of candidate hypotheses \(p\).
4. Effect of sample size \(n\).
5. Effect of transcript detail or noise level.
6. Effect of exploration/inference split ratio.

The key expected result is that naive p-values become increasingly anti-conservative as the selector sees more candidate hypotheses or richer summaries, while the corrected protocols preserve nominal error.

## Paper Structure

The intended first manuscript has this structure:

1. Introduction: AI-assisted scientific workflows create a post-selection inference problem.
2. Related work: selective inference, adaptive data analysis, reusable holdout methods, online FDR, and LLM-based scientific hypothesis generation.
3. Formal setup: LLM-assisted analyst as a randomized black-box selector.
4. Failure result or demonstration: naive p-values are invalid after selection.
5. Validity theorem: sample-split black-box inference controls Type I error.
6. Extension: randomized transcript inference or online FDR.
7. Simulations: quantify Type I error inflation and power tradeoffs.
8. Optional applied demonstration: a scientific dataset showing the same failure mode in a realistic workflow.

## Literature Positioning

The project builds on established post-selection and adaptive-inference foundations, including:

- Berk et al., "Valid post-selection inference", Annals of Statistics, 2013.
- Lee et al., "Exact post-selection inference, with application to the lasso", Annals of Statistics, 2016.
- Dwork et al., adaptive data analysis and reusable holdout work, including the 2015 Science paper.
- Recent black-box selective inference and p-value-based selective inference work.
- Online FDR methods such as LORD and SAFFRON.

The AI-side literature includes recent LLM scientific discovery and hypothesis-generation systems, but those papers generally evaluate usefulness, novelty, or downstream task performance rather than the validity of p-values after AI-guided hypothesis generation.

The paper should be framed as a bridge between these literatures: AI systems may help generate hypotheses, but statistical validity must account for the selection process.

## Publication Targets

The target venue depends on the final strength of the theory.

If the work contains only the sample-splitting theorem plus simulations, the likely targets are AISTATS, UAI, or a statistical methods/computing journal.

If randomized transcript inference works and improves power beyond simple splitting with a clean guarantee, the targets become JASA Theory and Methods, JRSS-B, Biometrika, or AISTATS.

If the final theorem is general, elegant, and useful beyond LLMs, Annals of Statistics becomes a stretch target.

## Scope Boundaries

This first version does not attempt to model the internal reasoning of an LLM. The LLM is treated as a black-box randomized selector.

This first version does not require a full AI agent implementation. A proxy selector is acceptable for the initial theorem and simulations. A real LLM workflow can be added after the statistical foundation is working.

This first version does not claim to solve all adaptive scientific discovery. It focuses on valid inference for hypotheses selected after AI-assisted exploratory analysis.

## Success Criteria

The first research milestone is successful if it produces:

1. A precise formal problem statement.
2. A proof of valid Type I error control for the black-box sample-split protocol.
3. Simulation code showing naive p-value inflation after selection.
4. Simulation code showing corrected inference preserves nominal error.
5. A decision on whether randomized transcript inference or online FDR is the stronger second contribution.

The project becomes a credible paper if the second contribution improves power or practicality beyond pure sample splitting while retaining a provable guarantee.

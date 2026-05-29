# Baseline Theorem: Holdout Validity After Black-Box Selection

## Setup

Let \(D = (D_E, D_I)\), where \(D_E\) is an exploration sample and \(D_I\) is an independent inference sample. A selection procedure observes a transcript \(T_E\) computed only from \(D_E\), then selects a hypothesis

\[
\widehat{H} = A(T_E, U),
\]

where \(A\) may be stochastic and \(U\) denotes algorithmic randomness independent of \(D_I\).

For any fixed hypothesis \(h\), suppose the inference-sample test returns a p-value \(p_h(D_I)\) satisfying

\[
\Pr_h\{p_h(D_I) \le \alpha\} \le \alpha
\]

for every \(\alpha \in [0,1]\).

## Claim

The selected-hypothesis p-value

\[
p_{\widehat{H}}(D_I)
\]

is valid conditional on the selected hypothesis:

\[
\Pr_{\widehat{H}}\{p_{\widehat{H}}(D_I) \le \alpha \mid \widehat{H}\} \le \alpha.
\]

## Proof

Condition on the event \(\widehat{H}=h\). Because \(\widehat{H}\) is measurable with respect to the exploration transcript and the selector randomness, and because \(D_I\) is independent of both \(D_E\) and \(U\), the inference sample remains independent of the selection event. Therefore, conditional on \(\widehat{H}=h\), the random variable \(p_h(D_I)\) has the same null validity guarantee as it would have had if \(h\) were fixed before seeing any data:

\[
\Pr_h\{p_h(D_I) \le \alpha \mid \widehat{H}=h\}
= \Pr_h\{p_h(D_I) \le \alpha\}
\le \alpha.
\]

Since this holds for every selected hypothesis \(h\), it also holds for \(\widehat{H}\).

## Interpretation

This theorem treats the hypothesis generator as a black-box selector. The conclusion requires that selection only uses the exploration sample and that final inference uses an independent inference sample.

The cost is statistical inefficiency: only part of the data is used for final inference. Randomized transcripts and related data-carving methods aim to recover some of that lost power while accounting for selection.

# Repeated Randomized Transcripts Conditional Validity

## Setup

Let \(Z = (Z_1,\ldots,Z_p)\) be independent Gaussian test statistics. For each transcript replicate \(m=1,\ldots,M\), generate

\[
R_j^{(m)} = Z_j + \eta_j^{(m)},\qquad \eta_j^{(m)} \sim N(0,\tau^2).
\]

Each transcript selects

\[
\widehat j_m = \arg\max_j R_j^{(m)}.
\]

A deterministic aggregation rule \(G\) returns the final selected hypothesis by plurality vote over \(\widehat j_1,\ldots,\widehat j_M\), with ties broken by the smallest index.

## Conditional Null Law

For a selected coordinate \(j\), condition on \(Z_{-j}=z_{-j}\) and on the event \(G(R^{(1)},\ldots,R^{(M)})=j\).

For a candidate selected statistic value \(t\), define the aggregation selection probability

\[
w_j(t; z_{-j}) =
\Pr_\eta\{G(R^{(1)},\ldots,R^{(M)})=j \mid Z_j=t, Z_{-j}=z_{-j}\}.
\]

Under \(H_j:\mu_j=0\), the conditional density of \(Z_j\) is proportional to

\[
\phi(t)w_j(t;z_{-j}).
\]

The repeated-transcript selective p-value is the conditional upper-tail probability of the observed selected statistic under this law.

## Monte Carlo Approximation

The implementation draws \(T\sim N(0,1)\), inserts \(T\) into coordinate \(j\), keeps the observed \(z_{-j}\), generates all \(M\) randomized transcript replicates, and accepts the draw only when the plurality aggregation rule returns the same selected coordinate \(j\).

The reported p-value is the accepted-draw tail fraction with a one-count finite-sample correction.

## Validity Claim

If this conditional law is computed exactly, the resulting p-value is uniform under the selected null conditional on \(Z_{-j}=z_{-j}\) and the aggregate selection event. The Monte Carlo implementation approximates this target.

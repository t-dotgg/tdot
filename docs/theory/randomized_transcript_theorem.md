# Randomized Transcript Conditional Validity

## Setup

Let \(Z = (Z_1,\ldots,Z_p)\) be independent Gaussian test statistics. To test the selected hypothesis \(H_j: \mu_j = 0\), condition on the observed non-selected statistics \(Z_{-j}=z_{-j}\).

The AI-facing transcript is randomized:

\[
R_k = Z_k + \eta_k,\qquad \eta_k \sim N(0,\tau^2),
\]

with transcript noise independent of \(Z\). The randomized selector chooses

\[
\widehat j = \arg\max_k R_k.
\]

## Conditional Null Law

For a candidate value \(t\) of the selected statistic, define

\[
w_j(t; z_{-j}) =
\Pr_\eta\{t+\eta_j \ge z_k+\eta_k\ \text{for all } k\ne j\}.
\]

Under \(H_j\), conditional on \(Z_{-j}=z_{-j}\) and \(\widehat j=j\), the density of \(Z_j\) is proportional to

\[
\phi(t) w_j(t; z_{-j}),
\]

where \(\phi\) is the standard normal density.

The one-sided selective p-value is therefore

\[
p_{\mathrm{rt}}
= \Pr\{T \ge Z_j^{\mathrm{obs}} \mid Z_{-j}=z_{-j},\widehat j=j,H_j\}.
\]

## Monte Carlo Approximation

The simulation estimates this conditional tail probability by repeatedly drawing:

\[
T \sim N(0,1),\qquad \eta \sim N(0,\tau^2 I_p),
\]

inserting \(T\) into coordinate \(j\), keeping the observed \(z_{-j}\), and accepting only draws where the same coordinate \(j\) is selected by the randomized transcript.

The reported p-value is the accepted-draw tail fraction with a one-count finite-sample correction:

\[
\widehat p
= \frac{1 + \sum_b \mathbf{1}\{T_b \ge Z_j^{\mathrm{obs}}\}}
{1 + B_{\mathrm{acc}}}.
\]

## Validity Claim

If the conditional distribution is computed exactly, \(p_{\mathrm{rt}}\) is uniform under \(H_j\) conditional on \(Z_{-j}=z_{-j}\) and \(\widehat j=j\). Therefore it is valid for the selected null hypothesis:

\[
\Pr_{H_{\widehat j}}\{p_{\mathrm{rt}}\le \alpha \mid \widehat j\} \le \alpha.
\]

The implemented Monte Carlo p-value approximates this target. Simulation reports should include enough accepted conditional draws to make Monte Carlo error small relative to the rejection-rate confidence intervals.

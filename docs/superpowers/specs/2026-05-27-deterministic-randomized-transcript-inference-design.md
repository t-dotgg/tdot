# Deterministic Randomized Transcript Inference Design

## Purpose

This design replaces Monte Carlo selective p-value computation for both option 2 and option 3.

The existing implementations use rejection-style conditional Monte Carlo: draw null candidate statistics, redraw transcript noise, keep draws that reproduce the selected hypothesis, and estimate the selected tail probability from accepted draws. That is statistically reasonable but slow, especially for repeated transcripts.

The new target is deterministic selective inference:

1. Option 2B: one randomized transcript with deterministic quadrature.
2. Option 3B: repeated randomized transcripts with deterministic quadrature plus dynamic programming.

Simulation repetitions will still be random because they generate synthetic data and transcript randomization. The p-value calculation inside each repetition will not use Monte Carlo.

## Statistical Setup

Let

\[
Z=(Z_1,\ldots,Z_p)
\]

be independent Gaussian test statistics. For a selected hypothesis \(j\), inference is conditional on the observed non-selected statistics \(Z_{-j}=z_{-j}\). Under the selected null \(H_j:\mu_j=0\), the selected statistic satisfies \(Z_j\sim N(0,1)\) before conditioning on selection.

The corrected p-value has the form

\[
p_j =
\frac{\int_{z_j^{obs}}^\infty \phi(t)w_j(t;z_{-j})\,dt}
{\int_{-\infty}^{\infty} \phi(t)w_j(t;z_{-j})\,dt},
\]

where \(\phi\) is the standard normal density and \(w_j(t;z_{-j})\) is the probability that the randomized selection rule would select \(j\) if \(Z_j=t\) and \(Z_{-j}=z_{-j}\).

This integrates out transcript noise deterministically instead of estimating the same quantity with Monte Carlo rejection sampling.

## Option 2B: Single Transcript Quadrature

For a single randomized transcript,

\[
R_k = Z_k + \eta_k,\qquad \eta_k\sim N(0,\tau^2).
\]

The selector returns

\[
\widehat j = \arg\max_k R_k.
\]

For a candidate selected statistic value \(t\), define the statistic vector

\[
x_j=t,\qquad x_k=z_k \text{ for } k\ne j.
\]

The single-transcript selection probability is

\[
w_j(t;z_{-j}) =
\Pr_\eta\{x_j+\eta_j \ge x_k+\eta_k\ \forall k\ne j\}.
\]

This can be computed deterministically by one-dimensional quadrature over \(\eta_j\):

\[
w_j(t;z_{-j}) =
\int \frac{1}{\tau}\phi(u/\tau)
\prod_{k\ne j}
\Phi\left(\frac{x_j+u-x_k}{\tau}\right)\,du.
\]

The selective p-value is then computed by deterministic quadrature over \(t\).

## Option 3B: Repeated Transcript Quadrature And Dynamic Programming

For repeated randomized transcripts,

\[
R_k^{(m)} = Z_k + \eta_k^{(m)},\qquad m=1,\ldots,M.
\]

Each transcript has a winner:

\[
\widehat j_m = \arg\max_k R_k^{(m)}.
\]

The final selected hypothesis is the plurality winner across transcript winners, with ties broken by the smallest feature index.

For a candidate value \(t\), first compute the one-transcript winner probability vector

\[
\pi(t) = (\pi_1(t),\ldots,\pi_p(t)),
\]

where \(\pi_k(t)\) is the deterministic quadrature probability that one transcript selects \(k\) given \(Z_j=t\) and \(Z_{-j}=z_{-j}\).

Because transcript replicates are independent, the transcript winner counts follow

\[
C(t) \sim \mathrm{Multinomial}(M,\pi(t)).
\]

The repeated-transcript selection probability is

\[
w_j(t;z_{-j}) =
\Pr\{G(C(t))=j\},
\]

where \(G\) is the plurality aggregation rule with deterministic tie-breaking.

This probability will be computed exactly by dynamic programming over capped multinomial counts:

1. Sum over possible selected-coordinate counts \(C_j=c\).
2. Conditional on \(C_j=c\), distribute the remaining \(M-c\) votes across competitors.
3. Apply caps:
   - competitors with index \(k<j\) must have count \(<c\),
   - competitors with index \(k>j\) must have count \(\le c\).
4. Use a coefficient dynamic program to compute the capped multinomial probability.

Then use the same deterministic quadrature over \(t\) to compute the selective p-value.

## Methods To Add

The code should add deterministic methods without relying on accepted Monte Carlo draws:

1. `randomized_transcript_quadrature`: option 2B.
2. `repeated_transcript_quadrature`: option 3B.

The older Monte Carlo methods may remain temporarily for comparison, but the new simulations should use deterministic p-values as the main corrected methods.

## Methods To Compare

New deterministic experiments should compare:

1. `naive`
2. `sample_split`
3. `randomized_transcript_quadrature`
4. `repeated_transcript_quadrature`
5. optionally old Monte Carlo methods as diagnostic baselines

Primary metrics:

1. Type I error under the global null.
2. Power under sparse alternatives.
3. Runtime per p-value.
4. Quadrature error estimates.
5. Sensitivity to \(p\), \(\tau\), and \(M\).

## Expected Advantages

Compared with the current Monte Carlo approach, deterministic 2B/3B should:

1. remove acceptance-rate tuning,
2. remove Monte Carlo noise from individual p-values,
3. run faster for paper-grade simulations,
4. produce cleaner theorem statements,
5. make option 3 feasible at larger repetition counts.

## Risks

The main numerical risk is quadrature stability when \(p\) is large or \(\tau\) is very small. The product of many normal CDF values may underflow, so implementation should use log-probabilities when needed.

The main computational risk is option 3B. Computing all single-transcript winner probabilities for every quadrature point costs more than option 2B, and the dynamic program must be efficient for \(p=50\) and \(M\in\{3,5\}\).

The main statistical risk is that integrating out randomization may produce a less conservative and more powerful p-value than conditioning on realized noise, but numerical approximation must be accurate enough to preserve calibration.

## Success Criteria

This milestone succeeds if it produces:

1. deterministic p-values for option 2B and option 3B,
2. tests for quadrature probability bounds and plurality dynamic programming,
3. simulation tables showing Type I error near nominal for 2B and 3B,
4. power comparisons against sample splitting and the previous Monte Carlo methods,
5. theorem notes replacing the Monte Carlo approximation language with deterministic quadrature language,
6. a clear recommendation on whether 2B/3B should become the main paper method.

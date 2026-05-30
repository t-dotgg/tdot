# Main Theorem: Randomized Transcript Carving for Constrained LLM-Assisted Selection

## Goal

This note separates the manuscript's core Randomized Transcript Carving (RTC) theorem
from broader black-box LLM extensions. The core manuscript claim is:

> If constrained LLM-assisted hypothesis selection is conducted under a pre-specified
> randomized transcript protocol and the accepted output is the transcript rank-1
> feature, then the exact randomized-transcript selection weight is known and the
> selected-hypothesis p-value is valid.

The broader extension is:

> If an LLM-assisted analyst only sees a randomized transcript of the data, then
> p-values for LLM-selected hypotheses can be made valid by conditioning on the
> transcript-induced selection event, provided the selection weights are known.

The exact rank-1 protocol is the main paper route because it does not require
estimating opaque language-model behavior. The LLM acts as a protocol executor: it is
shown a randomized transcript and instructed to return the rank-1 feature. If the model
does not follow that instruction, the implementation flags a protocol violation rather
than reporting the exact-weight p-value as valid.

The black-box theorem remains useful as an extension or sensitivity analysis. It treats
the LLM, prompts, code output, plots, and analyst choices as one possibly randomized
selector. It does not require modeling the internal language model, but it does require
the selection weight \(w_j(v;c)\) to be known, sharply bounded, or otherwise
represented with uncertainty accounted for. The current black-box pilots do not solve
this problem for free-form selection; they document feasibility and instability.

## Setup

Let \(Z\) denote the vector of statistics computed from the data. The candidate null
hypotheses are

\[
H_j,\qquad j=1,\ldots,p.
\]

For each hypothesis \(H_j\), let \(V_j = v_j(Z)\) be the scalar statistic used to test
\(H_j\), and let \(C_j = c_j(Z)\) be the statistic we condition on to remove nuisance
parameters. Assume that under \(H_j\), the conditional null law

\[
V_j \mid C_j=c
\]

has known continuous density

\[
f_{j,0}(v \mid c).
\]

The LLM-assisted analyst does not observe unrestricted raw data. Instead, the analyst
observes a randomized transcript

\[
\mathcal T = \mathcal T(Z, \xi),
\]

where \(\xi\) is transcript randomization independent of the data. The transcript may
include noisy summaries, randomized plots, code output, previous p-values, prompt
history, and LLM responses. It may be generated interactively, as long as the full
interaction protocol is fixed before final inference.

The final selected hypothesis is

\[
\widehat j = A(\mathcal T, U),
\]

where \(A\) is an arbitrary black-box analyst/LLM selection rule and \(U\) is any
additional algorithmic randomness independent of \(Z\) conditional on the transcript
protocol.

For a candidate value \(v\) of the selected statistic and a fixed conditioning value
\(c\), define

\[
w_j(v;c)
=
\Pr_{\xi,U}\{\widehat j=j \mid V_j=v, C_j=c\}.
\]

This is the probability, over transcript and selector randomness only, that the
LLM-assisted workflow selects hypothesis \(j\) when the test statistic is set to \(v\)
and the conditioning statistic is held fixed at \(c\).

## Core Rank-1 RTC Protocol

In the main implementation, the transcript contains noisy transcript scores

\[
R_k = Z_k + \eta_k,\qquad \eta_k\sim N(0,\tau^2),
\]

shown in ranked order. The prompt instructs the LLM to select the rank-1 entry, i.e.,
the entry with the largest randomized transcript score. Under protocol compliance,

\[
\widehat j = \arg\max_k R_k.
\]

For a candidate selected-coordinate value \(v\), fixed conditioning statistic \(c\),
and observed non-selected coordinates \(z_{-j}\), the exact selection weight is the
randomized-transcript argmax probability

\[
w_j^{\mathrm{rank1}}(v;c)
=
\Pr_\eta\{v+\eta_j \ge z_k+\eta_k\ \text{for all } k\ne j\}.
\]

This weight depends only on the transcript randomization distribution and the fixed
protocol. It is computed by deterministic quadrature in the current experiments. The
OpenAI audit is therefore not used to estimate \(w_j\); it is used to document that the
model followed the constrained transcript protocol in API-backed runs.

## Selective P-Value

For a one-sided alternative where larger \(V_j\) is more significant, define

\[
p_j^{\mathrm{sel}}
=
\frac{
  \int_{V_j^{obs}}^\infty f_{j,0}(v \mid C_j^{obs}) w_j(v; C_j^{obs})\,dv
}{
  \int_{-\infty}^{\infty} f_{j,0}(v \mid C_j^{obs}) w_j(v; C_j^{obs})\,dv
}.
\]

The denominator is the probability that the randomized transcript workflow would have
selected \(j\), conditional on \(C_j=C_j^{obs}\), under the null law for \(H_j\).

## Theorem

All statements below are understood in the regular conditional sense when \(C_j\) is
continuous.

Assume:

1. The randomized transcript protocol is fixed before final inference.
2. The analyst/LLM selection rule only uses the randomized transcript \(\mathcal T\)
   and independent algorithmic randomness \(U\).
3. For each selected \(j\), the conditional null density \(f_{j,0}(v \mid c)\) is
   correctly specified.
4. The selection weight \(w_j(v;c)\) is correctly computed or represented exactly.
5. The denominator in \(p_j^{\mathrm{sel}}\) is positive.

Then, for every fixed \(j\) such that \(H_j\) is true,

\[
\Pr_{H_j}\left\{
  p_j^{\mathrm{sel}} \le \alpha
  \mid C_j=C_j^{obs}, \widehat j=j
\right\}
\le \alpha
\qquad \text{for all } \alpha \in [0,1].
\]

If the conditional null law is continuous, then the p-value is exactly uniform:

\[
p_j^{\mathrm{sel}}
\mid
\{C_j=C_j^{obs}, \widehat j=j, H_j\}
\sim \mathrm{Unif}(0,1).
\]

Consequently, if \(\mathcal J_0\) is the set of true null hypotheses, the
selected-hypothesis p-value controls selective Type I error:

\[
\Pr\left\{
  p_{\widehat j}^{\mathrm{sel}} \le \alpha,\ \widehat j \in \mathcal J_0
\right\}
\le
\alpha\,\Pr\{\widehat j\in\mathcal J_0\}.
\]

Equivalently, when \(\Pr\{\widehat j\in\mathcal J_0\}>0\),

\[
\Pr\left\{
  p_{\widehat j}^{\mathrm{sel}} \le \alpha
  \mid \widehat j \in \mathcal J_0
\right\}
\le \alpha,
\]

so the reported selected p-value is valid conditional on the selected hypothesis being
a true null.

## Core Corollary: Exact RTC With Rank-1 LLM Execution

Under the rank-1 RTC protocol, assume:

1. The randomized transcript distribution is fixed before final inference.
2. The transcript shown to the LLM contains only transcript-visible feature labels and
   randomized scores.
3. The LLM returns the rank-1 feature in the logged transcript.
4. The selected-coordinate conditional null density is correctly specified.
5. The exact randomized-transcript weight \(w_j^{\mathrm{rank1}}(v;c)\) is used in the
   selective p-value formula.

Then the selected-hypothesis p-value is valid under the selected null. This is the
theorem that should be emphasized in the manuscript. The model's internal probability
of choosing a feature is not part of the inferential target, because the accepted
protocol event is rank-1 execution. Non-rank-1 model outputs are protocol failures and
should be logged, audited, and excluded or rerun under a pre-specified failure policy.

## Black-Box LLM Weight Extension

If the LLM is allowed to make unconstrained choices from the transcript, the same
conditional validity result applies with the general selection weight \(w_j(v;c)\).
However, this weight is now a property of the full prompt/model/transcript workflow. It
must be computed, represented, or estimated with uncertainty accounted for. A Monte
Carlo estimate can support a sensitivity analysis, but it introduces an additional
simulation-error layer and should not be presented as the core exact-weight theorem.

## Conservative Bounded-Weight Extension

For black-box LLM selection, suppose the selective p-value integral is evaluated on
quadrature nodes \(v_m\) with positive integration weights \(a_m\). Let \(T\) be the
set of tail nodes with \(v_m \ge V_j^{obs}\). The exact discretized selective p-value
has the form

\[
p =
\frac{\sum_{m\in T} a_m w_m}
{\sum_m a_m w_m},
\qquad
w_m = w_j(v_m;c).
\]

If repeated calls to the frozen LLM protocol give simultaneous confidence intervals

\[
w_m \in [L_m,U_m]\qquad\text{for all nodes }m
\]

with probability at least \(1-\alpha_w\), then a conservative upper bound is

\[
p_{\max}
=
\frac{\sum_{m\in T} a_m U_m}
{\sum_{m\in T} a_m U_m + \sum_{m\notin T} a_m L_m}.
\]

Similarly, a lower bound is

\[
p_{\min}
=
\frac{\sum_{m\in T} a_m L_m}
{\sum_{m\in T} a_m L_m + \sum_{m\notin T} a_m U_m}.
\]

On the event that all weight intervals cover their true weights,

\[
p_{\min} \le p \le p_{\max}.
\]

Thus \(p_{\max}\) is the reported conservative black-box selective p-value bound. In
the implementation, the node-wise intervals are Clopper-Pearson binomial intervals with
Bonferroni correction across quadrature nodes. This extension is a route toward
defensible free-form LLM selection, but it is not the main theorem and it is not solved
by the current pilots. Its power depends on the tightness of the weight intervals, the
number of quadrature nodes, and the number of LLM calls per node.

## Proof

Fix a candidate hypothesis \(j\) and condition on \(C_j=c\). Under \(H_j\), the
conditional density of \(V_j\) is \(f_{j,0}(v\mid c)\).

The event \(\widehat j=j\) depends on \(V_j\) through the randomized transcript and the
black-box selection rule. For a fixed candidate value \(v\), the probability of this
selection event is exactly

\[
w_j(v;c)
=
\Pr_{\xi,U}\{\widehat j=j \mid V_j=v, C_j=c\}.
\]

Therefore, by Bayes' rule, the conditional density of \(V_j\) given both \(C_j=c\) and
\(\widehat j=j\) is

\[
g_j(v\mid c,\widehat j=j)
=
\frac{
  f_{j,0}(v\mid c)w_j(v;c)
}{
  \int f_{j,0}(s\mid c)w_j(s;c)\,ds
}.
\]

The selective p-value is the upper-tail probability of \(V_j^{obs}\) under this exact
conditional density:

\[
p_j^{\mathrm{sel}}
=
\int_{V_j^{obs}}^\infty g_j(v\mid C_j^{obs},\widehat j=j)\,dv.
\]

By the probability integral transform, this tail probability is uniform under the
conditional null distribution when the law is continuous. If the law has atoms or a
conservative randomized implementation is used, the same argument gives
superuniformity. Hence

\[
\Pr_{H_j}\{p_j^{\mathrm{sel}}\le\alpha
\mid C_j=C_j^{obs},\widehat j=j\}
\le \alpha.
\]

Since the argument holds for every fixed \(j\), it also holds for the random selected
hypothesis \(\widehat j\) by conditioning on \(\widehat j=j\) and averaging over
possible selected hypotheses.

## Gaussian Corollary

Suppose

\[
Z \sim N(\mu,\Sigma),
\]

with known positive-definite covariance \(\Sigma\). For testing \(H_j:\mu_j=\mu_j^0\),
take \(V_j=Z_j\) and \(C_j=Z_{-j}\), provided the selected-null conditional law is
known after conditioning. This holds, for example, when the nuisance mean entering the
conditional Gaussian law is specified by the model or removed by sufficient
conditioning. Under \(H_j\),

\[
Z_j \mid Z_{-j}=z_{-j}
\sim
N(m_j(z_{-j}), s_j^2),
\]

where \(m_j\) and \(s_j^2\) are the usual conditional Gaussian mean and variance under
the null. The selective p-value becomes

\[
p_j^{\mathrm{sel}}
=
\frac{
  \int_{Z_j^{obs}}^\infty
  \phi_{m_j,s_j}(v)w_j(v;z_{-j})\,dv
}{
  \int_{-\infty}^{\infty}
  \phi_{m_j,s_j}(v)w_j(v;z_{-j})\,dv
}.
\]

This is the formula implemented by the deterministic quadrature routines for correlated
Gaussian and GDC semi-synthetic experiments.

## Randomized Transcript Corollary

For a single noisy transcript

\[
R_k = Z_k + \eta_k,\qquad \eta_k\sim N(0,\tau^2),
\]

with selector

\[
\widehat j=\arg\max_k R_k,
\]

the selection weight is

\[
w_j(v;z_{-j})
=
\Pr_{\eta}\{v+\eta_j \ge z_k+\eta_k\ \text{for all } k\ne j\}.
\]

For repeated transcripts with plurality aggregation, \(w_j(v;z_{-j})\) is the
probability that the plurality rule returns \(j\) after integrating over all transcript
noise draws. The same theorem applies because repeated transcripts are still just one
randomized black-box selection event.

## What This Theorem Does and Does Not Prove

This theorem proves Type I control for the selected hypothesis under the specified
protocol. It supports the core paper claim:

> Under a pre-specified randomized transcript protocol, constrained LLM-assisted
> hypothesis selection admits valid selected-hypothesis p-values when the final p-value
> conditions on the transcript-induced selection event.

It does not prove validity when:

- the LLM sees unrestricted raw data that is not included in the modeled transcript;
- the analyst changes the protocol after seeing preliminary results;
- the covariance or conditional null law is misspecified;
- numerical quadrature, Monte Carlo weight estimation, or bounded-weight uncertainty is
  ignored;
- free-form black-box LLM selection weights are treated as known without a valid
  estimation or bounding argument;
- the goal is FDR control over many selected hypotheses rather than one selected
  hypothesis.

These are extensions or limitations, not failures of the theorem.

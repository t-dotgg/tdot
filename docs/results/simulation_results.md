# Simulation Results

## Research Question

The project studies valid inference after data-dependent hypothesis generation. The
working statistical claim is:

> Hypotheses generated after data exploration are selected hypotheses. Ordinary p-values
> are not valid unless the selection process is accounted for.

All results below use synthetic Gaussian simulation designs. They are intended to test
the inferential procedures, not to make a domain-specific empirical claim.

## Baseline Sample-Splitting Results

The baseline experiment compares two procedures:

- `naive`: select the smallest exploratory p-value and report that same p-value.
- `sample_split`: select using an exploration split and test using an independent
  inference split.

Setup:

- Gaussian linear synthetic data.
- Pearson correlation test for each candidate feature.
- Nominal level `alpha = 0.05`.
- Sample size `n = 80`.
- Monte Carlo repetitions `1000`.
- Random seed `20260526`.

Under the global null, the naive method is strongly anti-conservative:

| Method | Candidate hypotheses | Reps | Empirical Type I error | 95% simulation CI |
|---|---:|---:|---:|---:|
| naive | 5 | 1000 | 0.216 | [0.192, 0.243] |
| naive | 10 | 1000 | 0.397 | [0.367, 0.428] |
| naive | 25 | 1000 | 0.747 | [0.719, 0.773] |
| naive | 50 | 1000 | 0.923 | [0.905, 0.938] |
| naive | 100 | 1000 | 0.987 | [0.978, 0.992] |
| sample_split | 5 | 1000 | 0.044 | [0.033, 0.059] |
| sample_split | 10 | 1000 | 0.042 | [0.031, 0.056] |
| sample_split | 25 | 1000 | 0.048 | [0.036, 0.063] |
| sample_split | 50 | 1000 | 0.040 | [0.030, 0.054] |
| sample_split | 100 | 1000 | 0.067 | [0.053, 0.084] |

The naive method rejects the global null in 98.7% of simulations with 100 candidate
hypotheses, despite a nominal 5% target. Sample splitting remains close to the intended
level because final testing uses data not used for selection.

## Deterministic Transcript Final Grid

The deterministic transcript implementation computes selected-hypothesis p-values by
quadrature rather than by conditional Monte Carlo. The final grid focuses on the most
important candidate methods:

- `sample_split`
- `quadrature_single_tau_0.5`
- `quadrature_repeated_tau_1.0_m_3`
- `quadrature_repeated_tau_1.0_m_5`
- `naive` as an invalid reference method

Setup:

- Candidate hypotheses `p = 50`.
- Effect sizes `0.0`, `2.0`, `3.0`, `4.0`.
- Main repetitions `1000`.
- Main quadrature `outer_nodes = 15`, `hermite_nodes = 11`.
- Robustness repetitions `200`.
- Robustness quadrature comparison `15/11` versus `25/17`.
- Random seed `20260527`.

Main null result:

| Method | Reps | Empirical Type I error | 95% simulation CI |
|---|---:|---:|---:|
| naive | 1000 | 0.919 | [0.900, 0.934] |
| sample_split | 1000 | 0.041 | [0.030, 0.055] |
| quadrature_single_tau_0.5 | 1000 | 0.054 | [0.042, 0.070] |
| quadrature_repeated_tau_1.0_m_3 | 1000 | 0.054 | [0.042, 0.070] |
| quadrature_repeated_tau_1.0_m_5 | 1000 | 0.060 | [0.047, 0.076] |

Power result:

| Method | Effect 2.0 | Effect 3.0 | Effect 4.0 |
|---|---:|---:|---:|
| sample_split | 0.121 | 0.340 | 0.638 |
| quadrature_single_tau_0.5 | 0.160 | 0.450 | 0.787 |
| quadrature_repeated_tau_1.0_m_3 | 0.212 | 0.553 | 0.833 |
| quadrature_repeated_tau_1.0_m_5 | 0.214 | 0.534 | 0.830 |

Quadrature robustness:

| Method | Type I, 15/11 | Type I, 25/17 | Effect 3.0 power, 15/11 | Effect 3.0 power, 25/17 |
|---|---:|---:|---:|---:|
| sample_split | 0.045 | 0.045 | 0.310 | 0.310 |
| quadrature_single_tau_0.5 | 0.040 | 0.040 | 0.460 | 0.455 |
| quadrature_repeated_tau_1.0_m_3 | 0.040 | 0.040 | 0.585 | 0.575 |
| quadrature_repeated_tau_1.0_m_5 | 0.045 | 0.045 | 0.580 | 0.575 |

The leading independent-design method is currently `quadrature_repeated_tau_1.0_m_3`.
It controls Type I error in the main grid and gives the highest power at effect sizes
`3.0` and `4.0`.

## Correlated Gaussian Robustness

The correlated Gaussian experiments test whether the correction remains reliable under
dependence among candidate statistics when the covariance model is used in the
conditional Gaussian correction.

Setup:

- Candidate hypotheses `p = 50`.
- Covariance structures: equicorrelation, AR(1), block, and factor.
- Repetitions `200`.
- Quadrature `outer_nodes = 15`, `hermite_nodes = 11`.

Null rejection rates from the tuning grid:

| Covariance | naive Type I | sample_split Type I | corrected transcript Type I range |
|---|---:|---:|---:|
| AR(1) | 0.795 | 0.050 | 0.020-0.055 |
| block | 0.755 | 0.015 | 0.035-0.050 |
| equicorrelation | 0.660 | 0.035 | 0.025-0.045 |
| factor | 0.850 | 0.045 | 0.045-0.065 |

Power at effect size `3.0` for two leading repeated-transcript candidates:

| Covariance | sample_split | repeated tau=0.5, M=3 | repeated tau=1.0, M=5 |
|---|---:|---:|---:|
| AR(1) | 0.745 | 0.675 | 0.680 |
| block | 0.735 | 0.740 | 0.740 |
| equicorrelation | 0.830 | 0.755 | 0.755 |
| factor | 0.675 | 0.660 | 0.660 |

The corrected methods maintain Type I control across these covariance structures, but
their power advantage over sample splitting is not universal. This is an important
boundary condition for the manuscript: transcript correction is most compelling when it
recovers power without sacrificing selective validity, and correlated alternatives need
careful tuning or additional theory.

## Assessment

The findings are promising. The independent-design results show a clear methodological
gain over sample splitting, while the correlated-design results are honest about where
that gain weakens. The next manuscript-grade step is to sharpen the theorem and
simulation design around the conditions under which transcript correction improves power
relative to holdout inference.

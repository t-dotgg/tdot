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
- Sample size `n = 100`.
- Monte Carlo repetitions `1000`.
- Random seed `20260526`.

Under the global null, the naive method is strongly anti-conservative:

| Method | Candidate hypotheses | Reps | Empirical Type I error | 95% simulation CI |
|---|---:|---:|---:|---:|
| naive | 5 | 1000 | 0.217 | [0.193, 0.244] |
| naive | 10 | 1000 | 0.411 | [0.381, 0.442] |
| naive | 25 | 1000 | 0.746 | [0.718, 0.772] |
| naive | 50 | 1000 | 0.925 | [0.907, 0.940] |
| naive | 100 | 1000 | 0.992 | [0.984, 0.996] |
| sample_split | 5 | 1000 | 0.049 | [0.037, 0.064] |
| sample_split | 10 | 1000 | 0.047 | [0.036, 0.062] |
| sample_split | 25 | 1000 | 0.051 | [0.039, 0.066] |
| sample_split | 50 | 1000 | 0.047 | [0.036, 0.062] |
| sample_split | 100 | 1000 | 0.035 | [0.025, 0.048] |

The naive method rejects the global null in 99.2% of simulations with 100 candidate
hypotheses, despite a nominal 5% target. Sample splitting remains close to the intended
level because final testing uses data not used for selection.

## Deterministic Transcript Final Grid

The deterministic transcript implementation computes selected-hypothesis p-values by
quadrature rather than by conditional Monte Carlo. The final grid reports:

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

The repeated-transcript quadrature methods have higher observed power than the other
corrected methods in this independent-design grid. Both repeated configurations control
Type I error in the main grid and exceed sample-splitting power at effect sizes `3.0`
and `4.0`. The small differences between `M=3` and `M=5` are descriptive Monte Carlo
results and do not identify a single preferred configuration.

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

Power at effect size `3.0` for two repeated-transcript candidates:

| Covariance | sample_split | repeated tau=0.5, M=3 | repeated tau=1.0, M=5 |
|---|---:|---:|---:|
| AR(1) | 0.745 | 0.675 | 0.680 |
| block | 0.735 | 0.740 | 0.740 |
| equicorrelation | 0.830 | 0.755 | 0.755 |
| factor | 0.675 | 0.660 | 0.660 |

The corrected methods maintain Type I control across these covariance structures in this
simulation grid, but their power advantage over sample splitting is not universal. This
is a boundary condition for the manuscript: transcript correction is most useful when it
increases power without losing selective validity, and correlated alternatives need
careful tuning or additional theory.

## Direct GDC/TCGA Semi-Synthetic Pipeline

The direct-GDC semi-synthetic pipeline is now in place as the real-data validation
layer. It uses official TCGA/GDC RNA-seq expression data instead of a toy benchmark
mirror, then injects semi-synthetic effects into Gaussian statistics with a real
gene-gene correlation structure.

Data source:

- Official source: NCI Genomic Data Commons.
- Initial project: `TCGA-BRCA`.
- Sample type: `Primary Tumor`.
- Data type: `Gene Expression Quantification`.
- Workflow type: `STAR - Counts`.
- Expression value used by the parser: `tpm_unstranded`, transformed as `log2(TPM + 1)`.

Workflow:

1. Create the official GDC filter JSON, manifest URL, and metadata URL.
2. Download STAR-Counts files with the GDC Data Transfer Tool.
3. Download the matching GDC metadata TSV from the generated API URL.
4. Build a samples-by-genes expression matrix.
5. Estimate a shrunk real gene-gene correlation matrix.
6. Run semi-synthetic Gaussian-statistic experiments using that real correlation
   structure.

Pilot command:

```bash
python scripts/run_gdc_semisynthetic_simulation.py \
  --expression-matrix data/processed/tcga_brca_expression_top500.csv \
  --p 50 \
  --reps 200 \
  --effect-sizes 0.0,2.0,3.0,4.0 \
  --shrinkage 0.2 \
  --seed 20260530
```

Smoke-test status:

- The official GDC manifest query for `TCGA-BRCA` Primary Tumor STAR-Counts returned
  `1111` released files.
- A tiny end-to-end smoke test downloaded six open STAR-Counts files from GDC, built a
  `6 x 5` expression matrix, and ran a one-repetition semi-synthetic check.
- This smoke test only verifies the pipeline; it is not a statistical validation result.

## Direct GDC/TCGA Semi-Synthetic Pilot

The first real-GDC pilot used a subset of official TCGA-BRCA Primary Tumor STAR-Counts
files because the local machine did not have enough free disk space for the full 1111-file
download.

Setup:

- Downloaded samples: `200`.
- Matrix: top `500` variable protein-coding genes by log2(TPM + 1).
- Candidate hypotheses per simulation: `p = 50`.
- Repetitions: `200`.
- Effect sizes: `0.0`, `2.0`, `3.0`, `4.0`.
- Covariance: shrunk empirical gene-gene correlation with shrinkage `0.2`.
- Seed: `20260530`.
- Quadrature: `outer_nodes = 15`, `hermite_nodes = 11`.

Command:

```bash
python scripts/run_gdc_semisynthetic_simulation.py \
  --expression-matrix data/processed/tcga_brca_expression_subset200_top500.csv \
  --output-dir outputs/tables/gdc_semisynthetic_subset200 \
  --p 50 \
  --reps 200 \
  --effect-sizes 0.0,2.0,3.0,4.0 \
  --shrinkage 0.2 \
  --seed 20260530 \
  --single-taus 0.5 \
  --repeated-configs 0.5:3,1.0:3 \
  --outer-nodes 15 \
  --hermite-nodes 11
```

Null result:

| Method | Reps | Empirical Type I error | 95% simulation CI |
|---|---:|---:|---:|
| naive | 200 | 0.845 | [0.788, 0.889] |
| sample_split | 200 | 0.065 | [0.038, 0.108] |
| single_tau_0.5 | 200 | 0.040 | [0.020, 0.077] |
| repeated_tau_0.5_m_3 | 200 | 0.040 | [0.020, 0.077] |
| repeated_tau_1.0_m_3 | 200 | 0.065 | [0.038, 0.108] |

Power result:

| Method | Effect 2.0 | Effect 3.0 | Effect 4.0 |
|---|---:|---:|---:|
| sample_split | 0.330 | 0.705 | 0.955 |
| single_tau_0.5 | 0.340 | 0.705 | 0.900 |
| repeated_tau_0.5_m_3 | 0.425 | 0.795 | 0.945 |
| repeated_tau_1.0_m_3 | 0.380 | 0.715 | 0.945 |

Selection accuracy:

| Method | Effect 2.0 | Effect 3.0 | Effect 4.0 |
|---|---:|---:|---:|
| sample_split | 0.440 | 0.770 | 0.955 |
| single_tau_0.5 | 0.350 | 0.700 | 0.900 |
| repeated_tau_0.5_m_3 | 0.515 | 0.805 | 0.940 |
| repeated_tau_1.0_m_3 | 0.405 | 0.715 | 0.940 |

Interpretation:

- The semi-synthetic TCGA pilot reproduces the main validity pattern on real
  gene-expression correlation: naive post-selection inference is badly anti-conservative,
  with Type I error `0.845`.
- The corrected transcript methods remain close to the nominal `0.05` level. The
  strongest pilot setting, `repeated_tau_0.5_m_3`, has Type I error `0.040`.
- Unlike the earlier correlated synthetic tuning grid, this real-correlation pilot shows
  a power gain over sample splitting at intermediate effects. At effect `3.0`, sample
  splitting rejects `0.705`, while `repeated_tau_0.5_m_3` rejects `0.795`.
- This is still a pilot, not a final paper-grade result. The next step is a larger run
  with more samples, more repetitions, and a narrowed method grid.

## Direct GDC/TCGA Full-Sample Semi-Synthetic Run

The larger direct-GDC run uses the full official TCGA-BRCA Primary Tumor STAR-Counts
manifest downloaded locally. The manifest contained `1111` files. Five TCGA sample IDs
had duplicate STAR-count files, so the preprocessing used the deterministic
`first_file_id` policy and retained `1106` unique samples.

Setup:

- Data source: official NCI GDC `TCGA-BRCA` Primary Tumor STAR-Counts.
- Matrix: `1106 x 500`, top `500` variable protein-coding genes by log2(TPM + 1).
- Candidate hypotheses per simulation: `p = 50`.
- Repetitions: `1000`.
- Effect sizes: `0.0`, `2.0`, `3.0`, `4.0`.
- Covariance: shrunk empirical gene-gene correlation with shrinkage `0.2`.
- Seed: `20260531`.
- Quadrature: `outer_nodes = 15`, `hermite_nodes = 11`.

Command:

```bash
python scripts/prepare_gdc_tcga_expression.py \
  --sample-sheet data/raw/gdc/tcga_brca_metadata.tsv \
  --download-dir data/raw/gdc/tcga_brca_star_counts_subset \
  --output data/processed/tcga_brca_expression_full1111_top500.csv \
  --top-variable-genes 500 \
  --file-id-column file_id \
  --file-name-column file_name \
  --sample-id-column cases.0.samples.0.submitter_id \
  --duplicate-sample-policy first_file_id

python scripts/run_gdc_semisynthetic_simulation.py \
  --expression-matrix data/processed/tcga_brca_expression_full1111_top500.csv \
  --output-dir outputs/tables/gdc_semisynthetic_full1111_reps1000 \
  --p 50 \
  --reps 1000 \
  --effect-sizes 0.0,2.0,3.0,4.0 \
  --shrinkage 0.2 \
  --seed 20260531 \
  --single-taus 0.5 \
  --repeated-configs 0.5:3,1.0:3 \
  --outer-nodes 15 \
  --hermite-nodes 11
```

Null result:

| Method | Reps | Empirical Type I error | 95% simulation CI |
|---|---:|---:|---:|
| naive | 1000 | 0.821 | [0.796, 0.844] |
| sample_split | 1000 | 0.054 | [0.042, 0.070] |
| single_tau_0.5 | 1000 | 0.048 | [0.036, 0.063] |
| repeated_tau_0.5_m_3 | 1000 | 0.051 | [0.039, 0.066] |
| repeated_tau_1.0_m_3 | 1000 | 0.038 | [0.028, 0.052] |

Power result:

| Method | Effect 2.0 | Effect 3.0 | Effect 4.0 |
|---|---:|---:|---:|
| sample_split | 0.337 | 0.729 | 0.964 |
| single_tau_0.5 | 0.339 | 0.715 | 0.912 |
| repeated_tau_0.5_m_3 | 0.423 | 0.794 | 0.959 |
| repeated_tau_1.0_m_3 | 0.419 | 0.724 | 0.905 |

Selection accuracy:

| Method | Effect 2.0 | Effect 3.0 | Effect 4.0 |
|---|---:|---:|---:|
| sample_split | 0.478 | 0.802 | 0.971 |
| single_tau_0.5 | 0.359 | 0.700 | 0.910 |
| repeated_tau_0.5_m_3 | 0.473 | 0.794 | 0.957 |
| repeated_tau_1.0_m_3 | 0.410 | 0.709 | 0.901 |

Interpretation:

- The full-sample GDC result confirms the main validity pattern at larger scale:
  naive post-selection inference is severely anti-conservative, with Type I error
  `0.821` under a nominal `0.05` target.
- The corrected methods remain near nominal Type I error. The strongest current
  transcript setting, `repeated_tau_0.5_m_3`, has Type I error `0.051`.
- `repeated_tau_0.5_m_3` shows a clear intermediate-effect power gain over sample
  splitting: `0.423` versus `0.337` at effect `2.0`, and `0.794` versus `0.729` at
  effect `3.0`.
- At the largest effect, sample splitting is slightly higher (`0.964` versus `0.959`),
  so the current story is not that randomized transcripts dominate everywhere. The
  stronger claim is that they can recover power in realistic correlated expression
  settings while preserving selective validity.

## Direct GDC/TCGA Robustness Grid

The robustness grid checks whether the full-sample GDC result survives changes in the
number of candidate hypotheses, the empirical-correlation shrinkage level, and the
simulation seed.

Setup:

- Data source: same `1106 x 500` TCGA-BRCA expression matrix as the full-sample run.
- Candidate hypotheses: `p = 25, 50, 100`.
- Shrinkage: `0.1`, `0.2`, `0.5`.
- Seeds: `20260601`, `20260602`, `20260603`.
- Repetitions: `300` per seed, so `900` repetitions per `p`/shrinkage cell.
- Effect sizes: `0.0`, `2.0`, `3.0`.
- Quadrature: `outer_nodes = 15`, `hermite_nodes = 11`.

Command:

```bash
python scripts/run_gdc_robustness_grid.py \
  --expression-matrix data/processed/tcga_brca_expression_full1111_top500.csv \
  --output-dir outputs/tables/gdc_robustness_full1111_grid \
  --p-values 25,50,100 \
  --shrinkages 0.1,0.2,0.5 \
  --seeds 20260601,20260602,20260603 \
  --reps 300 \
  --effect-sizes 0.0,2.0,3.0 \
  --single-taus 0.5 \
  --repeated-configs 0.5:3,1.0:3 \
  --outer-nodes 15 \
  --hermite-nodes 11 \
  --jobs 3
```

Compact result for the strongest transcript setting, `repeated_tau_0.5_m_3`:

| p | shrinkage | naive Type I | sample Type I | repeated Type I | sample power, effect 2 | repeated power, effect 2 | sample power, effect 3 | repeated power, effect 3 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 25 | 0.1 | 0.556 | 0.054 | 0.053 | 0.431 | 0.607 | 0.812 | 0.884 |
| 25 | 0.2 | 0.597 | 0.053 | 0.048 | 0.374 | 0.487 | 0.827 | 0.849 |
| 25 | 0.5 | 0.672 | 0.053 | 0.064 | 0.418 | 0.299 | 0.817 | 0.719 |
| 50 | 0.1 | 0.798 | 0.050 | 0.051 | 0.362 | 0.496 | 0.756 | 0.810 |
| 50 | 0.2 | 0.798 | 0.040 | 0.051 | 0.328 | 0.406 | 0.756 | 0.802 |
| 50 | 0.5 | 0.870 | 0.047 | 0.053 | 0.307 | 0.281 | 0.740 | 0.672 |
| 100 | 0.1 | 0.927 | 0.047 | 0.059 | 0.301 | 0.412 | 0.721 | 0.769 |
| 100 | 0.2 | 0.954 | 0.042 | 0.051 | 0.277 | 0.342 | 0.691 | 0.731 |
| 100 | 0.5 | 0.961 | 0.056 | 0.042 | 0.272 | 0.199 | 0.693 | 0.593 |

Interpretation:

- Type I control is stable across the robustness grid. Across all nine `p`/shrinkage
  cells, sample splitting ranges from `0.040` to `0.056`, and `repeated_tau_0.5_m_3`
  ranges from `0.042` to `0.064`.
- Naive inference becomes worse as the candidate set grows: Type I ranges from `0.556`
  at `p=25`, shrinkage `0.1`, to `0.961` at `p=100`, shrinkage `0.5`.
- The `repeated_tau_0.5_m_3` power gain over sample splitting is stable for shrinkage
  `0.1` and `0.2` across all tested `p` values. At effect `2.0`, the gains range from
  `+0.066` to `+0.176`; at effect `3.0`, they range from `+0.022` to `+0.072`.
- At stronger shrinkage `0.5`, the transcript method loses power relative to sample
  splitting. This is an important boundary condition: randomized transcript inference
  is not uniformly dominant, and the manuscript should state that power depends on how
  the real-data correlation model is regularized.

## Assessment

The results are reported with their design limits. The independent-design results show a
gain over sample splitting in the tested settings, while the correlated-design results
show where that gain weakens. The next step is to sharpen the theorem and simulation
design around the conditions under which transcript correction improves power relative
to holdout inference.

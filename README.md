# Selective Inference for LLM-Assisted Hypothesis Generation

This repository studies valid statistical inference after an AI-assisted analyst chooses a hypothesis using data-derived outputs. The first milestone is a simulation framework showing that naive p-values are anti-conservative after selection, while sample-split holdout inference controls Type I error for a black-box selector.

## First Reproduction Target

```bash
python scripts/run_baseline_simulation.py --reps 1000 --seed 20260526
```

Expected outputs:

- `outputs/tables/null_type1.csv`
- `outputs/tables/power.csv`
- `outputs/figures/null_type1_by_p.png`
- `outputs/figures/power_by_effect.png`

Summary CSV files include Wilson 95% Monte Carlo confidence intervals for rejection-rate estimates.

# EnergyPlus QC and Result Screening Summary

## QC overview

- Total simulated samples: 618
- Non-baseline vegetation samples: 617
- EnergyPlus successful runs: 618/618
- Samples with SQL severe messages: 60/617 non-baseline samples
- Parsed severe messages are warmup convergence messages in the `.err` files.

## Warmup flag distribution

- N=4: 0/156 flagged (0.0%)
- N=8: 4/162 flagged (2.5%)
- N=12: 19/155 flagged (12.3%)
- N=16: 37/144 flagged (25.7%)


## Warmup sensitivity spot check

- Spot-check layouts: L0000, L0002, L0433, L0489
- Maximum warmup days increased from 25 to 100.
- Rerun severe messages: 0/4
- Maximum change in reported cooling reduction: 0.011 percentage points.
- Maximum change in reported total-HVAC reduction: 0.021 percentage points.
- Maximum change in reported peak-cooling reduction: 0.000 percentage points.
- Maximum change in reported heating penalty: 1.698 percentage points.


## Main sample-level trends

- Increasing tree count generally increases cooling-energy and peak-load reductions.
- The same increase in tree count also increases heating-energy penalty.
- Near layouts tend to produce stronger cooling and peak-load reductions than far layouts.

## Pareto and representative solutions

- Pareto-front samples under total HVAC, peak cooling, and heating penalty objectives: 34
- Best annual total HVAC: L0031 (low_south_12), total HVAC -4.26%, cooling -4.58%, heating +12.43%, peak cooling -5.49%.
- Best peak cooling: L0031 (low_south_12), total HVAC -4.26%, cooling -4.58%, heating +12.43%, peak cooling -5.49%.
- Heating-preserving useful solution: L0229 (random_8_east_dominant_far_2), total HVAC -2.08%, heating +4.28%.

# Repeated-split Pareto consistency

- Repeats: 30.
- Each repeat uses the same stratified 4/1/1 split logic, but a different random seed within every sampling stratum.
- Pareto objectives: annual total HVAC change, peak cooling change, and heating-energy change.
- Best mean Pareto F1: M8 (Ray-traced dynamic hypergraph), 0.746 +/- 0.084.

## Model summary

- M0: F1=0.606 +/- 0.092, precision=0.629, recall=0.596.
- M1: F1=0.684 +/- 0.082, precision=0.690, recall=0.691.
- M2: F1=0.632 +/- 0.063, precision=0.659, recall=0.617.
- M3: F1=0.653 +/- 0.063, precision=0.612, recall=0.715.
- M4: F1=0.671 +/- 0.070, precision=0.636, recall=0.719.
- M5: F1=0.681 +/- 0.059, precision=0.638, recall=0.744.
- M6: F1=0.693 +/- 0.088, precision=0.661, recall=0.738.
- M7: F1=0.730 +/- 0.071, precision=0.706, recall=0.766.
- M8: F1=0.746 +/- 0.084, precision=0.713, recall=0.793.

## Files

- outputs/tables/surrogate_pareto_repeated_split_results.csv
- outputs/tables/surrogate_pareto_repeated_split_summary.csv

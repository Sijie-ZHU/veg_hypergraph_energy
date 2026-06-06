# Combined representative surrogate comparison figure

## Panels

- a: Fixed test-set RMSE across targets. Cell color shows RMSE relative to M0; cell text shows absolute RMSE.
- b: Total-HVAC prediction scatter for M0, M5, and M7.
- c: Optimization-oriented Top-10 ranking overlap.
- d: Pareto-set F1 as the mean +/- standard deviation from 30 repeated stratified train/validation/test splits.
- e-f: Learning curves for Total HVAC and peak cooling.

## Model labels

- M0: Conventional layout descriptors
- M1: Geometry-enhanced layout descriptors
- M2: Fixed candidate-position encoding
- M3: Static hypergraph descriptors
- M4: Dynamic hypergraph descriptors
- M5: Geometric-potential dynamic hypergraph
- M6: Representative ray-traced dynamic hypergraph
- M7: Annual-smoothed ray-traced dynamic hypergraph

## Outputs

- outputs/figures/nature_surrogate_combined_comparison.png
- outputs/figures/nature_surrogate_combined_comparison.pdf
- outputs/figures/nature_surrogate_combined_comparison.svg
- outputs/figures/nature_surrogate_combined_comparison.tiff
- outputs/tables/representative_surrogate_learning_curve_summary.csv

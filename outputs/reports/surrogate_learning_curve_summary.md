# Surrogate Learning Curve Summary

## Design

- Fixed test set: 96 stratified-random layouts.
- Training sizes: 48, 96, 192, 288, 384 layouts.
- Repeats per size: 10.
- Compared models: M0 conventional layout descriptors, M2 fixed candidate-position encoding, M4 dynamic hypergraph descriptors, M6 conventional descriptors + dynamic hypergraph, M7 geometric-potential dynamic hypergraph, and M8 ray-traced dynamic hypergraph.

## Full-Training RMSE

### Total HVAC
- M8 Ray-traced dynamic HG: RMSE=0.080.
- M7 Geometric-potential dynamic HG: RMSE=0.090.
- M6 Conventional + dynamic HG: RMSE=0.097.
- M4 Dynamic HG: RMSE=0.111.
- M0 Conventional: RMSE=0.145.
- M2 Position encoding: RMSE=0.234.

### Peak cooling
- M8 Ray-traced dynamic HG: RMSE=0.111.
- M7 Geometric-potential dynamic HG: RMSE=0.158.
- M6 Conventional + dynamic HG: RMSE=0.190.
- M4 Dynamic HG: RMSE=0.204.
- M0 Conventional: RMSE=0.239.
- M2 Position encoding: RMSE=0.259.

## Small-Sample RMSE

### Total HVAC
- M8 Ray-traced dynamic HG: RMSE=0.148 +/- 0.012.
- M6 Conventional + dynamic HG: RMSE=0.162 +/- 0.017.
- M7 Geometric-potential dynamic HG: RMSE=0.165 +/- 0.013.
- M4 Dynamic HG: RMSE=0.183 +/- 0.014.
- M0 Conventional: RMSE=0.205 +/- 0.023.
- M2 Position encoding: RMSE=0.548 +/- 0.052.

### Peak cooling
- M8 Ray-traced dynamic HG: RMSE=0.236 +/- 0.021.
- M7 Geometric-potential dynamic HG: RMSE=0.282 +/- 0.023.
- M6 Conventional + dynamic HG: RMSE=0.289 +/- 0.042.
- M4 Dynamic HG: RMSE=0.302 +/- 0.043.
- M0 Conventional: RMSE=0.306 +/- 0.030.
- M2 Position encoding: RMSE=0.682 +/- 0.101.

## Output Files

- `outputs/tables/surrogate_learning_curve_results.csv`
- `outputs/tables/surrogate_learning_curve_summary.csv`
- `outputs/figures/nature_surrogate_learning_curves.svg`
# LightGBM Surrogate Baseline Summary

## Data Split

- Main training/evaluation uses 576 stratified-random layouts.
- Split: 384 train, 96 validation, and 96 test layouts using a fixed 4/1/1 repeat split within each tree-count, orientation, and distance stratum.
- 41 typical layouts are evaluated as an external mechanism-oriented set.

## Best Test Models by Target

- Cooling: raytrace_dynamic_hypergraph, MAE=0.068, RMSE=0.085, R2=0.985, Top10Overlap=0.90
- Heating: raytrace_dynamic_hypergraph, MAE=0.206, RMSE=0.278, R2=0.990, Top10Overlap=0.90
- Total HVAC: raytrace_dynamic_hypergraph, MAE=0.064, RMSE=0.080, R2=0.984, Top10Overlap=0.90
- Peak cooling: raytrace_dynamic_hypergraph, MAE=0.092, RMSE=0.114, R2=0.980, Top10Overlap=0.90

## Dynamic Hypergraph vs Conventional Counts

- Cooling: RMSE 0.159 -> 0.122 (+23.4% improvement).
- Heating: RMSE 0.822 -> 0.589 (+28.4% improvement).
- Total HVAC: RMSE 0.144 -> 0.110 (+23.6% improvement).
- Peak cooling: RMSE 0.240 -> 0.204 (+15.0% improvement).

## Best External Typical-Layout Models

- Cooling: conventional_plus_dynamic_hypergraph, RMSE=0.212, R2=0.948.
- Heating: raytrace_dynamic_hypergraph, RMSE=0.895, R2=0.959.
- Total HVAC: geometry_plus_dynamic_hypergraph, RMSE=0.199, R2=0.944.
- Peak cooling: position_vector, RMSE=0.284, R2=0.928.

## Output Files

- `outputs/tables/surrogate_lgbm_metrics.csv`
- `outputs/tables/surrogate_lgbm_predictions.csv`
- `outputs/tables/surrogate_lgbm_feature_importance.csv`
- `outputs/figures/surrogate_lgbm_metric_comparison.png`
- `outputs/figures/surrogate_lgbm_prediction_scatter.png`

# Raytrace surrogate variant summary

This is a non-overwriting experimental branch. M9 uses tree-count layout-level overlap raytrace features rather than additive single-tree raytrace sums.

## Feature variants

- M7_cumulative_geometric: 50 numeric features and 2 categorical features.
- M8_raytrace_only: 47 numeric features and 2 categorical features.
- M9_overlap_raytrace: 53 numeric features and 2 categorical features.

## Test performance

### Total HVAC
- M9_overlap_raytrace: RMSE=0.081, R2=0.987, Top10=0.90.
- M8_raytrace_only: RMSE=0.084, R2=0.987, Top10=0.90.
- M7_cumulative_geometric: RMSE=0.093, R2=0.983, Top10=0.90.

### Peak cooling
- M9_overlap_raytrace: RMSE=0.112, R2=0.985, Top10=0.90.
- M8_raytrace_only: RMSE=0.122, R2=0.982, Top10=0.80.
- M7_cumulative_geometric: RMSE=0.190, R2=0.956, Top10=0.90.

## Pareto consistency
- M9_overlap_raytrace: F1=0.919, precision=0.850, recall=1.000.
- M8_raytrace_only: F1=0.800, precision=0.778, recall=0.824.
- M7_cumulative_geometric: F1=0.710, precision=0.786, recall=0.647.

## Files

- data/raytrace_hypergraph/layout_raytrace_summary.csv
- data/raytrace_hypergraph/layout_overlap_tree_raytrace_summary.csv
- outputs/tables/surrogate_raytrace_variant_metrics.csv
- outputs/tables/surrogate_raytrace_variant_predictions.csv
- outputs/tables/surrogate_raytrace_variant_pareto.csv
- outputs/tables/surrogate_raytrace_variant_features.csv
- outputs/figures/nature_surrogate_raytrace_variant_comparison.png

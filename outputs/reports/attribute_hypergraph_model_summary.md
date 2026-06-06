# Attribute-enhanced ray-traced hypergraph experiment

## Purpose

This non-overwriting experiment tests whether the flat M1 geometry block can be represented as hypergraph readouts. The attribute-enhanced model aggregates active tree-window-zone-time raytrace edges, weighted tree-node attributes, overlap-aware zone-time weights, and efficiency ratios.

## Fixed-split test RMSE

| feature_set                         | feature_label                         | Cooling | Heating | Peak cooling | Total HVAC |
| ----------------------------------- | ------------------------------------- | ------- | ------- | ------------ | ---------- |
| M1_flat_geometry                    | M1 flat geometry                      | 0.1263  | 0.5034  | 0.1732       | 0.1184     |
| M7_geometric_potential_hg           | M7 geometric-potential HG             | 0.0913  | 0.3395  | 0.1537       | 0.0892     |
| M8_current_raytrace_hg              | Current ray-traced HG                 | 0.0848  | 0.2782  | 0.1137       | 0.0795     |
| attribute_raytrace_hg_compact       | Compact attribute-enhanced HG         | 0.1165  | 0.3607  | 0.1534       | 0.1126     |
| attribute_raytrace_hg_plus_geometry | Attribute-enhanced HG + flat geometry | 0.1091  | 0.3696  | 0.1229       | 0.1030     |
| attribute_raytrace_hg_readout       | Attribute-enhanced HG readout         | 0.1132  | 0.3638  | 0.1539       | 0.1113     |

## Fixed-split Pareto consistency

| feature_label                         | pareto_precision | pareto_recall | pareto_f1 | n_pred_pareto |
| ------------------------------------- | ---------------- | ------------- | --------- | ------------- |
| M1 flat geometry                      | 0.588            | 0.556         | 0.571     | 17            |
| M7 geometric-potential HG             | 0.867            | 0.722         | 0.788     | 15            |
| Current ray-traced HG                 | 0.824            | 0.778         | 0.800     | 17            |
| Compact attribute-enhanced HG         | 0.647            | 0.611         | 0.629     | 17            |
| Attribute-enhanced HG readout         | 0.688            | 0.611         | 0.647     | 16            |
| Attribute-enhanced HG + flat geometry | 0.706            | 0.667         | 0.686     | 17            |

## Repeated-split Pareto consistency

| feature_label                         | pareto_f1_mean | pareto_f1_std | rmse_total_hvac_mean | rmse_peak_cooling_mean | rmse_heating_mean |
| ------------------------------------- | -------------- | ------------- | -------------------- | ---------------------- | ----------------- |
| M1 flat geometry                      | 0.6957         | 0.0961        | 0.1151               | 0.1562                 | 0.5386            |
| M7 geometric-potential HG             | 0.7262         | 0.0797        | 0.0990               | 0.1591                 | 0.3759            |
| Current ray-traced HG                 | 0.7569         | 0.0654        | 0.0811               | 0.1125                 | 0.3014            |
| Compact attribute-enhanced HG         | 0.6874         | 0.0597        | 0.0968               | 0.1388                 | 0.3800            |
| Attribute-enhanced HG readout         | 0.6956         | 0.0639        | 0.0968               | 0.1393                 | 0.3793            |
| Attribute-enhanced HG + flat geometry | 0.7167         | 0.0688        | 0.0874               | 0.1221                 | 0.3587            |

## Short interpretation

- Best fixed-split total-HVAC RMSE: Current ray-traced HG (0.0795 percentage points).
- Best fixed-split peak-cooling RMSE: Current ray-traced HG (0.1137 percentage points).
- Best repeated Pareto F1: Current ray-traced HG (0.757 +/- 0.065).
- If the attribute-enhanced readout approaches or exceeds the current ray-traced HG, it supports the paper argument that geometry can be absorbed into hypergraph node and edge attributes instead of being treated as a separate external feature block.

## Feature counts

| feature_label                         | n_numeric_features | n_categorical_features |
| ------------------------------------- | ------------------ | ---------------------- |
| M1 flat geometry                      | 49                 | 2                      |
| M7 geometric-potential HG             | 73                 | 2                      |
| Current ray-traced HG                 | 97                 | 2                      |
| Compact attribute-enhanced HG         | 139                | 0                      |
| Attribute-enhanced HG readout         | 313                | 0                      |
| Attribute-enhanced HG + flat geometry | 362                | 2                      |

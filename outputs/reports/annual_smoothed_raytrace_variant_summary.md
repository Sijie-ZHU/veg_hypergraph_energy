# Annual-smoothed raytrace surrogate variant

## Purpose

This non-overwriting experiment tests whether annual-smoothed ray-tracing features improve the current representative-time ray-traced dynamic hypergraph. The new features summarize occupied solar hours, cooling/heating/transition seasons, and the no-tree baseline top 5% cooling-load hours.

## Fixed-split test RMSE

| feature_set                                    | feature_label                             | Cooling | Heating | Peak cooling | Total HVAC |
| ---------------------------------------------- | ----------------------------------------- | ------- | ------- | ------------ | ---------- |
| M1_flat_geometry                               | M1 flat geometry                          | 0.1263  | 0.5034  | 0.1732       | 0.1184     |
| M7_geometric_potential_hg                      | M7 geometric-potential HG                 | 0.0913  | 0.3395  | 0.1537       | 0.0892     |
| M8_current_raytrace_hg                         | Current M8 reference                      | 0.0848  | 0.2782  | 0.1137       | 0.0795     |
| annual_smoothed_raytrace_hg                    | Clean annual-smoothed ray-traced HG       | 0.0691  | 0.3478  | 0.0962       | 0.0617     |
| annual_smoothed_raytrace_only                  | Annual-smoothed raytrace only             | 0.1066  | 0.4074  | 0.1646       | 0.1021     |
| clean_current_plus_annual_smoothed_raytrace_hg | Clean representative + annual-smoothed HG | 0.0653  | 0.2748  | 0.1012       | 0.0606     |
| clean_representative_raytrace_hg               | Clean representative ray-traced HG        | 0.1085  | 0.3613  | 0.1279       | 0.1043     |

## Fixed-split Pareto consistency

| feature_label                             | pareto_precision | pareto_recall | pareto_f1 | n_pred_pareto |
| ----------------------------------------- | ---------------- | ------------- | --------- | ------------- |
| M1 flat geometry                          | 0.588            | 0.556         | 0.571     | 17            |
| M7 geometric-potential HG                 | 0.867            | 0.722         | 0.788     | 15            |
| Current M8 reference                      | 0.824            | 0.778         | 0.800     | 17            |
| Clean representative ray-traced HG        | 0.714            | 0.833         | 0.769     | 21            |
| Annual-smoothed raytrace only             | 0.727            | 0.889         | 0.800     | 22            |
| Clean annual-smoothed ray-traced HG       | 0.833            | 0.833         | 0.833     | 18            |
| Clean representative + annual-smoothed HG | 0.789            | 0.833         | 0.811     | 19            |

## Repeated-split Pareto consistency

| feature_label                             | pareto_f1_mean | pareto_f1_std | rmse_total_hvac_mean | rmse_peak_cooling_mean | rmse_heating_mean |
| ----------------------------------------- | -------------- | ------------- | -------------------- | ---------------------- | ----------------- |
| M1 flat geometry                          | 0.6758         | 0.0875        | 0.1126               | 0.1540                 | 0.5321            |
| M7 geometric-potential HG                 | 0.7125         | 0.0709        | 0.0995               | 0.1563                 | 0.3937            |
| Current M8 reference                      | 0.7564         | 0.0541        | 0.0830               | 0.1133                 | 0.3170            |
| Clean representative ray-traced HG        | 0.7292         | 0.0594        | 0.0874               | 0.1133                 | 0.3540            |
| Annual-smoothed raytrace only             | 0.7700         | 0.0736        | 0.0976               | 0.1491                 | 0.3588            |
| Clean annual-smoothed ray-traced HG       | 0.7916         | 0.0520        | 0.0630               | 0.0990                 | 0.3179            |
| Clean representative + annual-smoothed HG | 0.7865         | 0.0650        | 0.0624               | 0.0990                 | 0.2821            |

## Short interpretation

- Best fixed-split total-HVAC RMSE: Clean representative + annual-smoothed HG (0.0606 percentage points).
- Best fixed-split peak-cooling RMSE: Clean annual-smoothed ray-traced HG (0.0962 percentage points).
- Best repeated Pareto F1: Clean annual-smoothed ray-traced HG (0.792 +/- 0.052).

## Feature counts

| feature_label                             | n_numeric_features | n_categorical_features |
| ----------------------------------------- | ------------------ | ---------------------- |
| M1 flat geometry                          | 49                 | 2                      |
| M7 geometric-potential HG                 | 73                 | 2                      |
| Current M8 reference                      | 97                 | 2                      |
| Clean representative ray-traced HG        | 73                 | 2                      |
| Annual-smoothed raytrace only             | 135                | 0                      |
| Clean annual-smoothed ray-traced HG       | 184                | 2                      |
| Clean representative + annual-smoothed HG | 208                | 2                      |

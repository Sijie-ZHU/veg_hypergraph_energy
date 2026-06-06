# Heating-weighted raytrace variant

## Fixed-split test RMSE

| feature_set                | feature_label                    | Cooling | Heating | Peak cooling | Total HVAC |
| -------------------------- | -------------------------------- | ------- | ------- | ------------ | ---------- |
| M6_representative_raytrace | M6 representative ray-traced HG  | 0.0848  | 0.2782  | 0.1137       | 0.0795     |
| M7_annual_smoothed         | M7 annual-smoothed ray-traced HG | 0.0691  | 0.3478  | 0.0962       | 0.0617     |
| M7_heating_plus            | M7-heating+                      | 0.0674  | 0.3709  | 0.0982       | 0.0621     |
| M7_multiscale_heating_plus | M7 multi-scale heating+          | 0.0647  | 0.2801  | 0.0977       | 0.0615     |

## Fixed-split Pareto

| feature_set                | feature_label                    | pareto_precision | pareto_recall | pareto_f1 |
| -------------------------- | -------------------------------- | ---------------- | ------------- | --------- |
| M6_representative_raytrace | M6 representative ray-traced HG  | 0.824            | 0.778         | 0.800     |
| M7_annual_smoothed         | M7 annual-smoothed ray-traced HG | 0.833            | 0.833         | 0.833     |
| M7_heating_plus            | M7-heating+                      | 0.833            | 0.833         | 0.833     |
| M7_multiscale_heating_plus | M7 multi-scale heating+          | 0.789            | 0.833         | 0.811     |

## Repeated-split summary

| feature_label                    | pareto_f1_mean | pareto_f1_std | rmse_total_hvac_mean | rmse_peak_cooling_mean | rmse_heating_mean | rmse_heating_std |
| -------------------------------- | -------------- | ------------- | -------------------- | ---------------------- | ----------------- | ---------------- |
| M6 representative ray-traced HG  | 0.7545         | 0.0806        | 0.0846               | 0.1118                 | 0.3079            | 0.0554           |
| M7 annual-smoothed ray-traced HG | 0.7942         | 0.0608        | 0.0614               | 0.1024                 | 0.3123            | 0.0574           |
| M7-heating+                      | 0.7935         | 0.0642        | 0.0613               | 0.1044                 | 0.3127            | 0.0575           |
| M7 multi-scale heating+          | 0.7811         | 0.0759        | 0.0593               | 0.1015                 | 0.2783            | 0.0574           |

## Feature counts

| feature_set                | feature_label                    | n_numeric_features | n_categorical_features |
| -------------------------- | -------------------------------- | ------------------ | ---------------------- |
| M6_representative_raytrace | M6 representative ray-traced HG  | 97                 | 2                      |
| M7_annual_smoothed         | M7 annual-smoothed ray-traced HG | 184                | 2                      |
| M7_heating_plus            | M7-heating+                      | 265                | 2                      |
| M7_multiscale_heating_plus | M7 multi-scale heating+          | 289                | 2                      |

## Interpretation

- Best repeated heating RMSE: M7 multi-scale heating+ (0.2783 +/- 0.0574).

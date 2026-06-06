# Heating-solar-contribution raytrace variant

## Fixed-split test RMSE

| feature_set              | feature_label                          | Cooling | Heating | Peak cooling | Total HVAC |
| ------------------------ | -------------------------------------- | ------- | ------- | ------------ | ---------- |
| M7_annual_smoothed       | M7 annual-smoothed ray-traced HG       | 0.0691  | 0.3478  | 0.0962       | 0.0617     |
| M7_heating_load_plus     | M7 + heating-load-weighted winter HG   | 0.0674  | 0.3709  | 0.0982       | 0.0621     |
| M7_heating_solar_plus    | M7 + heating-solar-contribution HG     | 0.0668  | 0.3365  | 0.0977       | 0.0609     |
| M7_multiscale_solar_plus | M7 + representative + heating-solar HG | 0.0647  | 0.2841  | 0.0970       | 0.0602     |

## Fixed-split Pareto

| feature_set              | feature_label                          | pareto_precision | pareto_recall | pareto_f1 |
| ------------------------ | -------------------------------------- | ---------------- | ------------- | --------- |
| M7_annual_smoothed       | M7 annual-smoothed ray-traced HG       | 0.833            | 0.833         | 0.833     |
| M7_heating_load_plus     | M7 + heating-load-weighted winter HG   | 0.833            | 0.833         | 0.833     |
| M7_heating_solar_plus    | M7 + heating-solar-contribution HG     | 0.789            | 0.833         | 0.811     |
| M7_multiscale_solar_plus | M7 + representative + heating-solar HG | 0.789            | 0.833         | 0.811     |

## Repeated-split summary

| feature_label                          | pareto_f1_mean | pareto_f1_std | rmse_total_hvac_mean | rmse_peak_cooling_mean | rmse_heating_mean | rmse_heating_std |
| -------------------------------------- | -------------- | ------------- | -------------------- | ---------------------- | ----------------- | ---------------- |
| M7 annual-smoothed ray-traced HG       | 0.7982         | 0.0724        | 0.0623               | 0.0964                 | 0.3206            | 0.0442           |
| M7 + heating-load-weighted winter HG   | 0.7990         | 0.0822        | 0.0622               | 0.0973                 | 0.3215            | 0.0463           |
| M7 + heating-solar-contribution HG     | 0.8069         | 0.0712        | 0.0617               | 0.0978                 | 0.2926            | 0.0364           |
| M7 + representative + heating-solar HG | 0.7945         | 0.0733        | 0.0609               | 0.0977                 | 0.2799            | 0.0280           |

## Feature counts

| feature_set              | feature_label                          | n_numeric_features | n_categorical_features |
| ------------------------ | -------------------------------------- | ------------------ | ---------------------- |
| M7_annual_smoothed       | M7 annual-smoothed ray-traced HG       | 184                | 2                      |
| M7_heating_load_plus     | M7 + heating-load-weighted winter HG   | 265                | 2                      |
| M7_heating_solar_plus    | M7 + heating-solar-contribution HG     | 292                | 2                      |
| M7_multiscale_solar_plus | M7 + representative + heating-solar HG | 316                | 2                      |

## Interpretation

- Best repeated heating RMSE: M7 + representative + heating-solar HG (0.2799 +/- 0.0280).

# M7 plus heating_solar_top50

## Fixed-split test RMSE

| feature_label                    | Cooling | Heating | Peak cooling | Total HVAC |
| -------------------------------- | ------- | ------- | ------------ | ---------- |
| M7 + heating_solar_top50         | 0.0680  | 0.3629  | 0.0997       | 0.0616     |
| M7 annual-smoothed ray-traced HG | 0.0691  | 0.3478  | 0.0962       | 0.0617     |

## Fixed-split Pareto

| feature_set                 | feature_label                    | pareto_precision | pareto_recall | pareto_f1 |
| --------------------------- | -------------------------------- | ---------------- | ------------- | --------- |
| M7_annual_smoothed          | M7 annual-smoothed ray-traced HG | 0.8333           | 0.8333        | 0.8333    |
| M7_plus_heating_solar_top50 | M7 + heating_solar_top50         | 0.8235           | 0.7778        | 0.8000    |

## Repeated summary

| feature_label                    | rmse_heating_mean | rmse_heating_std | rmse_total_hvac_mean | rmse_peak_cooling_mean | pareto_f1_mean | pareto_f1_std |
| -------------------------------- | ----------------- | ---------------- | -------------------- | ---------------------- | -------------- | ------------- |
| M7 annual-smoothed ray-traced HG | 0.3287            | 0.0691           | 0.0590               | 0.0977                 | 0.7638         | 0.0673        |
| M7 + heating_solar_top50         | 0.3274            | 0.0684           | 0.0590               | 0.0991                 | 0.7730         | 0.0663        |

## Feature counts

| feature_set                 | feature_label                    | n_numeric_features | n_categorical_features |
| --------------------------- | -------------------------------- | ------------------ | ---------------------- |
| M7_annual_smoothed          | M7 annual-smoothed ray-traced HG | 184                | 2                      |
| M7_plus_heating_solar_top50 | M7 + heating_solar_top50         | 211                | 2                      |

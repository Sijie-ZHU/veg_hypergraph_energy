# Heating-solar threshold scan

## Fixed-split heating metrics

| model_label                      | n_numeric_features | RMSE   | MAE    | R2     | Top10Overlap |
| -------------------------------- | ------------------ | ------ | ------ | ------ | ------------ |
| M7 annual-smoothed ray-traced HG | 184                | 0.3478 | 0.2036 | 0.9837 | 0.9000       |
| M7 + total-window top50          | 211                | 0.3629 | 0.2074 | 0.9822 | 0.9000       |
| M7 + total-window top30          | 211                | 0.3825 | 0.2087 | 0.9803 | 0.8000       |
| M7 + south-window top50          | 211                | 0.3637 | 0.2141 | 0.9822 | 0.9000       |
| M7 + south-window top30          | 211                | 0.3384 | 0.2041 | 0.9846 | 1.0000       |

## Repeated summary

| model_label                      | rmse_heating_mean | rmse_heating_std | rmse_total_hvac_mean | rmse_peak_cooling_mean | pareto_f1_mean |
| -------------------------------- | ----------------- | ---------------- | -------------------- | ---------------------- | -------------- |
| M7 annual-smoothed ray-traced HG | 0.3171            | 0.0582           | 0.0611               | 0.0985                 | 0.7673         |
| M7 + total-window top50          | 0.3145            | 0.0574           | 0.0611               | 0.0995                 | 0.7816         |
| M7 + total-window top30          | 0.3151            | 0.0591           | 0.0610               | 0.0991                 | 0.7640         |
| M7 + south-window top50          | 0.3185            | 0.0611           | 0.0613               | 0.0990                 | 0.7730         |
| M7 + south-window top30          | 0.2868            | 0.0480           | 0.0603               | 0.0989                 | 0.7715         |

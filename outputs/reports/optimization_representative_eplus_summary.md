# EnergyPlus verification of optimization representatives

- Representative-role rows: 20.
- Unique layouts simulated: 13.
- Successful EnergyPlus runs: 13 / 13.
- Runtime: mean 76.7 s, median 76.6 s, max 115.5 s per unique layout.

## Best EnergyPlus-verified layouts

- Lowest total HVAC: O005225 (opt_16_east_west_near_005), N=16, total -3.822%, peak -4.814%, heating 12.112%.
- Lowest peak cooling: O005225 (opt_16_east_west_near_005), N=16, total -3.822%, peak -4.814%, heating 12.112%.
- Heating-preserving among representatives: O001332 (opt_4_south_limited_far_012), N=4, total -1.320%, peak -1.424%, heating 3.296%.

## Surrogate error on verified representative layouts

- Cooling MAE: 0.074 percentage points.
- Heating MAE: 0.228 percentage points.
- Total HVAC MAE: 0.077 percentage points.
- Peak cooling MAE: 0.131 percentage points.

## Output files

- Building results: `E:\能耗优化\veg_hypergraph_energy\outputs\tables\eplus_results_optimization_representatives.csv`
- Zone results: `E:\能耗优化\veg_hypergraph_energy\outputs\tables\eplus_zone_results_optimization_representatives.csv`
- Prediction comparison: `E:\能耗优化\veg_hypergraph_energy\outputs\tables\optimization_representative_prediction_vs_eplus.csv`
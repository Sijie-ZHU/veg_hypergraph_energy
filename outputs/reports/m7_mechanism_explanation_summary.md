# M7 mechanism and optimization explanation

## Feature importance by aggregation level
- Cooling: strongest group = Whole building window solar blocking indices (Delta RMSE=0.7868).
- Heating: strongest group = Whole building window solar blocking indices (Delta RMSE=2.8559).
- Total HVAC: strongest group = Whole building window solar blocking indices (Delta RMSE=0.7260).
- Peak cooling: strongest group = Whole building window solar blocking indices (Delta RMSE=0.7805).

## Facade mechanism
- Cooling: strongest facade group = South (Delta RMSE=0.0031).
- Heating: strongest facade group = South (Delta RMSE=0.3303).
- Total HVAC: strongest facade group = South (Delta RMSE=0.0022).
- Peak cooling: strongest facade group = East (Delta RMSE=0.0980).

## Time-group mechanism
- Cooling: strongest time group = Annual occupied (Delta RMSE=0.7034).
- Heating: strongest time group = Heating occupied (Delta RMSE=2.0964).
- Total HVAC: strongest time group = Annual occupied (Delta RMSE=0.6851).
- Peak cooling: strongest time group = Cooling occupied (Delta RMSE=0.5350).

## Tree-count marginal returns
- N=4: best-total reduction=2.28%, peak reduction=2.89%, heating penalty=5.06%.
- N=8: best-total reduction=3.21%, peak reduction=3.24%, heating penalty=13.41%.
- N=12: best-total reduction=3.88%, peak reduction=4.89%, heating penalty=11.09%.
- N=16: best-total reduction=4.08%, peak reduction=5.26%, heating penalty=12.21%.

Top marginal tree: P006 in Cost-balanced, total-HVAC benefit=0.436 pp, main path=South/annual_occupied_solar.

## Files
- outputs\tables\m7_incremental_feature_block_ablation.csv
- outputs\tables\m7_feature_group_importance.csv
- outputs\tables\m7_facade_mechanism_importance.csv
- outputs\tables\m7_zone_mechanism_importance.csv
- outputs\tables\m7_timegroup_mechanism_importance.csv
- outputs\tables\m7_floor_facade_zone_response.csv
- outputs\tables\m7_tree_count_marginal_returns.csv
- outputs\tables\m7_key_layout_tree_marginal_contributions.csv
- outputs\figures\nature_m7_mechanism_explanation.png
- outputs\figures\nature_m7_optimization_explanation.png
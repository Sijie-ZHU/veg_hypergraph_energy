# Wall-shading feature ablation

- Wall feature columns: 90.
- Wall absorptance proxy: 0.6.
- Wall sampling: 10 x 6 points per exterior wall, with fenestration rectangles excluded.

## Fixed-split test RMSE change from current M7

- Cooling: M7+Wall - M7 RMSE = -0.00233.
- Heating: M7+Wall - M7 RMSE = +0.01467.
- Total HVAC: M7+Wall - M7 RMSE = -0.00360.
- Peak cooling: M7+Wall - M7 RMSE = -0.00290.

## Pareto F1

- M7: F1=0.811, precision=0.789, recall=0.833.
- M7+Wall: F1=0.789, precision=0.750, recall=0.833.
- M7-noZone: F1=0.833, precision=0.833, recall=0.833.
- M7-noZone+Wall: F1=0.811, precision=0.789, recall=0.833.

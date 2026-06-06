# Window-position perturbation transfer scenario

## Scenario definition

- Total WWR, envelope, weather, schedules, zoning, HVAC assumptions, and candidate tree positions are unchanged.
- Only horizontal facade window-strip positions are perturbed.
- Maximum WWR deviation after perturbation: 0.00000000.
- Mean absolute window-centre shift: 2.376 m.
- Maximum absolute window-centre shift: 5.639 m.

## Dynamic hypergraph transfer

- The source-trained model is applied directly to the perturbed-window scenario without retraining or target-scenario calibration.
- Dynamic tree-window-zone-season hypergraph features are rebuilt after perturbing the window positions.
- Non-zero ray-traced hypergraph layouts: 540.
- Mean perturbed total hypergraph weight: 17.113.

## Optimization verification

- Fixed-N Pareto candidates: 148.
- Cross-N cost-aware Pareto candidates: 102.
- Representative layouts verified in EnergyPlus: 6.
- Cooling: MAE=0.084, RMSE=0.108.
- Heating: MAE=0.286, RMSE=0.423.
- Total HVAC: MAE=0.075, RMSE=0.096.
- Peak cooling: MAE=0.180, RMSE=0.240.

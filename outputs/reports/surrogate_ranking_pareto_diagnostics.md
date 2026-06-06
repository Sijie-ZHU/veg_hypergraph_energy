# Surrogate Ranking and Pareto Diagnostics

## Purpose

This diagnostic checks whether the LightGBM surrogate can support optimization, not only point prediction.
All ranking and Pareto calculations treat lower percentage change as better. The Pareto objective set is annual total HVAC change, peak cooling change, and heating change.

## Geometry + Dynamic Hypergraph on Random Test Set

- Cooling: Spearman rho=0.990, Top-5=0.80, Top-10=0.80, Top-20=0.90.
- Heating: Spearman rho=0.996, Top-5=0.80, Top-10=0.90, Top-20=0.90.
- Total HVAC: Spearman rho=0.990, Top-5=1.00, Top-10=0.90, Top-20=0.90.
- Peak cooling: Spearman rho=0.978, Top-5=1.00, Top-10=0.80, Top-20=0.90.

## Pareto Consistency

- Best test-set Pareto F1: position_vector, F1=0.813, precision=0.929, recall=0.722.
- Geometry + dynamic hypergraph: F1=0.788, precision=0.867, recall=0.722; true Pareto=18, predicted Pareto=15, matched=13.

## Predicted-Best Regret on Random Test Set

- Cooling: predicted-best layout L0474 has true rank 2 with regret 0.112 percentage points.
- Heating: predicted-best layout L0180 has true rank 1 with regret 0.000 percentage points.
- Total HVAC: predicted-best layout L0474 has true rank 2 with regret 0.037 percentage points.
- Peak cooling: predicted-best layout L0474 has true rank 1 with regret 0.000 percentage points.

## Decision

The geometry + dynamic hypergraph LightGBM is suitable as the first optimization surrogate. It should be used to screen candidate layouts, followed by EnergyPlus re-simulation of selected Pareto representatives.

## Output Files

- `outputs/tables/surrogate_topk_ranking_diagnostics.csv`
- `outputs/tables/surrogate_pareto_consistency.csv`
- `outputs/tables/surrogate_best_layout_consistency.csv`
- `outputs/figures/surrogate_top10_overlap_heatmap.png`
- `outputs/figures/surrogate_pareto_consistency.png`

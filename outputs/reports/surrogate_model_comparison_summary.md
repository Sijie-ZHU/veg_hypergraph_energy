# Surrogate Model Comparison

## Comparison Design

All models use the same LightGBM regressor and the same stratified split. The comparison varies only the input representation.

## Key Results

- Best Total HVAC prediction: M8 Ray-traced dynamic hypergraph, RMSE=0.080, R2=0.984.
- Best peak-cooling prediction: M8 Ray-traced dynamic hypergraph, RMSE=0.114, R2=0.980.
- Best Pareto consistency: M8 Ray-traced dynamic hypergraph, Pareto F1=0.746.
- Final recommended representation: M8 Ray-traced dynamic hypergraph, Total HVAC RMSE=0.080, Peak cooling RMSE=0.114.

## Dynamic Hypergraph Contribution

- Compared with M0 conventional layout features, M8 reduces RMSE by 46.7% for cooling, 66.2% for heating, 44.9% for total HVAC, and 52.5% for peak cooling.
- Adding dynamic hypergraph features to conventional features improves Total HVAC RMSE from 0.144 to 0.097.

## Interpretation

Conventional layout features form the primary literature-style baseline. Fixed candidate-position encoding is retained as a strong site-specific baseline, but it is not transferable beyond this candidate-point system. Dynamic hypergraph-informed representations provide stronger physical interpretability, lower prediction error, and the strongest repeated-split Pareto-set consistency.

## Output Files

- `outputs/tables/surrogate_model_comparison_prediction_table.csv`
- `outputs/tables/surrogate_model_comparison_prediction_table.md`
- `outputs/tables/surrogate_model_comparison_optimization_table.csv`
- `outputs/tables/surrogate_model_comparison_optimization_table.md`
- `outputs/tables/surrogate_model_comparison_improvement_table.csv`
- `outputs/figures/surrogate_model_comparison_rmse.png`
- `outputs/figures/surrogate_model_comparison_optimization.png`

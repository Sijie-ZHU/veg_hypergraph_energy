# Representative model comparison

## Recommended model set

The exploratory model space is reduced to eight representative models. The set keeps the comparison interpretable: conventional layout baselines, a fixed-position strong baseline, static and dynamic hypergraph ablations, a low-cost geometric-potential hypergraph, representative-time ray tracing, and the final annual-smoothed ray-traced dynamic hypergraph.

| model_id | model                                         | model_group            | n_numeric_features | n_categorical_features | purpose                                                                                                                       |
| -------- | --------------------------------------------- | ---------------------- | ------------------ | ---------------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| M0       | Conventional layout descriptors               | Traditional baseline   | 8                  | 2                      | Tests simple tree counts, facade counts, near/far counts, and categorical layout labels.                                      |
| M1       | Geometry-enhanced layout descriptors          | Traditional baseline   | 49                 | 2                      | Strong conventional baseline using tree centroid, spread, corner counts, facade entropy, and simple potential indices.        |
| M2       | Fixed candidate-position encoding             | Site-specific baseline | 68                 | 0                      | Strong but non-transferable 0/1 encoding for every candidate planting point.                                                  |
| M3       | Static hypergraph descriptors                 | Hypergraph ablation    | 18                 | 0                      | Tests tree-window-facade-zone hypergraph weights without time-group dynamics.                                                 |
| M4       | Dynamic hypergraph descriptors                | Hypergraph ablation    | 24                 | 0                      | Tests dynamic hypergraph weights without explicit layout-geometry descriptors.                                                |
| M5       | Geometric-potential dynamic hypergraph        | Low-cost hypergraph    | 73                 | 2                      | Uses geometric-potential dynamic HG weights plus layout attributes; no ray tracing.                                           |
| M6       | Representative ray-traced dynamic hypergraph  | Ray-traced hypergraph  | 97                 | 2                      | Uses representative-time overlap ray tracing with layout attributes.                                                          |
| M7       | Annual-smoothed ray-traced dynamic hypergraph | Ray-traced hypergraph  | 211                | 2                      | Uses layout attributes, annual-smoothed occupied/peak ray tracing, and one heating-sensitive south-window winter solar group. |

## Main numerical comparison

The main comparison uses the mean of 30 stratified repeated splits. Fixed-split values are retained below as a reproducible reference.

| model_id | model                                         | Total HVAC RMSE | Peak cooling RMSE | Heating RMSE | Pareto F1 mean | Pareto F1 std |
| -------- | --------------------------------------------- | --------------- | ----------------- | ------------ | -------------- | ------------- |
| M0       | Conventional layout descriptors               | 0.147           | 0.219             | 0.923        | 0.609          | 0.070         |
| M1       | Geometry-enhanced layout descriptors          | 0.114           | 0.156             | 0.564        | 0.682          | 0.089         |
| M2       | Fixed candidate-position encoding             | 0.208           | 0.255             | 0.994        | 0.645          | 0.075         |
| M3       | Static hypergraph descriptors                 | 0.124           | 0.202             | 0.577        | 0.655          | 0.070         |
| M4       | Dynamic hypergraph descriptors                | 0.118           | 0.204             | 0.601        | 0.645          | 0.081         |
| M5       | Geometric-potential dynamic hypergraph        | 0.099           | 0.154             | 0.385        | 0.696          | 0.082         |
| M6       | Representative ray-traced dynamic hypergraph  | 0.082           | 0.110             | 0.308        | 0.740          | 0.067         |
| M7       | Annual-smoothed ray-traced dynamic hypergraph | 0.060           | 0.097             | 0.282        | 0.797          | 0.056         |

## Fixed-split reference

| model_id | model                                         | Fixed Total HVAC RMSE | Fixed Peak cooling RMSE | Fixed Heating RMSE | Fixed Pareto F1 |
| -------- | --------------------------------------------- | --------------------- | ----------------------- | ------------------ | --------------- |
| M0       | Conventional layout descriptors               | 0.144                 | 0.240                   | 0.822              | 0.600           |
| M1       | Geometry-enhanced layout descriptors          | 0.118                 | 0.173                   | 0.503              | 0.571           |
| M2       | Fixed candidate-position encoding             | 0.236                 | 0.254                   | 1.128              | 0.813           |
| M3       | Static hypergraph descriptors                 | 0.125                 | 0.211                   | 0.635              | 0.703           |
| M4       | Dynamic hypergraph descriptors                | 0.110                 | 0.204                   | 0.589              | 0.718           |
| M5       | Geometric-potential dynamic hypergraph        | 0.089                 | 0.154                   | 0.340              | 0.788           |
| M6       | Representative ray-traced dynamic hypergraph  | 0.080                 | 0.114                   | 0.278              | 0.800           |
| M7       | Annual-smoothed ray-traced dynamic hypergraph | 0.063                 | 0.098                   | 0.338              | 0.811           |

## Interpretation

- Best repeated total-HVAC RMSE: M7 (Annual-smoothed ray-traced dynamic hypergraph), 0.060 percentage points.
- Best repeated peak-cooling RMSE: M7 (Annual-smoothed ray-traced dynamic hypergraph), 0.097 percentage points.
- Best repeated Pareto F1: M7 (Annual-smoothed ray-traced dynamic hypergraph), 0.797 +/- 0.056.
- The annual-smoothed ray-traced dynamic hypergraph is retained as the final proposed model because it does not use the M5 geometric-potential weights and gives the best overall performance among the paper-facing models.

## Files

- outputs/tables/representative_model_comparison_summary_table.csv
- outputs/figures/representative_model_comparison.png/pdf/svg/tiff

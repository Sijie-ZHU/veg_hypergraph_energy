# Hypergraph Data Construction Summary

## Scope

- Version: cumulative geometric-potential dynamic hypergraph.
- Layouts: 618
- Nodes: 171 ({'tree': 68, 'window': 78, 'facade': 4, 'zone': 15, 'time_group': 6})
- Static window-facade-zone edges: 78
- Candidate tree-window-time potential edges: 3292
- Active layout dynamic hyperedges: 287715

## Node Types

- Tree nodes: candidate planting positions.
- Window nodes: EnergyPlus fenestration surfaces, mapped to parent facade and thermal zone.
- Facade nodes: South, East, West, North.
- Zone nodes: perimeter and core thermal zones extracted from the IDF.
- Time-group nodes: aggregated seasonal/diurnal groups used for dynamic hyperedges.

## Dynamic Hyperedge Definition

`{tree_i, window_j, facade_k, zone_m, time_g}`

The first-version edge weight is:

`window_area * geometric_factor * orientation_time_factor * (1 - tau) * SHGC`

where `geometric_factor = lateral_alignment * distance_factor * vertical_reach_factor`.
The main layout-level feature uses cumulative geometric potential. As a sensitivity output, active trees that influence the same window and time group are also saturation-corrected with

`g_union = 1 - product_i(1 - g_i)`

rather than simple summation. This saturation-corrected weight is retained for comparison but is not used as the main surrogate feature.
The main weight is a proxy for cumulative shading importance and is intended to be replaced or calibrated by hourly ray tracing later.

## Highest Total Potential-Weight Layouts

- L0025 (clustered_southwest_12), N=12, hyperedges=720, total_weight=639.964
- L0012 (south_west_12), N=12, hyperedges=705, total_weight=627.457
- L0547 (random_16_south_west_near_2), N=16, hyperedges=882, total_weight=561.668
- L0031 (low_south_12), N=12, hyperedges=687, total_weight=544.695
- L0546 (random_16_south_west_near_1), N=16, hyperedges=831, total_weight=537.301

## Weight-Energy Sanity Correlations

- total_weight vs annual_total_hvac_kwh_pct_change: Pearson r=-0.942
- weight_time_cooling_daytime vs annual_cooling_kwh_pct_change: Pearson r=-0.965
- weight_time_peak_cooling_hours vs peak_cooling_kw_pct_change: Pearson r=-0.828
- weight_time_heating_daytime vs annual_heating_kwh_pct_change: Pearson r=+0.958
- weight_time_winter_sunny_hours vs annual_heating_kwh_pct_change: Pearson r=+0.969
- weight_facade_south vs annual_heating_kwh_pct_change: Pearson r=+0.921
- weight_facade_west vs peak_cooling_kw_pct_change: Pearson r=-0.672

## Key Files

- `data/hypergraph/hypergraph_nodes.csv`
- `data/hypergraph/hypergraph_static_edges.csv`
- `data/hypergraph/window_facade_zone_mapping.csv`
- `data/hypergraph/tree_window_time_potential_edges.csv`
- `data/hypergraph/layout_tree_activation.csv`
- `data/hypergraph/layout_dynamic_hyperedges.csv`
- `data/hypergraph/layout_hyperedge_summary.csv`
- `data/hypergraph/hypergraph_metadata.json`

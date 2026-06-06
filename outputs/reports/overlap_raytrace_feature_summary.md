# Layout-level overlap raytrace features

- Multi-tree overlap is handled at the layout-window-sample level.
- Each selected tree is counted at most once along a ray.
- Combined attenuation uses 1 - tree_tau ** hit_tree_count.
- Layouts summarized: 618.
- Feature columns: 24.

## Additive-to-overlap correction by tree number

- N=0: additive-minus-tree-overlap mean=0.00% (median=0.00%, min=0.00%, max=0.00%).
- N=4: additive-minus-tree-overlap mean=-37.16% (median=-35.51%, min=-77.46%, max=-26.91%).
- N=8: additive-minus-tree-overlap mean=-34.90% (median=-35.24%, min=-51.48%, max=0.00%).
- N=12: additive-minus-tree-overlap mean=-34.22% (median=-34.80%, min=-42.80%, max=-16.56%).
- N=16: additive-minus-tree-overlap mean=-33.83% (median=-34.26%, min=-42.39%, max=-23.62%).

## Files

- data/raytrace_hypergraph/layout_overlap_tree_raytrace_summary.csv
- data/raytrace_hypergraph/layout_overlap_tree_raytrace_zone_time_summary.csv
- data/raytrace_hypergraph/overlap_tree_raytrace_diagnostics_by_n.csv

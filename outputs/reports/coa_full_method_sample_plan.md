# CoA full-method sample plan

This dataset is for application validation on the CoA complex office prototype.
Mechanism-oriented typical layouts are intentionally omitted; the dataset uses stratified random layouts only.

- Candidate tree positions: 58.
- Total layouts including no-tree baseline: 601.
- Sample types: {'random_stratified': 600, 'baseline': 1}.
- Layout count by tree number: {0: 1, 4: 150, 8: 150, 12: 150, 16: 150}.
- Distance strata: {'far': 200, 'mixed': 200, 'near': 200}.
- Local-orientation strata: {'corner_included': 120, 'east_west_included': 120, 'high_diversity': 120, 'orientation_free': 120, 'solar_balanced': 120}.
- Geometry context is not forced as an equal stratum; mean context descriptors: {'n_outer_envelope': 6.687, 'n_recess': 0.517, 'n_outer_corner': 2.797, 'has_recess': 0.42, 'has_corner': 0.908}.
- Local-orientation soft balance: min groups 2/3/4 for N=4/8/12-16, side-orientation coverage for N>=8.
- Mean local-orientation counts by tree number: {4: {'n_local_south': 0.873, 'n_local_north': 0.907, 'n_local_east': 0.6, 'n_local_west': 0.58, 'n_local_corner': 1.04, 'local_orientation_entropy': 0.652}, 8: {'n_local_south': 1.807, 'n_local_north': 1.627, 'n_local_east': 1.173, 'n_local_west': 1.22, 'n_local_corner': 2.173, 'local_orientation_entropy': 0.849}, 12: {'n_local_south': 2.733, 'n_local_north': 2.547, 'n_local_east': 1.7, 'n_local_west': 1.613, 'n_local_corner': 3.407, 'local_orientation_entropy': 0.897}, 16: {'n_local_south': 3.78, 'n_local_north': 3.607, 'n_local_east': 2.027, 'n_local_west': 2.02, 'n_local_corner': 4.567, 'local_orientation_entropy': 0.91}}.
- Estimated sequential EnergyPlus time at 92 s/run: 15.36 h.

Next stages:

1. Run all IDFs with EnergyPlus and extract annual cooling/heating/total/peak results.
2. Build CoA-specific ray-traced dynamic hypergraph features from the geometry-band candidates.
3. Train the CoA surrogate and screen a larger optimization candidate pool.
4. Re-simulate representative optimized layouts with EnergyPlus.

Candidate file: `E:\能耗优化\veg_hypergraph_energy\data\complex_geometry\coa_full_method\coa_full_candidate_positions.csv`
Layout file: `E:\能耗优化\veg_hypergraph_energy\data\complex_geometry\coa_full_method\coa_full_layout_samples.csv`
IDF manifest: `E:\能耗优化\veg_hypergraph_energy\outputs\tables\coa_full_idf_manifest.csv`
Run plan: `E:\能耗优化\veg_hypergraph_energy\outputs\tables\coa_full_run_plan.csv`

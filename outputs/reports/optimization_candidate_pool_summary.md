# Surrogate-screened optimization candidate pool

- Feature representation: M7 annual-smoothed ray-traced dynamic hypergraph.
- Added M7 winter group: heating_solar_south_top30.
- Candidate-pool strata: 4 tree-count levels x 8 orientation patterns x 3 distance patterns x 60 requested repeats.
- Generated candidate layouts: 5760.
- Incomplete strata due to exhausted unique legal layouts: 0.
- Fixed-N Pareto layouts: 123.
- Cost-aware cross-N Pareto layouts: 109.

## Best predicted candidates

- Minimum total HVAC: O005225 (opt_16_east_west_near_005), N=16, total HVAC -4.080%, peak cooling -5.257%, heating 12.214%.
- Minimum peak cooling: O005225 (opt_16_east_west_near_005), N=16, total HVAC -4.080%, peak cooling -5.257%, heating 12.214%.

## Representative layouts selected for EnergyPlus verification

- fixed_N_4 / minimum_total_hvac: O000013 (opt_4_west_dominant_near_013), N=4, total -2.284%, peak -2.894%, heating 5.060%, positions P017;P018;P027;P030.
- fixed_N_4 / minimum_peak_cooling: O000013 (opt_4_west_dominant_near_013), N=4, total -2.284%, peak -2.894%, heating 5.060%, positions P017;P018;P027;P030.
- fixed_N_4 / heating_preserving: O001332 (opt_4_south_limited_far_012), N=4, total -1.362%, peak -1.428%, heating 3.357%, positions P045;P063;P065;P068.
- fixed_N_4 / balanced_energy_peak_heating: O000366 (opt_4_east_dominant_near_006), N=4, total -2.034%, peak -2.646%, heating 4.237%, positions P018;P020;P031;P041.
- fixed_N_8 / minimum_total_hvac: O002166 (opt_8_south_west_near_006), N=8, total -3.212%, peak -3.240%, heating 13.413%, positions P001;P004;P006;P007;P019;P028;P029;P031.
- fixed_N_8 / minimum_peak_cooling: O001807 (opt_8_east_dominant_near_007), N=8, total -2.729%, peak -3.845%, heating 5.767%, positions P017;P018;P021;P028;P029;P037;P054;P067.
- fixed_N_8 / heating_preserving: O002770 (opt_8_south_limited_far_010), N=8, total -1.705%, peak -1.919%, heating 3.963%, positions P034;P045;P048;P049;P052;P060;P061;P066.
- fixed_N_8 / balanced_energy_peak_heating: O001807 (opt_8_east_dominant_near_007), N=8, total -2.729%, peak -3.845%, heating 5.767%, positions P017;P018;P021;P028;P029;P037;P054;P067.
- fixed_N_12 / minimum_total_hvac: O003274 (opt_12_east_dominant_near_034), N=12, total -3.876%, peak -4.890%, heating 11.093%, positions P001;P006;P016;P018;P019;P021;P022;P023;P028;P029;P030;P041.
- fixed_N_12 / minimum_peak_cooling: O003807 (opt_12_east_west_near_027), N=12, total -3.798%, peak -4.942%, heating 9.964%, positions P005;P007;P012;P017;P018;P019;P021;P027;P028;P031;P032;P055.
- fixed_N_12 / heating_preserving: O003876 (opt_12_east_west_far_036), N=12, total -2.223%, peak -2.831%, heating 4.263%, positions P021;P026;P032;P035;P036;P045;P046;P049;P064;P065;P066;P068.
- fixed_N_12 / balanced_energy_peak_heating: O003291 (opt_12_east_dominant_near_051), N=12, total -3.222%, peak -4.499%, heating 6.815%, positions P010;P017;P019;P020;P021;P029;P030;P031;P048;P054;P061;P068.
- fixed_N_16 / minimum_total_hvac: O005225 (opt_16_east_west_near_005), N=16, total -4.080%, peak -5.257%, heating 12.214%, positions P004;P005;P017;P018;P019;P020;P022;P029;P031;P032;P033;P034;P037;P061;P065;P066.
- fixed_N_16 / minimum_peak_cooling: O005225 (opt_16_east_west_near_005), N=16, total -4.080%, peak -5.257%, heating 12.214%, positions P004;P005;P017;P018;P019;P020;P022;P029;P031;P032;P033;P034;P037;P061;P065;P066.
- fixed_N_16 / heating_preserving: O005676 (opt_16_south_limited_far_036), N=16, total -2.558%, peak -3.108%, heating 5.272%, positions P016;P024;P026;P029;P032;P034;P036;P043;P045;P048;P049;P051;P061;P062;P067;P068.
- fixed_N_16 / balanced_energy_peak_heating: O005630 (opt_16_south_limited_near_050), N=16, total -3.425%, peak -4.718%, heating 7.305%, positions P016;P018;P019;P020;P022;P024;P026;P030;P031;P037;P039;P041;P043;P057;P061;P062.
- cost_aware / minimum_tree_count_then_total: O000013 (opt_4_west_dominant_near_013), N=4, total -2.284%, peak -2.894%, heating 5.060%, positions P017;P018;P027;P030.
- cost_aware / minimum_total_hvac: O005225 (opt_16_east_west_near_005), N=16, total -4.080%, peak -5.257%, heating 12.214%, positions P004;P005;P017;P018;P019;P020;P022;P029;P031;P032;P033;P034;P037;P061;P065;P066.
- cost_aware / minimum_peak_cooling: O005225 (opt_16_east_west_near_005), N=16, total -4.080%, peak -5.257%, heating 12.214%, positions P004;P005;P017;P018;P019;P020;P022;P029;P031;P032;P033;P034;P037;P061;P065;P066.
- cost_aware / balanced_with_tree_count: O001807 (opt_8_east_dominant_near_007), N=8, total -2.729%, peak -3.845%, heating 5.767%, positions P017;P018;P021;P028;P029;P037;P054;P067.

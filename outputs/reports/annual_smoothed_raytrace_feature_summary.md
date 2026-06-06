# Annual-smoothed overlap raytrace features

- Layouts summarized: 618.
- Feature columns: 135.
- Absolute columns are blocked beam-solar weights multiplied by the month-hour occurrence count.
- Ratio columns divide the blocked weight by the available beam-solar weight for the same facade or zone group.
- Peak cooling top 5% is derived from the no-tree baseline EnergyPlus SQL and then compressed to weighted month-hour bins.

## Time-group summary

- annual_occupied_solar: 136 representative month-hour bins, 2927 actual hours, months=1,2,3,4,5,6,7,8,9,10,11,12.
- cooling_occupied_solar: 48 representative month-hour bins, 1037 actual hours, months=6,7,8,9.
- heating_occupied_solar: 53 representative month-hour bins, 1132 actual hours, months=1,2,3,11,12.
- peak_cooling_top5: 37 representative month-hour bins, 169 actual hours, months=5,6,7,8,9.
- transition_occupied_solar: 35 representative month-hour bins, 758 actual hours, months=4,5,10.

## Files

- data/raytrace_hypergraph/layout_annual_smoothed_overlap_raytrace_summary.csv
- data/raytrace_hypergraph/annual_smoothed_raytrace_time_groups.csv

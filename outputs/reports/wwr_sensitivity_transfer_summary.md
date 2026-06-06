# WWR transfer sensitivity test

## Scenario definition

- Source scenario: WWR=40%, used to train the proposed M8 surrogate.
- Target scenarios: WWR=25% and WWR=60%.
- Envelope constructions, weather file, schedules, zoning, HVAC assumptions, and candidate tree positions are unchanged.
- For each target scenario, windows are rebuilt and the overlap-aware tree-window-zone-season dynamic hypergraph is recomputed.

## WWR check

- WWR25: maximum absolute facade WWR error = 0.00000001.
- WWR60: maximum absolute facade WWR error = 0.00000001.

## No-tree baseline response

- WWR25: cooling -5.96%, heating +3.20%, total HVAC -5.78%, peak cooling -9.26% relative to WWR40.
- WWR60: cooling +7.76%, heating +3.80%, total HVAC +7.69%, peak cooling +11.37% relative to WWR40.

## Few-shot calibration

- WWR25 Cooling: zero RMSE=0.447, few-shot LOO RMSE=0.076, affine y=0.540+1.039x.
- WWR25 Heating: zero RMSE=1.161, few-shot LOO RMSE=0.338, affine y=-0.867+0.965x.
- WWR25 Total HVAC: zero RMSE=0.446, few-shot LOO RMSE=0.056, affine y=0.458+1.006x.
- WWR25 Peak cooling: zero RMSE=0.513, few-shot LOO RMSE=0.105, affine y=0.333+0.935x.
- WWR60 Cooling: zero RMSE=0.584, few-shot LOO RMSE=0.206, affine y=-0.230+1.098x.
- WWR60 Heating: zero RMSE=1.496, few-shot LOO RMSE=1.171, affine y=1.020+0.831x.
- WWR60 Total HVAC: zero RMSE=0.611, few-shot LOO RMSE=0.166, affine y=-0.107+1.158x.
- WWR60 Peak cooling: zero RMSE=0.308, few-shot LOO RMSE=0.230, affine y=-0.443+0.935x.

## Optimization verification

- WWR25 Cooling: zero MAE=0.380, few-shot MAE=0.078; zero RMSE=0.397, few-shot RMSE=0.102.
- WWR25 Heating: zero MAE=1.138, few-shot MAE=0.318; zero RMSE=1.174, few-shot RMSE=0.334.
- WWR25 Total HVAC: zero MAE=0.387, few-shot MAE=0.078; zero RMSE=0.398, few-shot RMSE=0.106.
- WWR25 Peak cooling: zero MAE=0.333, few-shot MAE=0.242; zero RMSE=0.383, few-shot RMSE=0.318.
- WWR60 Cooling: zero MAE=0.691, few-shot MAE=0.432; zero RMSE=0.884, few-shot RMSE=0.504.
- WWR60 Heating: zero MAE=1.267, few-shot MAE=0.394; zero RMSE=1.637, few-shot RMSE=0.551.
- WWR60 Total HVAC: zero MAE=0.714, few-shot MAE=0.393; zero RMSE=0.888, few-shot RMSE=0.449.
- WWR60 Peak cooling: zero MAE=0.598, few-shot MAE=0.609; zero RMSE=0.701, few-shot RMSE=0.697.

## Verified representative layouts

- WWR25 Heating-preserving: O000148 (opt_4_west_dominant_mixed_028), N=4, total=-1.166%, peak=-1.316%, heating=2.453%.
- WWR25 Low-tree efficient: O000600 (opt_4_south_west_near_060), N=4, total=-1.670%, peak=-1.797%, heating=5.416%.
- WWR25 Peak/tree efficient: O000726 (opt_4_east_west_near_006), N=4, total=-1.675%, peak=-2.413%, heating=3.153%.
- WWR25 Cost-balanced: O001994 (opt_8_east_west_near_014), N=8, total=-2.092%, peak=-2.952%, heating=4.275%.
- WWR25 Peak optimum: O003783 (opt_16_west_dominant_near_003), N=16, total=-3.043%, peak=-4.254%, heating=7.073%.
- WWR25 Total optimum: O004730 (opt_16_balanced_near_050), N=16, total=-3.468%, peak=-4.071%, heating=12.537%.
- WWR60 Low-tree efficient: O000219 (opt_4_south_dominant_near_039), N=4, total=-3.056%, peak=-2.826%, heating=8.227%.
- WWR60 Heating-preserving: O000433 (opt_4_east_dominant_far_013), N=4, total=-2.289%, peak=-2.311%, heating=4.113%.
- WWR60 Peak/tree efficient: O000771 (opt_4_east_west_near_051), N=4, total=-2.928%, peak=-3.568%, heating=5.285%.
- WWR60 Cost-balanced: O001286 (opt_8_west_dominant_near_026), N=8, total=-3.762%, peak=-4.330%, heating=7.085%.
- WWR60 Total optimum: O003789 (opt_16_west_dominant_near_009), N=16, total=-5.994%, peak=-6.214%, heating=17.371%.
- WWR60 Peak optimum: O004558 (opt_16_east_west_near_058), N=16, total=-5.774%, peak=-6.734%, heating=13.600%.

## Pareto pool sizes

- WWR25: fixed-N Pareto=119, cross-N cost-aware Pareto=103.
- WWR60: fixed-N Pareto=167, cross-N cost-aware Pareto=120.

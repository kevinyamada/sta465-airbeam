# Missing-setting forecasts on campus walks

Before running this comparison, keep the December 11 predictions fixed. A prior check found that 12,124 provisional predictions fell outside the two conditional estimates. A separate regression fitted to unlabelled observations can represent different sampling conditions. The two conditional fits are uncertain, so they do not guarantee physical lower or upper limits.

Test one rule with no fitted threshold. For an unknown setting, move the provisional estimate to the closest endpoint only if it falls outside the interval between indoor and outdoor predictions. Leave supplied settings alone. Report the actual supplied setting as a benchmark. Exclude all instructor and reserved dates and use only earlier training dates for the seven October discovery dates. Retain all spikes. Check row-order invariance and reproduce the original masked and supplied error values before comparing.

Primary comparisons use mean daily RMSE, pooled RMSE and pooled MAE. A useful lead must lower all three across all rows and on the subset within 100 metres of a release coordinate in the same Toronto hour of day. Require at least four days for the subset and improved daily RMSE after each single-date omission. Examine performance separately by setting for possible harms. Coverage is a descriptive check using only coordinates and clock hours. The locations of the released walks never enter training.

No model change follows from these previously studied dates. A positive result would require new labelled days. Reproduce from the project root in VS Code with `python experiments/factor_screen/setting_bounds.py`.

## Results

The bounded forecast met the pre-specified criteria for further study. Keep the existing prediction file. The same seven October development dates have informed earlier work, the instructor settings are pending and the size of the benefit varied across days.

| October rows | Policy | Mean daily RMSE | Pooled RMSE | Pooled MAE | Within ±2 µg/m³ |
| --- | --- | ---: | ---: | ---: | ---: |
| All 34,388 | Hidden | 3.716 | 3.957 | 2.329 | 55.8% |
| All 34,388 | Bounded | 3.179 | 3.551 | 1.886 | 68.3% |
| All 34,388 | Supplied | 3.183 | 3.575 | 1.859 | 65.4% |
| Nearby at same hour, 9,504 | Hidden | 3.158 | 3.406 | 2.249 | 64.5% |
| Nearby at same hour, 9,504 | Bounded | 2.475 | 2.625 | 1.947 | 61.6% |
| Nearby at same hour, 9,504 | Supplied | 2.476 | 2.547 | 1.967 | 58.5% |

All errors are in µg/m³. Daily RMSE weights each day equally. Pooled scores weight every reading equally, including repeated seconds. The ±2 threshold is descriptive. The course scoring rule and instructor PM2.5 values are unknown.

The rule improved daily RMSE on five of seven dates overall. Within the nearby subset it improved only three, with large gains on October 5 and 10 and fewer readings within ±2. Removing any single date still reduced mean daily RMSE overall and on the nearby subset. For the five dates with indoor data, mean daily indoor RMSE increased from 10.081 to 10.452 even as pooled indoor MAE decreased. When settings are supplied, they remain the appropriate model input.

Of the 15,937 release points, 9,830 had a labelled October reading within 100 m at the same local hour of day. This matches neither season nor ambient conditions. These counts describe geographic and clock overlap only. No matching class outcome entered a target prediction. A useful next check on genuinely new dates would compare this rule with probability weighting on missing labels and report indoor and outdoor results separately.

The [folds](folds.csv) record cutoffs and counts. The [daily scores](daily.csv) retain error tails and setting subgroups. The [summary](summary.csv) includes leave-one-date-out sensitivity and [coverage](coverage.json) records matched counts. The program verified the released file digest, shuffled input replay and both reference policies on every day.

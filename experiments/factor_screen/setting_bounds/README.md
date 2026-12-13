# Missing-setting forecasts on campus walks

Before running this comparison, keep the December 11 predictions fixed. A prior check found that 12,124 provisional predictions fell outside the two conditional estimates. A separate regression fitted to unlabelled observations can represent different sampling conditions. The two conditional fits are uncertain, so they do not guarantee physical lower or upper limits.

Test one rule with no fitted threshold. For an unknown setting, move the provisional estimate to the closest endpoint only if it falls outside the interval between indoor and outdoor predictions. Leave supplied settings alone. Report the actual supplied setting as a benchmark. Exclude all instructor and reserved dates and use only earlier training dates for the seven October discovery dates. Retain all spikes. Check row-order invariance and reproduce the original masked and supplied error values before comparing.

Primary comparisons use mean daily RMSE, pooled RMSE and pooled MAE. A useful lead must lower all three across all rows and on the subset within 100 metres of a release coordinate in the same Toronto hour of day. Require at least four days for the subset and improved daily RMSE after each single-date omission. Examine performance separately by setting for possible harms. Coverage is a descriptive check using only coordinates and clock hours. The locations of the released walks never enter training.

No model change follows from these previously studied dates. A positive result would require new labelled days. Reproduce from the project root in VS Code with `python experiments/factor_screen/setting_bounds.py`.

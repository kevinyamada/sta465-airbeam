# Do local emission sources improve campus PM2.5 predictions?

Historical intersection traffic counts gave a small outdoor improvement on both development checks. Restaurant proximity and proximity to the St. George Street food-truck corridor increased outdoor error. Keep the existing competition scorer. The seven previously inspected later dates were excluded from this experiment.

![Outdoor sampling, food-premises locations, intersections and the St. George Street corridor](campus.png)

| Outdoor mean daily RMSE (µg/m³) | One date held out | Three-date blocks |
| --- | ---: | ---: |
| Original | 3.509 | 3.439 |
| Traffic | 3.490 | 3.407 |
| Restaurants | 3.516 | 3.442 |
| Truck corridor | 3.534 | 3.474 |
| All three | 3.563 | 3.499 |

We retained the original spatial ridge model and its station fallback. Each comparison added outdoor predictors with the same ridge penalty. Indoor predictions came from the original model. Each of the 19 development dates with labelled cells counted equally. Across both settings, the traffic model scored 3.237 versus 3.232 when a single date was held out and 3.162 versus 3.180 on the three-date blocks. [Daily results](daily.csv)

The broader campus window contained 427 unique coordinates for likely restaurant kitchens identified by establishment name and 268 intersections with historical traffic counts. Source records precede the first sampling day. Counts describe typical morning and afternoon traffic and heavy vehicles. Restaurant features use distance, concentration within the neighbourhood, meal periods and whether the measured wind came from nearby kitchens. The airport provides the previous hour’s wind. U of T identifies St. George Street near Bahen, Sidney Smith and Robarts as a common vending corridor. We used proximity to that corridor and weekday lunch hours. These proxies do not establish that cooking, truck operation or a particular traffic volume occurred during a walk. [DineSafe](https://open.toronto.ca/dataset/dinesafe/) · [Turning movement counts](https://open.toronto.ca/dataset/traffic-volumes-at-intersections-for-all-modes/) · [Campus food-truck locations](https://www.studentlife.utoronto.ca/service/askme-anything-faqs/)

To reproduce from the repo root in VS Code, run `python src/prepare.py` and `python experiments/campus_sources/study.py`. The clipped source snapshots are included.

## Building identity and traffic timing

On December 1 we tested whether a building sampled on at least two other dates had a repeatable indoor PM2.5 offset. Only 42 of 1,683 indoor validation cells had an unambiguous footprint within 15 m meeting that condition. Mean daily indoor RMSE increased from 6.05 to 6.11 when holding out single days and from 5.99 to 6.05 when holding out three-date blocks. The seven later dates were excluded. [Building results](building_scores.csv)

Using each intersection's historically observed morning and afternoon peak times raised outdoor RMSE from 3.51 to 3.55 on single-day folds. No outdoor development cell fell within 150 m of a same-day count in the hour after its peak counting window closed. None of the 203,693 development timestamp strings in the class export contained an explicit UTC offset. The timestamps alone cannot settle the time-zone question. [Traffic results](peak_hours_scores.csv) and [coverage audit](timing_audit.json).

## Delayed indoor response to outdoor pollution

A fixed two-hour half-life gave greater weight to recent Downtown readings over the previous 12 completed hours. The candidate learned separate indoor adjustments for rising and falling outdoor concentrations. It applied to 1,054 of 1,683 indoor development cells. Indoor mean daily RMSE rose from 6.05 to 6.18 for single-day folds and from 5.99 to 6.25 for three-date blocks. The seven later dates were excluded. Retain the original model. [Daily comparisons](indoor_memory_scores.csv)

## Repeated sampling within the same hour

We downweighted minutes spent in the same 50 m cell within an hour by the inverse square root of their count. Each date and setting retained its original total training weight. The candidate used the same predictors and ridge penalty as the original scorer. On single-day development folds, outdoor RMSE fell from 3.51 to 3.45, but overall RMSE rose from 3.23 to 3.33. Three-date blocks showed the same pattern (outdoor 3.44 to 3.33, overall 3.18 to 3.27). Keep the original scorer. Both tests used development dates only. [Daily results](dwell_scores.csv)

## Forecasting later walks from earlier development dates

We reserved the first seven development dates for initial training, then predicted each remaining labelled development date using only earlier dates. The previously tried training weights for repeated visits were applied only when predicting outdoor cells. Across 13 dates and 2,544 labelled cells, mean daily RMSE rose from 3.251 to 3.281. Outdoor RMSE fell from 3.057 to 3.042 across 2,271 cells. The candidate improved on nine dates, but the other four outweighed those gains on the combined metric. Indoor predictions were identical. This is a chronological sensitivity check within development data already explored, and the seven later benchmark dates were excluded. Retain the original scorer. [Scores by date](forward_dwell_scores.csv)

## Filling Downtown monitor outages from nearby monitors

For a missing Downtown reading in the last completed hour, we used the median of at least two Toronto regional monitors. We adjusted it by the median Downtown-minus-regional difference over the preceding 168 hours, requiring 24 paired hours. All other predictions used the original scorer. The unadjusted comparison used the same eligible cells. This validation used development dates only and excluded the seven previously inspected dates.

Mean daily RMSE fell from 3.232 to 3.190 in whole-day folds and from 3.180 to 3.148 in three-date blocks. The unadjusted regional median scored 3.206 and 3.162. Both validation schemes evaluated the same 564 affected cells across only two dates. Keep the calibrated substitute as a candidate for monitor outages. Its benefit on future outage dates is uncertain. The course repository listed only train.csv under data at this check. [Daily results](gap_calibration_scores.csv)

## Would regional readings help if Downtown went offline on other dates?

We simulated a Downtown outage on each of 13 later development dates and fit the campus models using only earlier development dates. All methods predicted the same 2,544 labelled cells with observed Downtown and usable regional data. The simulation hid Downtown from the first required reference hour onward, including during offset calibration. The observed-Downtown comparison retained those readings. The seven benchmark dates were excluded.

Mean daily RMSE was 4.523 with the existing outage fallback, 3.213 with the regional median, and 3.130 with the previously specified regional adjustment. Calibration beat the fallback on 11 of 13 dates. Using observed Downtown gave 3.251. This supports using the adjusted regional reading during outages with sufficient station coverage. The 30.8% reduction measures performance under simulated outages only. [Daily results](simulated_outage_scores.csv)

## When Downtown and regional monitors disagree

We tested whether extreme observed differences between Downtown and the regional median carry over to campus. At prediction time we limited the last completed hour's difference to the prior week's Tukey fences (quartiles plus or minus 1.5 interquartile ranges, at least 24 paired hours). The models and missing-data behavior stayed fixed. Each date was scored using models trained on earlier development dates. The seven benchmark dates were excluded.

Mean daily RMSE across 13 development dates fell from 3.251 to 3.126. The rule changed 203 of 2,544 predictions across five station hours on four dates and improved all four daily scores. With only five affected hours, the rule remains a candidate pending independent evidence. No official target file appeared in the course repository on December 2. [Scores by date](station_disagreement_scores.csv)

## Does seasonal daylight add information beyond the clock?

We added one outdoor feature, the positive sine of solar elevation calculated from timestamp and coordinates. Existing clock, location, setting and station features stayed in the model. Indoor cells kept their original predictions. After seven initial development dates, each fold trained on earlier development dates and predicted the next labelled date.

Across 13 dates and 2,544 cells, mean daily RMSE fell from 3.251 to 3.129. On the 2,271 outdoor cells it fell from 3.057 to 3.014. Eight dates improved, with the largest gain on November 6. This geometric feature also tracks season and sampling schedules, so the result cannot establish an effect of sunlight on pollution. Treat it as a candidate on repeatedly explored development dates. The seven benchmark dates were excluded. The December 2 course repository check found only train.csv under data. [Daily scores](daylight_scores.csv)

## Does the daylight result require the actual date?

We repeated the forward validation with an outdoor daylight curve calculated as if every walk occurred on September 22. Each walk retained its local clock time and coordinates. This removes changes in solar geometry across dates and the shift from daylight saving time, while preserving an outdoor time-of-day feature. We used the same ridge penalty, folds and rows, and checked that the original scores matched by date.

Across 13 development dates, mean daily RMSE was 3.251 for the original model, 3.161 for the fixed-date curve and 3.129 for actual daylight. Actual daylight beat the fixed curve on seven dates. On outdoor rows alone the fixed curve scored 2.975 versus 3.014 for actual daylight and 3.057 for the original. The fixed curve recovers much of the overall gain, so these folds give mixed evidence that seasonal information helps beyond the time of day. Each metric averages daily RMSE over its own subset. The seven benchmark dates were excluded. [Paired scores](daylight_clock_control_scores.csv)

## Does recent rain change the predictive value of arterial-road proximity?

We compared the original model with two outdoor adjustments. The first added arterial-road proximity, an indicator of recorded airport rain in the previous six completed hours, and an indicator for incomplete rain coverage. The second also allowed the road effect to change after rain. Airport rain is a proxy for campus conditions. Each fold trained only on earlier development dates. The seven benchmark dates were excluded.

Across 13 dates, mean daily outdoor RMSE rose from 3.057 to 3.119 with the additive adjustment and 3.122 with the interaction. Overall scores were 3.251, 3.317 and 3.319 respectively. Only three evaluated dates had outdoor observations after recorded rain. Retain the existing scorer. The December 2 course check found only train.csv. [Paired scores](wet_road_scores.csv)

## Can the latest hourly change improve predictions later in the next hour?

We compared holding Downtown PM fixed with extending or reversing its last observed hourly change. The adjustment grew with elapsed minutes and reached half the previous change after one hour. It used two completed station hours and applied only to outdoor rows. The same fitted models scored all three alternatives. Each validation date used earlier development dates for training. The seven benchmark dates were excluded.

All 2,271 outdoor cells had both station readings. Across 13 development dates, mean daily outdoor RMSE was 3.057 with persistence, 3.078 with continuation and 3.074 with reversal. Overall RMSE was 3.251, 3.261 and 3.268 respectively. Keep the last completed Downtown reading for this comparison. On December 2 the course repository contained only train.csv under data. [Daily results](intrahour_trend_scores.csv)

## Does averaging over training dates stabilize predictions?

For each of 13 later development dates, we trained the existing scorer on earlier dates. Each ensemble member omitted a different earlier date. We compared the mean and median of member predictions with a single model using every earlier date. The methods used identical predictors and validation rows. The original scores matched the previous experiment on every date and subset. The seven benchmark dates stayed out of the experiment.

Across 2,544 cells, mean daily RMSE was 3.251 for the original, 3.208 for the ensemble mean and 3.223 for the median. Outdoor RMSE was 3.057, 3.013 and 3.017 respectively. The modest gain makes averaging a candidate on these repeatedly explored dates. The December 2 course check found only train.csv under data. [Daily results](date_ensemble_scores.csv)

## Do recent walks deserve more training weight?

For each prediction date we halved the weight of a training observation for every additional 14 calendar days of age. We normalized weights to mean one so the total weight and ridge penalty matched the baseline. The models used the same predictors, earlier training dates and validation cells. Each baseline daily score matched the previous experiment.

Across 13 development dates, mean daily RMSE rose from 3.251 to 3.424. Outdoor RMSE rose from 3.057 to 3.156 despite improvements on seven dates. Retain equal training weights for this comparison. The seven benchmark dates were excluded. The December 2 course check found only train.csv under data. [Daily scores](recency_weight_scores.csv)

## How should records with missing indoor/outdoor labels contribute?

We compared the original shared model, dropping unknown-setting training rows, and keeping them with their own ridge-penalized adjustments to the shared coefficients. Each fold trained on earlier development dates and scored identical labelled targets. Training folds included 3,124 to 8,450 unknown-setting cells. The experiment assigned no indoor or outdoor labels to these cells. The seven benchmark dates were excluded.

Across 13 dates and 2,544 validation cells, mean daily RMSE was 3.251 for the original, 3.029 after exclusion, and 2.987 with separate adjustments. Outdoor RMSE was 3.057, 2.946 and 2.908 respectively. Most of the gain was already present with simple exclusion. Keep the separate-adjustment model as a candidate for labelled targets. Its performance on unknown-setting targets is untested. The course data folder contained only train.csv on December 2. [Daily comparisons](unknown_transfer_scores.csv)

## Should indoor and outdoor rows also get separate adjustments?

We extended the previous model so each recorded setting could have its own ridge-penalized adjustment to the shared coefficients. Each prediction used only earlier development dates. The comparison reproduced the previous model's daily scores for labelled targets and also scored rows whose setting was missing but whose PM was measured.

Separate adjustments for all three groups raised mean daily RMSE from 2.987 to 3.126 on 2,544 labelled cells across 13 dates. Outdoor error rose from 2.908 to 3.006, indoor from 7.551 to 7.870, and unknown-setting from 5.214 to 5.258. The unknown-setting comparison covered 5,601 cells over 14 dates. Retain the earlier candidate with a separate adjustment only for missing settings. The seven benchmark dates were excluded. The December 2 course check found only train.csv under data. [Daily scores](setting_pooling_scores.csv)

## Do unknown-setting walks carry temporary daily shifts?

Starting from the model with a separate adjustment for missing settings, we fitted one additional ridge-penalized intercept for each earlier date containing unknown-setting rows. These intercepts apply only to the corresponding unknown-setting training rows. A new date gets zero for every such intercept. Both models used identical forward folds and predictors available for target rows. The previous scores matched for every date and setting. The seven benchmark dates were excluded.

Mean daily RMSE across 13 labelled dates was effectively tied (2.98734 versus 2.98729). On unknown-setting observations over 14 dates it rose from 5.214 to 5.320. Outdoor RMSE moved from 2.908 to 2.905. Retain the simpler candidate. The December 3 course tree contained only train.csv under data. [Daily results](unknown_day_offsets_scores.csv)

## Do mapped building outlines help when a walk has no setting label?

We added two indicators for unknown-setting rows using the existing campus footprint map. One marked coordinates inside a building outline and the other marked coordinates near an edge. Both were map features only. Setting labels stayed as recorded. Each fold used only earlier development dates and reproduced the previous baseline scores. The seven benchmark dates were excluded.

On 5,601 unknown-setting cells over 14 dates, mean daily RMSE rose from 5.214 to 5.307. On 2,544 labelled cells it moved from 2.987 to 2.983, including an outdoor change from 2.908 to 2.900. The small labelled gain and higher unknown-setting error support keeping the previous model. The December 3 course tree listed only train.csv under data. [Daily scores](unknown_footprint_scores.csv)

## Does the missing-setting adjustment transfer to unobserved campus areas?

For each target date and 250 m square, both models trained only on earlier development dates and excluded the square plus a 100 m margin on each side. Each labelled observation received one prediction. We verified the same date and subset counts as the earlier chronological comparison. This tests transfer across locations within previously explored development dates. The seven benchmark dates stayed out of the experiment.

Mean daily RMSE across 2,544 labelled cells fell from 4.389 to 3.541 with the missing-setting adjustment. It improved 12 of 13 dates. Outdoor RMSE fell from 3.721 to 3.239 with improvement on ten dates. Absolute errors were higher than under ordinary chronological validation, where earlier observations could be nearby. The December 3 course tree still listed only train.csv under data. [Daily results](spatial_transfer_scores.csv)

## Does the missing-setting adjustment still help after a two-day training gap?

For each of 13 prediction dates we excluded the two preceding calendar days from AirBeam training and used only older development observations. Previous-hour public station readings remained available at prediction time. The three strategies shared the same 2,544 labelled validation cells. The saved table includes each fold's last training timestamp. The seven benchmark dates were excluded.

Mean daily RMSE was 3.371 for the original model, 3.189 for excluding unknown-setting training rows, and 3.192 for keeping them with separate coefficients. Outdoor scores were 3.219, 3.118 and 3.124 respectively. Separate coefficients beat exclusion on five of 13 dates. Both approaches improved on the original mean, but the small advantage of keeping unknown-setting rows in ordinary forward validation disappeared with the gap. The December 3 course tree contained only train.csv under data. [Daily results](temporal_gap_scores.csv)

## Can a fixed average protect against uncertainty about missing-setting training rows?

We averaged the two models' individual predictions with equal weights fixed before scoring. One model used only labelled training rows and the other retained rows with unknown setting using separate coefficients. On the same 13 development dates and 2,544 labelled cells, we reproduced each component's daily scores both with ordinary forward training and after excluding the previous two calendar days. The seven benchmark dates stayed outside this comparison.

Under ordinary forward training the blend scored 2.996 mean daily RMSE versus 2.987 for the adjusted model and 3.029 for exclusion. With the two-day gap the blend scored 3.177 versus 3.192 and 3.189. Outdoor blend scores were 2.915 and 3.108 respectively. The improvement under the gap was small and the two checks used the same target observations. Keep the blend as a sensitivity result. The December 3 course tree listed only train.csv under data. [Daily scores](setting_blend_scores.csv)

## Does reducing the influence of high PM readings improve predictions?

We trained the missing-setting adjusted ridge on the square root of PM and squared its predictions. A second variant added the training residual variance on the square-root scale for the reported setting. Both used the same predictors and penalties as direct PM regression. Each fold used earlier development dates, and the direct model reproduced its previous scores. The seven benchmark dates were excluded.

Across 13 dates and 2,544 labelled cells, direct regression scored 2.987 mean daily RMSE. The square-root fit scored 3.413 and the variance correction scored 3.423. Outdoor RMSE rose from 2.908 to 3.311 for both variants. Keep direct PM regression. The December 3 course tree contained only train.csv under data. [Daily scores](sqrt_response_scores.csv)

## Does overnight Downtown PM improve daytime outdoor predictions?

We tested whether the difference between overnight Downtown PM and the previous completed hour helps predict outdoor walks. The overnight median required at least four readings from midnight through 05:59 Toronto time and was used only from 06:00 onward. Each fold learned the coefficient from earlier development dates. All 2,271 outdoor evaluation cells were eligible. The seven benchmark dates were excluded.

Across 13 development dates, mean daily outdoor RMSE rose from 2.908 to 3.401. Overall RMSE rose from 2.987 to 3.377 across 2,544 labelled cells. Retain the previous-hour model. The December 3 course tree still listed only train.csv under data. [Daily scores](overnight_background_scores.csv)

### December 3 | Outdoor station response at higher concentrations

Tested whether the relationship between campus PM2.5 and the background station changes slope above the 75th percentile of earlier sampled outdoor station hours. The threshold was recalculated from each training fold. The experiment used the same 13 forward development dates and reproduced the previous baseline for each date and subset. The seven reserved dates were excluded.

Mean daily RMSE fell from 2.9873 to 2.9541 across settings and from 2.9082 to 2.8548 outdoors. Outdoor RMSE improved on six of thirteen dates. November 2 contributed the largest gain and November 5 the largest loss. Keep as a candidate pending fresh evaluation. The course repository listed only train.csv at this check. Per-date results are in station_hinge_scores.csv.

## Does the station reading predict campus PM differently across campus?

We let the outdoor response to the previous completed Downtown station hour vary with east-west and north-south position. Both interactions use target coordinates and a station reading matched by target time. Each forward fold fitted its coefficients using earlier development dates. The seven reserved dates were excluded. The baseline matched the saved scores on every fold.

Mean daily outdoor RMSE rose from 2.908 to 3.209 over 13 dates. The gradient improved six dates. Across all labelled cells mean daily RMSE rose from 2.987 to 3.285. Drop the spatial gradient. The earlier nonlinear station candidate scored 2.855 outdoors on these dates. On December 3 the course main tree still contained only data/train.csv under data. [Daily comparisons](station_gradient_scores.csv)

## Does the nonlinear station response still help after two unsampled days?

For each of the same 13 development dates, we withheld the preceding two calendar days from training and refitted both models on the remaining earlier dates. The nonlinear model used the same upper-quartile rule as before. Its threshold came exclusively from the available training hours. The seven reserved dates stayed out. The baseline reproduced the earlier two-day-gap scores on every date and subset.

Mean daily outdoor RMSE fell from 3.124 to 3.083, improving on six dates. Across labelled cells it fell from 3.192 to 3.172. The average gain persisted under the gap, but the evaluation reuses the same target dates, so this is a sensitivity check. Keep the nonlinear response as a candidate. The course main tree still listed only train.csv under data on December 3. [Daily scores](station_hinge_gap2_scores.csv)

## Does giving each sampling date equal training weight help?

We gave each earlier date equal total weight in the adjusted ridge fit, keeping the sum of weights equal to the training row count. This tests whether heavily sampled days dominate the fit. Predictors and ridge penalties were identical. The unweighted model reproduced the saved daily baseline on all 13 development dates for both training schedules. The seven reserved dates stayed outside the experiment.

Mean daily outdoor RMSE rose from 2.908 to 3.164 with ordinary forward training and from 3.124 to 3.427 with a two-day gap. Across labelled cells the corresponding scores rose from 2.987 to 3.274 and from 3.192 to 3.484. Retain equal weight per training cell. On December 3, the course repository still listed only train.csv in its data directory. [Daily comparisons](equal_date_fit_scores.csv)

## How much does the nonlinear station gain depend on individual evaluation dates?

We rescored the fixed forward predictions with each of the 13 development dates omitted in turn. We also pooled squared errors across all evaluated cells before taking the square root, to check the result when each cell receives equal weight. These are sensitivity checks on the existing dates. Neither model was refitted and the seven reserved dates stayed outside the analysis.

With all 2,271 outdoor cells, pooled RMSE fell from 3.367 to 3.353 under ordinary forward training and from 3.795 to 3.780 with the two-day training gap. In both schedules the daily-average advantage survived 12 of 13 omissions, reversing when November 2 was omitted. The pooled advantage survived 11 of 13 omissions. Omitting October 5 produced the largest reversal on the pooled metric. Keep the nonlinear response exploratory. The course main tree showed only data/train.csv on December 4. [Scores by omitted date](hinge_influence_scores.csv)

## Does low wind make proximity to an arterial road more predictive?

We tested outdoor road proximity, previous-hour airport wind speed and their interaction against the original station and spatial model. The low-wind term was 1 / (1 + wind speed / 10). We scored 13 forward development dates and reproduced the original daily scores. The seven reserved dates were excluded.

Outdoor mean daily RMSE was 3.057 for the original, 3.104 with separate wind and road terms, and 3.102 with their interaction. The interaction beat the original on six dates. Drop this proxy. Airport wind and road location do not measure the wind or traffic at the walker. The December 4 course repository contained only train.csv under data. [Daily scores](wind_road_scores.csv)

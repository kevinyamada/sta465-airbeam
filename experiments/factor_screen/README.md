# Campus PM2.5 factor screen

For current private predictions, use the [strict scorer and validation results](#private-target-scoring).

The official course repository contains training observations as of December 4, 2026. The assignment gives the instructor's prediction inputs as date/time, GPS and indoor/outdoor setting. This study uses observed setting, map layers and independently measured public hours. Sensor channels from the walks are reserved for diagnostics.

## Discovery and decision rule

Use only the existing 21 development dates. Use September 28 through October 12 for discovery, warming up on seven sampling dates and predicting the following seven from earlier dates. Reserve the November 2–8 development wave for checking at most two locked candidates. Earlier research has examined these November dates. The seven later benchmark dates and the instructor's measurements are outside this experiment.

First reproduce the existing missing-setting-adjusted ridge. On October discovery days, compare distinct families for autumn heating demand, calendar drift, daytime warming, lake wind, nonlinear humidity, nitrogen dioxide, ozone, fresh traffic pollution near roads, neighbourhood built form and local residuals after subtracting hourly offsets. A separate diagnostic compares unzoned training clocks with independent weather. No clock assumption changes on the strength of PM validation scores.

An eligible candidate must lower all three discovery metrics across labelled rows: mean daily RMSE, pooled cell RMSE and pooled raw-reading RMSE. Rank eligible candidates by mean daily RMSE and take at most two. Keep the baseline if none qualify. Freeze this choice before testing the November wave. Check both training through October 12 only and forward updates using earlier development dates. Compare outdoor and indoor scores and day counts as well as the combined score. Reuse of these dates makes the comparison exploratory.

## Discovery audit

Of 1,811 scored outdoor October cells, 89.2% lay within 50 metres of an earlier outdoor training cell. Grouping prediction errors by date accounted for 20.2% of squared error. Grouping by hour within date accounted for another 26.3%, leaving 53.5% within hours. These are retrospective group means and give no deployable correction by themselves. There were only 37 outdoor measurement hours across seven dates. The error split motivates testing both hourly atmospheric conditions and repeatable local variation. [Error audit](discovery_error.csv) and [development coverage](discovery_coverage.csv).

## October screen and clock check

The 11 candidates used the same 1,991 labelled cells from seven forward predictions. With separate coefficients for unknown-setting training rows, baseline mean daily RMSE was 3.146. The local residual model scored 3.078, nonlinear humidity 3.134, and daytime warming 3.137. All three improved the pooled cell and raw-reading scores. The decision rule selected the first two. Built cover missed on the raw-reading metric. The linear autumn trend improved the pooled scores but increased daily RMSE to 3.292. Heating demand, lake wind and each of the four gas-based candidates also missed the selection rule. The gas cache contains 1,011 valid previous-source observations for each gas across the downloaded period. [All October scores](factor_screen_summary.csv) and [frozen shortlist](shortlist.json).

The local model estimates a location's usual departure from its training hour, independently for each recorded setting. Each past date contributes at most one nearby cell within 75 m. The prediction shrinks toward the baseline when few dates covered the location. The humidity model allows a change above 75% relative humidity, including an interaction with the last available station PM reading. The course scorer remains the comparison model.

The time-zone diagnostic used the exported clock, GPS, temperature and humidity only. An exact clock/GPS match identified 11,686 personally verified UTC rows during discovery, all missing these weather channels. Other labelled outdoor rows provided simultaneous sensor channels and weather under both clock assumptions in only ten distinct hours over six dates. Averaging hourly absolute differences within each day, then averaging days, yielded 8.15 C under Toronto time and 8.32 C under UTC; humidity gave 25.00 and 24.67 percentage points. The two channels preferred different clocks. Retain the documented convention for unverified timestamps. [Clock diagnostic](clock_audit_scores.csv).

Public gas readings were obtained from [Air Quality Ontario nitrogen dioxide](https://www.airqualityontario.com/history/pollutant.php?pol_code=36&stationid=31130) and [ozone](https://www.airqualityontario.com/history/pollutant.php?pol_code=122&stationid=31130). The feature lookup uses the previous completed Toronto hour. The ambiguous autumn clock hour is omitted. The public snapshot is included for replay.

## November check

The shortlist and scoring rules are in commit f72351b. Six of the seven November development dates contained labelled targets, giving 553 cells and 7,566 underlying readings. Both training schedules scored exactly those rows.

| Mean daily RMSE across labelled cells | Original course model | Missing-setting-adjusted baseline | Local correction | Humidity correction |
| --- | ---: | ---: | ---: | ---: |
| Train through October 12 only | 3.093 | 2.903 | 2.768 | 2.864 |
| Add earlier November development dates as they become available | 3.220 | 2.803 | 2.692 | 2.828 |

The local correction reduced mean daily RMSE by 4.7% under frozen training and 3.9% under forward updates relative to the adjusted baseline. It won five of six dates under frozen training and four of six with updates. The average improvement survived omitting any one November date under both schedules. Pooled cell and raw-reading RMSE also improved overall. On indoor cells specifically, raw-reading RMSE rose slightly under both schedules. Humidity gave mixed results. Keep the local correction as the leading research candidate. These are previously explored development dates, with only three November dates containing indoor observations. [Results by setting](factor_confirm_summary.csv), [paired daily scores](factor_confirm_days.csv) and [CSV replay](local_verification.json).

The private candidate scorer uses only prior development dates. It assigns zero local correction where earlier walks provide no nearby observations in that setting. Use the documented target time zone for offset-free strings. To score a file from the repository root, run:

~~~powershell
python experiments/factor_screen/score_local.py targets.csv local_predictions.csv --refresh-station
~~~

The verification ran this CSV entry point on shuffled inputs, a duplicated input and an additional timestamp without a cached station reading. It preserved row order and reproduced every daily and setting-specific forward score. No official prediction file was created. The [course main tree](https://github.com/yovnajunglee/AirBeam-Fall2026/tree/main/data) contained only train.csv on December 4, and GitHub listed no release assets.

### Reproduction and next question

Run the Python commands in a Windows VS Code integrated terminal at the repo root. Install requirements.txt and run src/prepare.py if the local campus cell cache is missing. Run discovery_audit.py, clock_audit.py, then screen.py factor_screen, screen.py factor_confirm and verify_local.py from experiments/factor_screen. The checked-in gas snapshot avoids network requests for replay. public_gases.py rebuilds that snapshot when absent.

For the next study, measure how often the fixed local correction has support on an unfamiliar route and how it behaves as prior nearby visits become sparse. Use discovery dates or genuinely new public training days for model choices. Keep the November confirmation and seven reserved benchmark dates out of further selection.

## How much does an unfamiliar campus route reduce the local correction?

On seven October discovery dates, we held out each target's entire 250 m square from all earlier training data and refitted both models. Earlier observations in neighbouring squares could still contribute within the fixed 75 m radius. We replayed the ordinary route predictions first and reproduced the saved daily and raw-reading scores for both models. The same 1,991 labelled cells were scored in both scenarios. All settings, dates and tuning parameters followed the frozen scorer.

| October discovery check | Cells with a prior nearby date in the same setting | Baseline daily RMSE | Local daily RMSE | Baseline raw-reading RMSE | Local raw-reading RMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Earlier walks available | 1,825 / 1,991 | 3.146 | 3.078 | 3.858 | 3.735 |
| Target square withheld from training | 1,103 / 1,991 | 3.286 | 3.248 | 3.818 | 3.767 |

With the square withheld, 888 cells had zero support and exactly reproduced the baseline prediction. Among 331 cells with only one supporting date, raw-reading RMSE rose from 2.570 to 2.621. Among 772 with at least two dates, it fell from 4.359 to 4.217. Those groups contain different walks, so these comparisons do not establish the effect of adding a visit. Indoor support fell from 119 of 180 cells to 77; outdoor support fell from 1,706 of 1,811 to 1,026. The current rule still reduced overall error on this spatial stress test, with a smaller gain than on ordinary routes. Keep the frozen scorer. November confirmation and the seven reserved dates were excluded.

Run python experiments/factor_screen/route_support.py to reproduce the [daily comparisons](route_support_days.csv) and [support breakdown](route_support_summary.csv). The December 4 course repository check still found only data/train.csv and no release assets. When target coordinates arrive, measure support directly on those inputs to estimate how much of the route can use the local correction. Before release, a useful independent question is whether neighbourhood-level map characteristics can explain residuals at cells with zero support. Use discovery folds with spatial exclusions for that study.

## Strict forward replay on individual readings

The [protocol locked in d077a2d](strict_protocol.md) fixes two alternatives, the scoring rule and the extra one-day gap. The earlier preparation used PM2.5 to help identify duplicate records and drew a campus boundary from all class coordinates to admit seven additional personal readings. The strict replay starts from the pinned official rows only. A unique timestamp and GPS match identifies all 11,686 known class readings from Kevin's nine sessions without referring to PM. His reported outdoor setting fills missing labels on those matches. The course file lacks session IDs for the other participants. Their exported clocks retain the documented Toronto-time assumption. [Source preparation](strict_data.py)

Each fit uses complete earlier dates from the original discovery list. Only the four instructor fields reach the prediction function. The independent station contributes the previous completed Toronto hour, with the fill and all fitted terms estimated on training history. All 34,388 evaluation readings had a matching earlier station hour in the archived snapshot. Truncating the station table before each target hour reproduced every lookup. Publication and revision timestamps are unavailable in that archive. [Fold boundaries and leakage checks](strict_folds.csv)

| Mean daily RMSE on raw readings | Local reference | Average of nearby points on each earlier day | Training-hour intercepts |
| --- | ---: | ---: | ---: |
| Train through the preceding day | 2.9705 | 2.9547 | 3.1550 |
| Also exclude the preceding calendar day | 2.9798 | 2.9670 | 3.2256 |

The nearby-point average improved six of seven dates under each schedule. Pooled reading RMSE fell from 3.7347 to 3.7169 and from 3.7384 to 3.7232 respectively. The average daily gain survived leaving out any one date under either schedule. The hourly-intercept alternative reduced pooled error but raised mean daily error under both schedules, so it missed the predeclared rule. The folds use the same seven previously studied October dates. The candidate qualifies for evaluation on fresh days. The original local rule remains the reference. [Daily results](strict_days.csv) and [setting-specific summaries](strict_summary.csv)

For each of the 14 fits, setting all outcomes at or after the training cutoff to an impossible value and shuffling the target rows changed predictions by at most 4e-15. The smallest observed training-to-target separation was 9.17 hours in the ordinary folds and 34.74 hours with the extra day excluded. Known session IDs never crossed a fold. The September–October discovery dates were the only dates scored. The historical cell-centroid metric weights space and time differently from this raw-row replay. [Executable evaluation](strict_forward.py)

On the separate 250 m tile holdout, 785 outdoor cells lacked earlier nearby observations in the same setting. All 785 had both map descriptors. Adding the road-and-building fallback raised their mean daily cell RMSE from 2.9894 to 3.0244. Across all 1,991 cells it raised mean daily cell RMSE from 3.2475 to 3.2600. Keep the baseline fallback at unsupported locations. [Map experiment](map_transfer.py) and [paired results](map_transfer_days.csv)

### Private target scoring

Use the strict CSV entry point for new targets. It reads only identifiers and the recognized target time, GPS and setting columns. The default uses the original local correction on strict official history. To produce a separately named research prediction, choose the fixed nearby-point average. The course GitHub main tree and releases still contained only the training table as a data file on December 4, Toronto time.

~~~powershell
python experiments/factor_screen/score_strict.py targets.csv private_local.csv --refresh-station
python experiments/factor_screen/score_strict.py targets.csv private_average.csv --method neighbour_average --refresh-station
~~~

Both methods replayed all 34,388 October target rows through the CSV entry point and reproduced the 19 daily and setting-specific error scores to within 0.000001. The replay checked shuffled identifiers, a duplicate expressed in UTC, decoy sensor columns and an unavailable public station hour. To reproduce, run strict_forward.py, map_transfer.py and verify_strict.py from this directory in the Windows VS Code integrated terminal. The source clone belongs in data/source or the sibling project location documented in strict_data.py. [CSV replay evidence](strict_replay.json)

The next sensitivity check will compare only the unmodified reference and nearby-point average on raw discovery targets after excluding each target's full 250 m square from all earlier official observations. Reuse the ordinary forward cutoff, report daily and pooled reading errors and retain both models regardless of the result. This measures transfer to unfamiliar routes on the existing discovery dates.

### Transfer to an unfamiliar square

Across the same 34,388 individual readings, removing all previous training GPS points in the target's 250 m square raised the reference mean daily RMSE to 3.09744. The nearby-point average scored 3.09797 and won four of seven dates. Pooled reading RMSE fell slightly from 3.76914 to 3.76500. The daily advantage on ordinary routes disappeared under this spatial holdout. The two options are effectively tied here. [Raw-reading evaluation by date and setting](strict_route_days.csv) and [reproduction](strict_route.py)

One further check addresses sampler identity. The course file lacks general participant identifiers, but the independent clock/GPS match identifies Kevin's official outdoor records. Before examining any per-participant prediction error, fix the same two models and compare their predictions for those identified walks, once with ordinary earlier history and once with every identified Kevin record removed from training. Report paired errors by date and pooled over readings. Use no result to change a parameter or choose a different model. A single identified participant limits what this check can establish about another person's sensor.

### Transfer to Kevin's walks

With all his identified measurements removed from training, the original local rule scored 2.5712 and the nearby-point average scored 2.5571 mean daily RMSE. Pooled RMSE fell from 2.8957 to 2.8771. The average won two of the three dates. The ordinary-history comparison favoured the average on all three. Both comparisons covered the same 11,686 outdoor readings from nine sessions. The small advantage survived removing this participant's history, but this is a check on one person's sampling. [Sampler comparison](strict_sampler_days.csv) and [reproduction](strict_sampler.py).

### Airport visibility protocol

About one quarter of outdoor squared error was associated with differences between hours within a day in the earlier discovery audit. Surface weather, gases and nearby roads have already been tested. This experiment asks whether reduced visibility at Toronto City Centre Airport helps identify an outdoor pollution episode that the previous Downtown station PM reading missed. Only the previous completed airport hour is eligible. Use the published local standard time as fixed UTC−5, then join in UTC. The airport describes city-scale conditions and is several kilometres from campus.

Fix one feature before reading its validation errors. On earlier sampled outdoor hours with relative humidity below 85%, use the 90th percentile visibility as the clear-air reference. The feature is the positive part of log(reference / visibility), with reported visibility floored at 1 km. Set the correction to zero on wet, missing or clear hours. Give each earlier outdoor hour one vote when fitting a nonnegative coefficient to its mean residual from the adjusted base model. Use ridge penalty one and require four earlier active hours on at least two dates. Add the correction to the strict local reference outdoors only.

First audit coverage on the seven October discovery dates. Require paired visibility and humidity on at least 70% of distinct outdoor target hours and an eligible nonzero feature in at least four hours on two dates with sufficient prior support. If the ordinary history misses this gate, record the coverage and stop before comparing PM errors. Otherwise score all raw readings for both usual and one-day-gap schedules. Carry forward only a candidate that lowers mean daily and pooled RMSE in both, with an ordinary daily gain that survives removing each date. Use no November or reserved dates. The December 5 course tree still contained only data/train.csv and no release assets.

### Visibility coverage and the next weather comparison

Airport visibility and humidity were available for all 37 distinct outdoor evaluation hours. The inferred clear-air reference was 16.1 km on every fold. Just one target hour, on October 5, had reduced visibility under the dry-air rule. No earlier qualifying hour was available on that date. No fold had enough earlier examples to learn the proposed correction. The pre-specified coverage rule stopped the experiment before any comparison of PM prediction errors. [Hourly source snapshot](airport_visibility_hours.csv), [fold coverage](airport_visibility_coverage.csv) and [decision](airport_visibility_gate.json).

The next comparison tests whether the hourly temperature difference between inland Pearson Airport and waterfront Toronto City Centre Airport adds information beyond waterfront temperature alone. Use the single previous completed hour at each station and verify station identity and coordinates. Require paired weather on at least 80% of distinct outdoor evaluation hours. In each fit, require at least 12 paired earlier outdoor hours across three dates and a training interquartile range of at least 1 °C for the inland-minus-waterfront contrast. Run the error comparison only when at least four evaluation dates have a usable fit and some eligible target weather.

Lock three predictions before scoring. The first is the strict local reference. The second adds a waterfront-temperature correction. The third adds both waterfront temperature and the inland-minus-waterfront contrast. On each training fold, average the adjusted base model's outdoor residuals within each earlier hour, centre weather predictors over these hours and divide by 5 °C. Fit ridge with penalty one and no intercept, with one vote per sampled hour. Clip target predictors to the earlier observed ranges. Both corrections apply only outdoors with paired weather. Other rows receive the reference. Compare all three on the same discovery readings and both forward schedules. Carry the contrast forward only if it beats both comparisons on mean daily and pooled RMSE under both schedules, and its ordinary daily advantage over each survives leaving out any single date. There is no threshold search or choice of airport based on validation error.

### Adding inland temperature increased prediction error

Both airports supplied the previous hour's temperature for every one of the 37 outdoor evaluation hours. All seven discovery dates met the training coverage and variation rules under both schedules. The waterfront series matched the existing airport cache exactly across 379 common hours. The independent weather sources, station coordinates and monthly download hashes are recorded in [source metadata](airport_temperature_sources.json). The [paired snapshot](airport_temperature_hours.csv) supports offline reproduction.

| Mean daily RMSE on 34,388 raw readings | Local reference | Waterfront temperature | Waterfront and inland contrast |
| --- | ---: | ---: | ---: |
| Ordinary earlier history | 2.9705 | 3.3689 | 3.4016 |
| Preceding day also withheld | 2.9798 | 3.5042 | 3.4765 |

The two-airport model beat the reference on two of seven dates in each schedule. Its pooled RMSE also rose, from 3.7347 to 4.3979 in ordinary validation and from 3.7384 to 4.4438 with the extra day withheld. The simpler waterfront correction also missed the reference. Keep both weather corrections out of the scorer. Run airport_temperature.py in the Windows VS Code terminal to replay the comparison. [Coverage](airport_temperature_coverage.csv), [daily errors](airport_temperature_days.csv) and [paired comparisons](airport_temperature_comparison.csv).

A distinct next question is whether a documented campus street closure or construction activity was actually in effect near a walk. First check for archived coordinates, active time intervals and issue dates predating the sampled walks. Count independent sites and dates before looking at PM errors. Without that coverage, actual instructor route support and fresh sampling dates are more informative than another fit on the same October walks.

### Street works coverage protocol

The earlier location correction lost most of its advantage on unfamiliar streets. A possible explanation worth checking is proximity to a scheduled work zone on the day of a walk. Toronto's restrictions layer describes current disruptions. An entry missing from it today gives no historical control for October. Use two independent municipal contracts with notices published before the discovery period. The September 4 University Avenue notice identifies the east side from Armoury to College, beginning September 21. The June 26 College/Carlton notice places work between Bay and Yonge in both the late-September and succeeding phases. Study that common segment. [University notice](https://www.toronto.ca/wp-content/uploads/2026/09/964d-24ECS-LU-06SU-w10-w11-University-wm-con-Sep2026AODA.pdf) · [College notice](https://www.toronto.ca/wp-content/uploads/2026/07/8fd2-26ECS-RD-04SW-SaniSewer-CollegeCarlton-ttc-track-conupdate1AODA.pdf) · [City live-layer description](https://gis.toronto.ca/arcgis/rest/services/cot_geospatial2/MapServer/5)

Before looking at particulate readings, measure how often confirmed outdoor discovery walks pass within 100 m of each mapped corridor. Count each contract once per date, however many sensor rows it covers. Use all hours so the estimate includes times when crews may have been absent. Show 150 m as a sensitivity check only. For a forward comparison to be feasible, require at least three evaluation dates with nearby walks, covering both contracts, and count a contract on an evaluation date only if it had nearby observations on two distinct earlier discovery dates. If that primary condition fails, stop before PM error scoring. These two notices describe scheduled works and do not inventory every local project.

### Two nearby contracts provided little repeated coverage

At 100 m, outdoor observations reached the University Avenue corridor on three evaluation dates (230 readings), and the College Street corridor on one (158 readings). October 7 was the only visit to the College corridor in the evaluation dates, and it had zero earlier sampling dates within 100 m. Only University Avenue qualified under the two-prior-date rule. Widening the radius to 150 m still left one eligible contract. This stops the proposed two-site error comparison. It leaves open the effect of actual street works at other locations. The audit parsed timestamps, settings and coordinates only. [City intersection anchors](street_works_anchors.json) · [Coverage by date and contract](street_works_coverage.csv) · [Reproduction](street_works.py).

### Does time within the class hour matter?

The minute of the hour is known for every instructor target. Campus class-change traffic could coincide with a brief change in outside PM that a whole-hour station observation misses. The Engineering Science timetable describes classes starting ten minutes past the hour. A clock association would still be compatible with sampler behaviour or other activities. [Timetable convention](https://orientation.engsci.utoronto.ca/timetables/)

Fix one comparison and one placebo before looking at PM errors. For weekdays in the September 28–October 9 teaching interval, from 09:00 through 16:59 Toronto time, compare minutes 00–09 with 10–19. Pair the two windows within the same clock hour and 100 m square. For the placebo repeat at minutes 30–39 and 40–49. In each earlier-history fold average the within-square residual differences across squares in an hour, then across hours within a date, finally over dates. Use minute/50 m training cells and the strict adjusted base model's residuals. Add half the learned difference to the frozen local reference in the first window and subtract half in the second. Each correction requires four paired earlier hours on two earlier dates. All other predictions use the reference. Keep the comparison outdoors.

Audit time/GPS coverage first. Require both windows in a common square on at least three evaluation dates with sufficient earlier support for the real comparison. Apply this gate to ordinary forward validation. Only if it passes, score all raw rows in the ordinary and extra-one-day-gap schedules. Carry the real comparison forward only if it beats both the reference and placebo on daily and pooled RMSE in both schedules and the ordinary daily improvement over the reference survives each single-date omission. Keep November and the seven reserved dates out. Neither the window width nor the spatial grid will be changed in response to the result.

### Class-change windows increased prediction error

Three October dates met the paired-window coverage requirement. Across all 34,388 labelled discovery readings, the class-change correction increased mean daily RMSE from 2.9705 to 2.9880. With the preceding calendar day excluded, it rose from 2.9798 to 2.9862. Pooled error also increased, and the placebo beat the class-change correction under both schedules. The local scorer stays in use. [Paired results](class_hour_comparison.csv) · [Fold coverage](class_hour_coverage.csv) · [Reproduction](class_hour.py).

### Can a forecast of changes in atmospheric mixing depth improve the next hour?

The Downtown PM observation describes the previous completed hour. A shrinking surface mixing layer could concentrate particles before the station observation reflects the change. This experiment uses one archived, operational HRRR forecast initialized at 18:00 UTC on the day before each Toronto target date. Use the campus grid point nearest 43.661 N, 79.395 W and the height forecast for the start of the target hour and the preceding hour from that same run. Check model identity, units, grid and coverage. Never substitute reanalysis or a later initialization. The archive's initialization time is known. Record any limits on verifying when a forecast was published. [Forecast archive](https://open-meteo.com/en/docs/single-runs-api) · [NOAA model variables](https://open-meteo.com/en/docs/gfs-api).

Fix one predictor before comparing any new PM errors. Take the base-two logarithm of preceding divided by current mixing height, flooring both at 50 m and clipping the result to the interval from −2 to 2. Compare the strict local reference, the reference plus this predictor, and a clock control that substitutes the mean forecast change at that Toronto clock hour on earlier discovery dates. Require three earlier weather dates for the control. Under the one-day gap omit the extra preceding date from that control as well. Use identical rows for the two corrections. Fit each slope on earlier outdoor hour-average residuals of the existing adjusted model, weighted equally across hours, through zero with ridge penalty four and a nonnegative coefficient. Indoor rows and unsupported hours retain the reference prediction. Each fold requires 12 paired earlier outdoor hours on three dates. Check coverage using timestamps and setting first. Proceed only with coverage on at least 80% of outdoor evaluation hours and a usable fit on at least four ordinary forward dates.

Compare all individual labelled discovery readings on both forward schedules. Require lower mean daily and pooled RMSE than both the local reference and the clock control on both schedules, with the ordinary daily advantage over the reference surviving each single-date omission. Reproduce the saved local scores and check that removing future weather does not change earlier lookups. The seven reserved dates and all November dates are excluded. Improvement on these repeatedly studied October dates would justify testing on new dates. The course main tree at `34e94bc` contained only `data/train.csv` on December 5. GitHub listed no release assets.

### Mixing depth had full forecast coverage and little effect on error

All 37 outdoor evaluation hours had both a prior-evening forecast and a clock control. Six of seven ordinary folds had enough earlier outdoor hours to fit the correction. On 34,388 readings, ordinary mean daily RMSE moved from 2.9705 to 2.9709 and pooled RMSE from 3.7347 to 3.7360. With an extra day withheld, daily RMSE fell from 2.9798 to 2.9792 but pooled RMSE rose from 3.7384 to 3.7389. The correction beat the local reference on only one date under each schedule. Keep the existing scorer. [Daily and pooled comparisons](mixing_comparison.csv) · [Fold support](mixing_coverage.csv) · [Setting-specific results](mixing_days.csv).

The 350 campus values came directly from NOAA's operational HRRR GRIB2 archive. Each stored row records the initialization and valid times, grid cell, archive object timestamp, byte range and field digest. Every object timestamp preceded the corresponding Toronto midnight by at least 8.29 hours. The source is a 3 km forecast grid. Local building and street conditions can vary within a cell. The table contains dates and weather only. [NOAA archive](https://registry.opendata.aws/noaa-hrrr-pds/) · [Campus forecasts](mixing_forecasts.csv) · [Source extraction](mixing_source.py).

From the repository root in the Windows VS Code terminal, run `python experiments/factor_screen/verify_mixing.py` to replay the comparison using the checked-in forecasts and the project's local official training source. The largest difference across daily RMSEs was zero. Rebuilding the weather table from the NOAA archive also requires Rasterio (tested with 1.5.2). [Replay record](mixing_replay.json) · [Evaluation](mixing_height.py).

### Would an incoming smoke plume change the current hour's outdoor estimate?

Directly forecast smoke concentration offers a different test from atmospheric mixing depth. The previous Downtown PM observation already reflects smoke present at the station. Before opening any smoke values, fix one campus signal: the predicted change from the previous to the current clock hour in HRRR near-surface smoke. Use the same prior-evening 18 UTC run and campus cell. Read the 8 m MASSDEN field in kg/m³, convert to µg/m³, and require both archive records to predate Toronto midnight. [NOAA field inventory](https://www.nco.ncep.noaa.gov/pmb/products/hrrr/hrrr.t00z.wrfsfcf02.grib2.shtml) · [NOAA smoke products](https://rapidrefresh.noaa.gov/hrrr/HRRRsmoke/).

First use only time and setting to count distinct outdoor discovery evaluation hours. Require paired concentrations in at least 90% of hours and an absolute forecast change of at least 1 µg/m³ on four or more hours spread across at least three dates. If the sample misses either requirement, save the coverage result and stop before opening PM outcomes. If it passes, add the signed change, capped at ±5 µg/m³, to each of the two frozen predictors (local and nearby-point average). No coefficient is fitted. Apply the correction only to outdoor rows with a pair, floor the result at zero, and score identical readings on both forward schedules. To carry the smoke hypothesis forward, each corrected model must beat its own reference on both daily and pooled RMSE under both schedules, with the ordinary daily gain surviving each one-date omission. No November or reserved dates enter either stage.

### The walks contained little forecast change in near-surface smoke

All 37 outdoor evaluation hours had both forecasts. The largest absolute predicted change was 0.10 µg/m³ on October 9. None reached the pre-specified 1 µg/m³ threshold. The coverage check stopped before loading any class PM outcomes. These hours cannot test the model's behaviour during a substantial smoke arrival. An offline replay reproduced the gate, and fresh NOAA downloads matched the saved digests for the largest sampled smoke and mixing-height values. From the repository root, run `python experiments/factor_screen/verify_smoke.py` for the offline check or add `--check-source` to verify the two original fields. [Forecast pairs and source records](smoke_forecasts.csv) · [Daily coverage](smoke_coverage.csv) · [Reproduction](smoke_replay.json).

### Does averaging predictions around the reported outdoor GPS point reduce error?

A nearby training point can change abruptly when a target moves a few metres. The two existing estimators differ in how they average earlier observations. Test a single alternative that instead averages five predictions of the frozen local model. For an outdoor target, use its observed location plus four positions 15 m north, south, east and west in the project's fixed campus coordinates. Give the positions equal weight. Preserve the original timestamp and setting and keep each indoor prediction at the original local estimate. The 15 m distance defines a sensitivity experiment. The course file supplies no device-specific GPS accuracy estimate.

Compare this candidate with both frozen predictors at their original target coordinates on all labelled raw discovery readings. Use the ordinary and extra-day-gap schedules. Reproduce both reference scores first, preserve row identities across shifts and repeat with shuffled targets and poisoned future PM readings. Report indoor and outdoor results separately. The candidate must lower mean daily and pooled RMSE against both references on both schedules, and its ordinary daily advantage over each must survive omitting any one date. If it clears those conditions, repeat the fixed comparison with the original target's entire 250 m square excluded from training. Use no alternate distance, direction or weight and no November or reserved dates.

### Earlier nearby observations still gave the lowest error

Averaging five possible GPS positions improved the single-position estimate on each of the seven October discovery dates under both forward schedules. The existing average of nearby training points still had lower error on five of seven dates under each schedule. It also had the lowest error when scoring the 29,126 outdoor readings alone. The comparison covered 34,388 labelled readings in total. [Results by setting](gps_average_comparison.csv) · [Results by date](gps_average_days.csv).

| Forward validation | Error (µg/m³) | Single position | Five GPS positions | Nearby training points |
| --- | --- | ---: | ---: | ---: |
| Earlier dates | Mean daily RMSE | 2.9705 | 2.9657 | 2.9547 |
| Earlier dates | Pooled RMSE | 3.7347 | 3.7314 | 3.7169 |
| Extra day withheld | Mean daily RMSE | 2.9798 | 2.9745 | 2.9670 |
| Extra day withheld | Pooled RMSE | 3.7384 | 3.7343 | 3.7232 |

Both references reproduced the saved daily scores within 0.000000001 µg/m³. No known session crossed a training cutoff. Shuffling the target rows and replacing every PM reading at or after each cutoff with a sentinel value changed predictions by less than 4 × 10⁻¹⁵ µg/m³ across all 14 fits. The five-position model missed the pre-specified threshold for the spatial test. These are repeatedly studied discovery dates. From the repository root, run `python experiments/factor_screen/gps_average.py` to reproduce the comparison. [Evaluation code](gps_average.py) · [Fold checks](gps_average_folds.csv) · [Decision](gps_average_gate.json).

### Was a forecast of total surface PM2.5 available for campus?

An operational forecast of total PM2.5 could capture pollution changes from sources other than wildfire smoke. Before opening any class PM outcomes, check whether NOAA's archived air-quality forecasts actually cover the Toronto campus. Use one fixed run initialized on the previous calendar day. Verify units, a valid campus grid value, and an archive publication timestamp earlier than the target. Count coverage across the same 37 outdoor hours. Proceed to design a model comparison only if at least 34 hours across six or more dates have verified forecasts. Campus coverage and historical availability still need verification. [NOAA operational air-quality guidance](https://www.weather.gov/sti/stimodeling_airquality_faq).

## December 11 instructor release

The instructor posted [15,937 target rows on ten dates](https://github.com/yovnajunglee/AirBeam-Fall2026/tree/e9c93a302c3824e2689cfe09589c63bcbbe64bdd/data). All rows have a unique identifier, time and coordinates. The release has no setting field. I used the established strict local reference, treating each missing setting as unknown. The separate indoor and outdoor columns in [the scenario table](walk_scenarios.csv) are conditional estimates indexed by zero-based source row. They do not imply observed settings. The single [prediction file](../../submission/predictions.csv) preserves the original unnamed ID, fields and row order.

September 30 occurs in both course files. I removed that whole date from every final walk fit, including fits for later dates. Other instructor dates were already outside development. All seven reserved dates stay out. Three fits cover the ten walk dates using respectively 2, 13 and 20 strictly earlier development dates. The known personal clock corrections use time and rounded coordinates. No target matched an official training row on time and rounded GPS, including checks with the clock advanced by four or five hours. Unzoned times use Toronto civil time. The previous completed Toronto hour matched 14,374 rows. A fresh station check confirmed that November 27 still lacked 10 a.m., 11 a.m. and noon readings. The other 1,563 predictions use the pre-existing spatial fallback. [Per-date cutoffs](../../results/walk_coverage.csv) · [Release checks](../../results/walk_audit.json)

A replay with September 30 excluded gave mean daily RMSE of 3.716 with settings masked and 3.183 with settings present, using the same 34,388 labelled October readings. Settings helped on six of seven dates. These are development checks with a new date exclusion. The baseline holdout numbers elsewhere in the project use a different model and sampling unit. The official prediction error is unknown. I kept both the correction and its settings policy fixed. [October errors](../../results/walk_validation.csv)

Run these from the project root in VS Code after the normal project setup.

```powershell
python experiments/factor_screen/build_walks.py
python src/report.py
python src/package_submission.py
python experiments/factor_screen/verify_walks.py
```

The last check can also request fresh Ontario tables with `--refresh-station`. It shuffles IDs, mixes indoor, outdoor and blank labels, inserts a decoy response and compares the extracted scorer with the original fitted predictions. The archive build also requires byte-identical replay on the released CSV. Once official labels arrive, check that the IDs, times, coordinates and date coverage match, then score the revised file with `python src/predict_walks.py updated_test.csv updated_predictions.csv`. The next question is how much the supplied settings change each walk’s estimate. A new date requires revisiting the training cutoffs.

## Overnight comparison for the released walks

The December 11 predictions stay frozen. The unresolved issue is whether weather, spatial context and independent pollution help on new days when settings are supplied or withheld. The earlier hourly error audit suggests trying time-varying background estimates. On the official rows, 1,563 lookups lack the Downtown hour. An independent regional estimate might be useful on those rows. Autumn variation in September and early October provides limited evidence about colder November conditions.

[Run the comparison](overnight_walks.py) in a Windows VS Code terminal with `python experiments/factor_screen/overnight_walks.py`. Results are checkpointed in `overnight_dec11/`. Start with counts, hourly residuals on screen dates, and coverage of covariates on the released coordinates and times. The model list is fixed before reviewing these tables. Only labelled rows supply the evaluation responses. Only earlier class dates enter each training fold. Exclude September 30, all other instructor dates and all November AirBeam records. Public hourly features end at the previous completed hour. Published historical weather and station archives lack real-time revision guarantees. Street and business layers describe exposure proxies. They cannot locate an actual vehicle or cooking event.

Screen October 5–8 in order on raw readings, both with and without setting. Use October 9, 10 and 12 for a second comparison after recording the shortlist. Each is a previously studied discovery date. The classification models predict a missing setting from earlier training cells. They combine indoor and outdoor estimates probabilistically. For labelled inputs, compare direct predictions and equal-weight blends with the frozen local correction. Test absolute PM, departures from background, log response, separate setting fits, equal hour or day weights, non-linear weather effects, calendar, sunlight, gas, road, food, traffic and building predictors. The detailed configuration list is saved in plan.json.

Select at most two methods per setting policy by mean daily RMSE after requiring lower daily and pooled RMSE than the reference and a favourable daily difference under each single-date omission. If none pass, track one exploratory leader that cannot qualify. For the three later dates, repeat ordinary forecasts, withhold two extra days, remove all Downtown history from the target features, and exclude the 400 m east–west coordinate band of each target plus a 100 m buffer on both sides. The last test refits on each remaining area. A shortlist entry must improve both errors on every regime and survive each single-date omission on the ordinary later dates. Extra component models are diagnostics only. Treat a pass as a reason to investigate transfer on fresh dates. Save incomplete fits and negative results, with no automatic replacement of the project predictions.

## December 12 decision and setting sensitivity

Keep the December 11 fits and provisional estimates. The [overnight comparison](overnight_dec11/decision.json) completed all 129 configurations without a fit failure. None of the four shortlisted alternatives met the decision rule. With supplied labels the local reference had a mean daily RMSE of 2.546 on the three later October discovery dates under ordinary conditions. The shortlisted blend scored 3.483 and the nearest-neighbour model scored 9.151. These are [development results](overnight_dec11/later.csv), with no estimate of the instructor score.

The [course file](https://github.com/yovnajunglee/AirBeam-Fall2026/tree/e9c93a302c3824e2689cfe09589c63bcbbe64bdd/data) was unchanged. I compared the same 15,937 rows under each setting using only frozen models. Indoor and outdoor estimates differ by 3.07 µg/m³ on average in absolute value. November 17 has the largest mean separation at 7.97. The unknown-setting regression puts 12,124 estimates outside the interval between the two setting-specific estimates. Unlabelled training records may represent a different population. Neither the gap nor the position of the unknown estimate measures prediction error. The fresh November 27 public station table still lacks three required hours affecting 1,563 rows.

One exploratory finding for any rows left unlabelled is that a probability-weighted average of the two local estimates (local_logistic) reduced ordinary mean daily RMSE from 3.379 to 2.555 on the three later October dates. This diagnostic was outside the locked shortlist and was noticed after the comparison. It needs genuinely new labelled dates for validation. Do not promote it based on these dates, on the November comparisons or on the reserved dates.

[Setting sensitivity by date](walk_setting_sensitivity.csv) gives the absolute difference between indoor and outdoor estimates. The maximum shift is the larger absolute change from the unknown prediction for each row, averaged within a group. Rows marked all overlap with the availability breakdown. Run from the repository root in the VS Code terminal.

```powershell
python experiments/factor_screen/setting_sensitivity.py --refresh-gap
```

After a setting update, use the following command with the revised course CSV. It accepts reordered IDs, checks the time and coordinates for each ID and compares every prediction to the saved scenarios. The mixed-setting replay and four negative tests passed. This writes a new private CSV, leaving the existing package alone.

```powershell
python experiments/factor_screen/setting_sensitivity.py --revision data/private/revised_test.csv
```

Before packaging, confirm the course coding for indoor and outdoor, review remaining unknown settings, update page 7 and its walk table, then rebuild the archive and verify the revised row order and predictions. A new target or changed coordinate requires a separate review.

## December 12 missing-setting check

See the [paired October results and coverage](setting_bounds/README.md) for the forecast bound, raw error summaries and comparison within 100 m in the same hour of day. The private walk predictions remain unchanged.

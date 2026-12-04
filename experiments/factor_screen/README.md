# Campus PM2.5 factor screen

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

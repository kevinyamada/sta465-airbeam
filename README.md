# AirBeam PM2.5 at the University of Toronto

Kevin Yamada · STA465 Spatial Data Analysis · Fall 2026

[Read the eight-page report](report/AirBeam_Report.pdf) · [Download the writeup and runnable models](submission/AirBeam_submission.zip) · [Personal fitted model](models/personal.json) · [Instructor predictions](submission/predictions.csv) · [Campus walk fits](models/campus_forward.json.gz) · [Session results](results/sessions.csv)

The December 12 report covers all **15,937 instructor rows** across ten days. The [official target file](https://github.com/yovnajunglee/AirBeam-Fall2026/tree/e9c93a302c3824e2689cfe09589c63bcbbe64bdd/data) lacks the setting column. These provisional estimates use the missing-setting model and the Toronto civil clock. The ZIP includes the report, predictions, stored walk fits, personal model, offline scoring code and a personal reading table with setting provenance and no exact coordinates. The [December 12 checks](experiments/factor_screen/README.md#december-12-decision-and-setting-sensitivity) cover the four shortlisted alternatives and the procedure for revised labels.

Nine personal sessions on October 5, 7 and 10 supplied 13,540 readings. The AirBeam and the time-matched Toronto Downtown station both averaged **4.44 µg/m³**. The largest session differences were on October 7, from **2.47 below** the station at midday to **2.89 above** it on the final trip.

On **seven later sampling dates**, the original campus baseline predicted setting-labelled cells with mean daily RMSE **2.92 µg/m³** and MAE **1.69 µg/m³**. The training mean had RMSE 3.64. Adding location to the station, time and setting model reduced RMSE by 0.13 on average. Its paired seven-day bootstrap interval included zero.

The [December 1 outdoor station study](experiments/outdoor/README.md) compares regional PM2.5, weather and road proximity and includes the optional scorer for outdoor targets.

The [expanded model and weather comparison](experiments/search/README.md) tested 268 configurations and 54 ensemble rules. Across seven later dates, the original model had mean daily RMSE 2.92 and the selected ensemble had 3.05 µg/m³.

## Run in VS Code

The project was built with Python 3.13, Git and a Chromium-based browser for PDF export. From the project folder in VS Code:

```sh
python -m pip install -r requirements.txt
python run_project.py
```

**Ctrl+Shift+B** runs the same build and verification task. The first build fetches the class repository. A pinned copy of the personal export, the station cache and clipped City layers are included in this private repository. The first walk build also downloads and verifies the pinned test CSV. Subsequent builds can use the cached files offline. Set `CHROME_BIN` only if the PDF renderer cannot locate Chrome, Chromium or Edge. The build regenerates the standalone HTML, PDF, figures, model coefficients and tables, then checks counts, weekly splits, reported errors and both prediction interfaces.

## Score the instructor walks

From the repository root or the extracted ZIP, use the instructor file for the ten released dates.

```sh
python src/predict_walks.py test.csv replay.csv
```

The scorer keeps the original unnamed ID, dates, timestamps, GPS strings, supplied setting and row order. It appends `pm2_5_prediction` in µg/m³. To apply new labels, use the revised CSV with this command. The original rows lack recorded settings. The scorer accepts indoor = 1, outdoor = 0, text labels and blanks. It ignores sensor and response columns. If the dates change, rebuild the cutoffs before scoring.

Run `python experiments/factor_screen/build_walks.py` in the repository to recreate the pinned release. The locked local correction uses strictly earlier development dates, excluding all ten instructor dates and the seven reserved class dates. September 30 occurs in both files. The three fits use 2, 13 and 20 training dates. The previous completed hour at station 31130 was available for 14,374 rows. The other 1,563 use the offline spatial fallback. [Cutoffs](results/walk_coverage.csv) · [Replay checks](results/walk_audit.json) · [Validation with and without labels](results/walk_validation.csv)

The personal model runs with `python src/predict.py personal_targets.csv estimates.csv --model personal`. The original full-sample campus regression remains available in the repository for the baseline analysis and illustrative maps.

## Sampling and alignment


- The 256,727-row class source is pinned to [revision 34e94bcc](https://github.com/yovnajunglee/AirBeam-Fall2026/tree/34e94bccb4e63eb50567c7e613aaac7b532b0e11). The script hashes the original Git blob so Windows line endings do not affect the check. Both input SHA-256 digests are in [data_audit.json](results/data_audit.json).
- Exactly 11,686 personal records matched the class timestamp in UTC, rounded GPS and PM2.5. The matches were converted once to Toronto time. Seven additional personal observations inside the convex hull of the class coordinates were included. The merged campus set contains 256,734 readings.
- Kevin recorded his usual walks to class and meetings and confirmed that his on-campus sampling was outdoors. The 11,686 matched campus records carry that participant-reported label. The 1,854 unmatched personal records lack timed setting information. Building proximity is stored separately. The annotated export retains session ID, UTC and Toronto time, PM2.5, class match, setting and its source, indoor setting, footprint category and clock-matched station values.
- Classmates' timestamps without a recorded time zone are treated as Toronto civil time. A separate sensitivity run treats those strings as UTC. The personal subset uses its explicit offsets in both versions. Station timestamps come from Ontario’s published civil-time tables, with invalid or missing values kept missing.
- Models average observations within local minute, 50 m cell and reported setting. There are 16,068 campus and 596 personal analysis cells. Spatial ridge regressions use fixed Gaussian basis functions, time-of-day harmonics and partially available setting labels. The report gives the basis spacing, bandwidth, predictors, penalties, model comparisons, residual spatial diagnostics and validation design.

## Project outputs

| File | Contents |
| --- | --- |
| [AirBeam_Report.pdf](report/AirBeam_Report.pdf) / [HTML](report/AirBeam_Report.html) | Writeup, maps of all nine sessions, individual time series, reference comparison and validation |
| [Personal annotated data](results/personal_observations.csv.gz) | One row per personal reading with setting provenance and station comparisons |
| [Session summaries](results/sessions.csv) / [road comparisons](results/route_evidence.csv) | Peaks, durations, matched reference differences and distances to arterial streets |
| [Validation summary](results/validation_summary.csv) / [fold-level errors](results/validation_folds.csv) | Daily, session, area and alternative-clock checks by setting |
| [Held-out class predictions](results/campus_heldout_predictions.csv.gz) | Actuals and model predictions for the last seven class dates |
| [Paired day bootstrap](results/paired_day_differences.json) / [residual variogram](results/residual_variogram.csv) | Uncertainty across days and distance dependence of residuals |
| [Personal model](models/personal.json) / [walk model](models/campus_forward.json.gz) | Fitted coefficients and offline fallback for the released target dates |

The published reference layers are small campus extracts of the [City Centreline](https://open.toronto.ca/dataset/toronto-centreline-tcl/) and [building outlines](https://open.toronto.ca/dataset/topographic-mapping-building-outlines/). The reference air data are from [Ontario station 31130](https://www.airqualityontario.com/history/station.php?stationid=31130). To intentionally refresh those sources use `python src/sources.py station` or `python src/sources.py map`. Source refresh is separate from reproduction of the submitted results.

## Assignment review

| Requirement | Evidence |
| --- | --- |
| Explain where and why I sampled | Pages 1–2 compare the nine session aims and show the routes in a common map extent. |
| Record setting and describe potential sources | Pages 3–4 cover two peaks, repeated routes and arterial proximity. The archive includes the setting and its provenance on each personal reading. No indoor interval or time-stamped source observation was confirmed. |
| Compare personal exposure with the downtown monitor | Pages 1, 3 and 4 distinguish clock-hour matching for description from the previous completed hour for prediction. |
| Predict another trip | Page 4 reports whole-session and whole-date checks. The archive includes the personal spatial model. |
| Combine class and personal data | Page 5 describes the initial merge and coverage. Page 7 describes the stricter timestamp and GPS matching for the walk fits. |
| Evaluate a spatial model | Page 6 compares baseline models on held-out dates and geographic areas. Pages 7–8 state how the individual walk estimates differ from that baseline. |
| Supply model, writeup and predictions | The private ZIP contains the report, runnable scorers, frozen fits, station cache and 15,937 provisional predictions. No instructor outcomes are required. |

The current archive uses the December 11 release. If the course adds settings, verify the revised metadata against the stored IDs and update the report, predictions, package instructions and replay checks together. No coursework has been submitted.

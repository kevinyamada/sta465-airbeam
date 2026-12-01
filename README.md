# AirBeam PM2.5 at the University of Toronto

Kevin Yamada · STA465 Spatial Data Analysis · Fall 2026

[Read the seven-page report](report/AirBeam_Report.pdf) · [Download the writeup and runnable models](submission/AirBeam_submission.zip) · [Personal fitted model](models/personal.json) · [Campus fitted model](models/campus.json) · [Session results](results/sessions.csv)

Nine personal sessions on October 5, 7 and 10 supplied 13,540 readings. The AirBeam and the time-matched Toronto Downtown station both averaged **4.44 µg/m³**. The largest session differences were on October 7, from **2.47 below** the station at midday to **2.89 above** it on the final trip.

On **seven later sampling dates**, the campus model predicted setting-labelled cells with mean daily RMSE **2.92 µg/m³** and MAE **1.69 µg/m³**. The training mean had RMSE 3.64. Adding location to the station, time and setting model reduced RMSE by 0.13 on average. Its paired seven-day bootstrap interval included zero.

The [December 1 outdoor station study](experiments/outdoor/README.md) compares regional PM2.5, weather and road proximity and includes the optional scorer for outdoor targets.

The [expanded model and weather comparison](experiments/search/README.md) tested 268 configurations and 54 ensemble rules. Across seven later dates, the original model had mean daily RMSE 2.92 and the selected ensemble had 3.05 µg/m³.

## Run in VS Code

The project was built with Python 3.13, Git and a Chromium-based browser for PDF export. From the project folder in VS Code:

```sh
python -m pip install -r requirements.txt
python run_project.py
```

**Ctrl+Shift+B** runs the same build and verification task. The first build fetches the class repository. A pinned copy of the personal export, the station cache and clipped City layers are included in this private repository. Later builds can run offline once the class repository is present. Set `CHROME_BIN` only if the PDF renderer cannot locate Chrome, Chromium or Edge. The build regenerates the standalone HTML, PDF, figures, model coefficients and tables, then checks counts, weekly splits, reported errors and both prediction interfaces.

## Score the instructor’s target file

```sh
python src/predict.py targets.csv predictions.csv
```

The scorer takes latitude, longitude, time and indoor/outdoor status. It keeps the original columns, IDs and row order. It fills a recognized empty PM2.5 column or appends `pm2_5_prediction`. Use `--column` for an instructor-specified output name. Offset-free timestamps default to Toronto time. Use `--timezone UTC` if the instructor identifies them as UTC. Explicit offsets always take precedence. Unknown settings are supported. Blank identifiers and leading zeros are preserved as strings.

The saved campus model uses the previous local clock-hour station label when available. The supplied cache covers September 26 through November 27, 2026. Add `--refresh-station` to fetch public hours for a different target period, or use the default offline fallback. For the personal model, pass `--model personal`. The course GitHub tree and visible Quercus materials had training data only on November 28. The files named *heldout* are evaluation on class data. Official scoring awaits instructor rows.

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
| [Personal model](models/personal.json) / [campus model](models/campus.json) | Portable coefficients and embedded offline fallback for the scorer |

The published reference layers are small campus extracts of the [City Centreline](https://open.toronto.ca/dataset/toronto-centreline-tcl/) and [building outlines](https://open.toronto.ca/dataset/topographic-mapping-building-outlines/). The reference air data are from [Ontario station 31130](https://www.airqualityontario.com/history/station.php?stationid=31130). To intentionally refresh those sources use `python src/sources.py station` or `python src/sources.py map`. Source refresh is separate from reproduction of the submitted results.

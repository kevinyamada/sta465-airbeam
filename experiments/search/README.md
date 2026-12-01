# Which campus model should we use?

**Use the original Toronto Downtown station and spatial model for the course predictions.** On the seven later class sampling dates, it achieved a mean daily RMSE of **2.92 µg/m³**. The ensemble selected from the broader search scored **3.05**. The professor and TA’s private test readings will determine the course result. [Original scorer and submission package](https://github.com/kevinyamada/sta465-airbeam/tree/main)

| Model | Mean daily RMSE | Mean daily MAE | Indoor RMSE | Outdoor RMSE |
| --- | ---: | ---: | ---: | ---: |
| Original Downtown station and spatial model | **2.919** | **1.692** | 3.202 | **2.522** |
| Previous model adding regional stations outdoors | 3.133 | 1.884 | 3.202 | 2.758 |
| Ensemble selected on development dates | 3.049 | 1.991 | **2.573** | 3.019 |

All values are in µg/m³. Each sampling date receives equal weight. For a setting-specific column, the average includes dates that have that setting. These evaluations cover 1,289 labelled minute-by-50 m cells containing 34,562 original readings. The ensemble had lower daily RMSE on four dates. Its larger errors on other dates, particularly November 10, gave it a higher average. The paired 95% day-bootstrap interval for ensemble minus original RMSE was −0.40 to +0.82 µg/m³. Seven dates give limited precision. [Day-by-day scores](holdout_by_day.csv) · [Complete evaluation](holdout.json)

Pooling the 1,289 cells into a single RMSE gives 2.892 for the ensemble and 2.900 for the original. Giving every underlying sensor reading equal weight gives 3.084 and 3.034 respectively. Those measures give more influence to dense walks. We selected models using the daily measure.

![Daily model errors for the seven later dates and separate weather feature comparisons on the development dates](validation.png)

## Search and validation

The search screened **268 configurations** on seven blocks of the first 21 sampling dates. Each block held out three consecutive measurement dates. Nineteen dates contained labelled readings. The 34 finalists were also tested one whole labelled date at a time. We compared **54 blend rules**, estimating their weights with each development block left out. The winning rule gave the common ensemble and the setting-specific ensemble equal weight. Its average error across the two development checks was 2.70 µg/m³. Its final weights span 18 distinct model configurations across indoor, outdoor and unknown settings. The adaptive search makes the development results optimistic as estimates of performance on future dates. [Screen](screen_scores.csv) · [Finalists](finalists_scores.csv) · [Ensemble comparisons](ensemble_scores.csv) · [Weights](locked_model.json)

The search included ridge and robust regression, additive splines, approximate Gaussian kernel regression, nearest neighbours, a spatial smoother for earlier dates’ residuals, random forests, Extra Trees, histogram boosting, LightGBM, XGBoost and CatBoost. It varied spatial bandwidth, regularization, tree complexity, training weights, use of unknown settings, log transformation, and prediction relative to recent station baselines. Each fold learned its own imputation and scaling. Code and weights were committed before running the later-date comparison. The original model’s seven-day result had already been reported in the first project analysis. [Frozen selection commit](https://github.com/kevinyamada/sta465-airbeam/commit/e5df1fa922000fdfe1541ab5c7771bdab89f5cb1)

All PM2.5 training outcomes come from the class and matched personal data. Input predictors include coordinates, reported setting, clock time, city road and building layers, and independent public measurements up to the previous posted hour. PM2.5 inputs include the Toronto Downtown, East, North and West monitors, rolling averages over 3 to 24 hours, station differences and trends. The weather features use Toronto City Centre Airport temperature, dew point, humidity, wind speed and direction, rainfall and pressure. The weather timestamps were converted from fixed local standard time to UTC. The analysis keeps the original project’s Toronto-time assumption for class timestamps without a recorded zone. [Ontario air monitoring](https://www.airqualityontario.com/history/summary.php) · [ECCC historical weather](https://climate.weather.gc.ca/) · [Class data](https://github.com/yovnajunglee/AirBeam-Fall2026/tree/main/data)

## Did temperature help?

In a separate development check, the training dates, station and map features, and model settings were held fixed. We changed which weather variables the model could see. Giving Extra Trees the temperature, its six-hour average and its six-hour change lowered its mean daily RMSE by **0.089 µg/m³**. The same inputs raised error for ridge by **0.106** and for LightGBM by **0.053**. Adding the full weather feature set raised error in all three comparisons by **0.092 to 0.115**. These tests used the development dates and were run separately from selection of the final ensemble. [All weather comparisons](weather_ablation.csv)

## Run in VS Code

From the repository root, the original recommendation can score the instructor’s targets with the existing command.

```sh
python src/predict.py targets.csv predictions.csv
```

The fitted research ensemble is included for comparison. It accepts the same coordinates, timestamps and setting labels. It preserves identifiers and row order and supports unknown settings. When public PM2.5 history is unavailable it uses the original model’s fallback. The supplied weather and regional cache covers the project measurement dates. Use `--refresh` to retrieve independent public hours for other dates, `--timezone UTC` for offset-free UTC timestamps, and `--column` if the course specifies an output column.

```sh
python -m pip install -r experiments/search/requirements.txt
python experiments/search/finish.py verify
python experiments/search/finish.py score targets.csv ensemble_predictions.csv
```

To reproduce the numbers with the selection that was fixed before evaluation, open a separate checkout of the freeze commit. It has the predictors, selected weights and input caches for a fresh assessment.

```sh
git worktree add --detach ../airbeam-replay e5df1fa922000fdfe1541ab5c7771bdab89f5cb1
cd ../airbeam-replay
python src/prepare.py
python experiments/search/search.py screen
python experiments/search/search.py finalists
python experiments/search/search.py lock
python experiments/search/finish.py test
python experiments/search/weather_ablation.py
```

The ensemble was refitted on all 28 released class dates after the later-date comparison. The model checksum and training count are in the [fit manifest](fit_manifest.json). The class data folder contained only `train.csv` on December 1.

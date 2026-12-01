# Can extra outdoor measurements improve campus PM2.5 predictions?

Across 19 development dates, using three additional Toronto monitoring stations for **outdoor** targets reduced mean daily RMSE from **3.23 to 3.17 µg/m³**. Outdoor RMSE fell from **3.51 to 3.30**. The candidate had a lower overall RMSE on 13 of 19 dates. The paired uncertainty interval for the average change includes zero. The packaged course model is available on [main](https://github.com/kevinyamada/sta465-airbeam/tree/main).

## Prediction checks

| Use of public data | Indoor and outdoor RMSE | Outdoor RMSE |
| --- | ---: | ---: |
| Existing model with Toronto Downtown background | 3.232 | 3.509 |
| Add Toronto East, North and West for every setting | 3.328 | 3.302 |
| Add the regional stations and airport weather for every setting | 3.653 | 3.655 |
| Add distance to the nearest arterial road to the existing model | 3.219 | 3.489 |
| Use regional stations only when the target is marked outdoor, with nested model selection | **3.166** | **3.302** |

Each date receives equal weight. Each observation is a 50 m cell and minute within a recorded setting. The 21 development dates ran from September 28 to November 8. Nineteen contained labelled observations, with 3,046 outdoor cells and 1,683 indoor cells. The 14 dates with indoor records had an indoor RMSE of 6.05 for both the existing model and the setting-specific version. [All comparisons](validation.csv) · [Daily errors](fold_scores.csv)

The first comparison suggested that regional stations helped outdoors. To investigate that pattern, each of the 19 scoring dates was held out in turn. Using only other dates, an inner whole-day validation chose between the existing model and the version that adds regional stations only outdoors. Its criterion was the mean daily RMSE across both known settings. All 19 inner comparisons selected the setting-specific version. For the overall RMSE change, the paired 95% bootstrap interval was −0.28 to +0.15 µg/m³ across dates. The corresponding outdoor interval was −0.59 to +0.16. The idea for this follow-up came from the same development period. [Nested results](routing_summary.json) · [Selection by date](routing_folds.csv)

The November 9–16 benchmark of **2.92 µg/m³** belongs to the existing model on seven later class sampling dates. Those seven dates played no part in selecting or evaluating this extension. After the comparison, the optional scorer was fitted on all 16,068 class and personal analysis cells across 28 dates, as was the original final model. The instructor and TA retain the official PM2.5 answers. [Course brief](https://q.utoronto.ca/courses/463491/modules/items/8192236)

## What enters the model

- The target is the campus PM2.5 measured in the class and personal data. External monitors provide hourly background concentrations. For outdoor prediction, the candidate uses the previous posted Toronto clock hour and needs observations from at least two of the three extra Ontario stations. It uses their median and its difference from the Downtown reading. When Downtown is unavailable, the regional median supplies the background. Indoor and unknown settings use the existing model. With fewer than two regional observations, all settings use the existing model. [East](https://www.airqualityontario.com/history/station.php?stationid=33003) · [North](https://www.airqualityontario.com/history/station.php?stationid=34021) · [West](https://www.airqualityontario.com/history/station.php?stationid=35125)
- The regional median covered all 4,729 labelled development cells. Downtown covered 4,165. All three airport weather variables were present for 4,260. The weather comparison used temperature, relative humidity and wind speed from Toronto City Centre, with the station’s fixed standard-time timestamps converted to UTC. Each fold estimated its own feature centres. The road comparison used distance to the nearest mapped major or minor arterial and its interaction with reported outdoor setting. [Coverage](coverage.json) · [ECCC historical data](https://climate.weather.gc.ca/) · [City of Toronto road centrelines](https://open.toronto.ca/dataset/toronto-centreline-tcl/)
- A separate AirCasting search checked public session listings from January 2014 through August 2026 for five AirBeam PM sensor names around St. George, before this class began collecting data. Among 537 historical mobile sessions whose route bounding boxes overlapped the map window, six had an outdoor-related title or tag without a mixed-setting term in the title. Six fixed sessions had an outdoor placement flag and coordinates in the window. A route bounding box or walking speed cannot establish the setting of individual readings. The inventory saved counts. No public participant readings were added as campus outcomes. The posted course materials encourage public map data and leave the use of other people's AirBeam readings as training targets unspecified. [AirCasting inventory](aircasting_inventory.json) · [AirCasting API](https://github.com/HabitatMap/AirCasting/blob/master/doc/api.md) · [Class announcement](https://q.utoronto.ca/courses/463491/discussion_topics/3695444)

## Run in VS Code

The fitted candidate and public hourly caches are included. To score a supplied list of target coordinates, timestamps and settings, run from the project root in the VS Code terminal.

```sh
python experiments/outdoor/candidate.py score targets.csv predictions.csv
```

The scorer preserves input rows and identifiers. Use `--refresh-station` if public station hours are needed outside the stored period of September 27 to November 27. Use `--timezone UTC` if the course supplies offset-free UTC timestamps, and `--column NAME` if the course specifies an output column name. An offline run uses the available station hours and the spatial fallback.

To reproduce the comparison in a fresh checkout, install the root requirements and run the following in VS Code. The first command prepares the campus data. The second runs the comparisons, fits the optional model and checks its CSV outputs, setting handling and missing-station fallback. The independent AirCasting metadata inventory can be refreshed with `python experiments/outdoor/inventory.py`.

```sh
python src/prepare.py
python experiments/outdoor/study.py
```

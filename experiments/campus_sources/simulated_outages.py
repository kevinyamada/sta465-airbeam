"""Stress-test a fixed outage rule on later development dates with known Downtown PM."""
import numpy as np
import pandas as pd

from study import DEV, HERE, fit, load_rows, predict_pair
from predictors import environmental_table


def run():
    dates = sorted(DEV)
    rows = load_rows(dates)
    env = environmental_table()
    records = []
    for day in dates[7:]:
        train = rows.loc[rows.date < day]
        test = rows.loc[(rows.date == day) & rows.setting.isin(["Indoor", "Outdoor"])
                        & rows.background.notna()].copy()
        if test.empty:
            continue
        hours = (test.time.dt.floor("h").dt.tz_localize("America/Toronto", ambiguous="NaT")
                 .dt.tz_convert("UTC") - pd.Timedelta(hours=1))
        # Start outage before the first previous-hour reading used by this date.
        cutoff = hours.min()
        gap = (env.dt1 - env.region1).where(env.index < cutoff)
        bias = gap.shift(1).rolling(168, min_periods=24).median()
        regional = hours.map(env.region1)
        calibrated = hours.map((env.region1 + bias).clip(lower=0))
        eligible = calibrated.notna()
        test = test.loc[eligible]
        if test.empty:
            continue
        models = {key: fit(train, spec) for key, spec in
                  [("primary", "station_spatial"), ("fallback", "spatial")]}
        record = dict(day=day, cells=len(test), hours=hours[eligible].nunique())
        for name, background in [("observed", test.background), ("fallback", np.nan),
                                 ("regional", regional), ("calibrated", calibrated)]:
            pred, _ = predict_pair(models, test.assign(background=background))
            record[name] = np.sqrt(np.mean((pred - test.pm)**2))
        records.append(record)
    scores = pd.DataFrame(records)
    scores.to_csv(HERE / "simulated_outage_scores.csv", index=False)
    print(scores.to_string(index=False))
    print(scores[["observed", "fallback", "regional", "calibrated"]].mean())
    print("Cells", scores.cells.sum(), "dates beating fallback",
          (scores.calibrated < scores.fallback).sum(), "of", len(scores))


if __name__ == "__main__":
    run()

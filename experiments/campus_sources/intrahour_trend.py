"""Test whether the last hourly Downtown trend persists within the next hour."""
import numpy as np
import pandas as pd

from study import DEV, HERE, fit, load_rows, predict_pair
from predictors import environmental_table


def run():
    dates = sorted(DEV)
    rows = load_rows(dates)
    station = environmental_table().dt1
    utc = rows.time.dt.tz_localize("America/Toronto", ambiguous="NaT").dt.tz_convert("UTC")
    start = utc.dt.floor("h")
    reference = start - pd.Timedelta(hours=1)
    last = reference.map(station)
    previous = (reference - pd.Timedelta(hours=1)).map(station)
    elapsed = (utc - start).dt.total_seconds() / 3600
    # Fix half-strength extrapolation in advance to limit sensitivity to hourly noise.
    correction = 0.5 * elapsed * (last - previous)
    eligible = rows.setting.eq("Outdoor") & rows.background.eq(last) & correction.notna()
    records = []
    for day in dates[7:]:
        train = rows.loc[rows.date < day]
        test = rows.loc[(rows.date == day) & rows.setting.isin(["Indoor", "Outdoor"])]
        if test.empty:
            continue
        models = {key: fit(train, spec) for key, spec in
                  [("primary", "station_spatial"), ("fallback", "spatial")]}
        take = eligible.loc[test.index]
        preds = {}
        for label, direction in [("original", 0), ("momentum", 1), ("reversal", -1)]:
            inputs = test.copy()
            idx = inputs.index[take]
            inputs.loc[idx, "background"] = (last.loc[idx] + direction * correction.loc[idx]).clip(lower=0)
            preds[label], _ = predict_pair(models, inputs)
        for label, mask in [("all", np.ones(len(test), dtype=bool)),
                            ("outdoor", test.setting.eq("Outdoor").to_numpy())]:
            if mask.any():
                loss = {k: np.sqrt(np.mean((v[mask] - test.pm.to_numpy()[mask])**2))
                        for k, v in preds.items()}
                records.append(dict(day=day, subset=label, cells=int(mask.sum()),
                                    eligible=int((take & mask).sum()), **loss))
    scores = pd.DataFrame(records)
    scores.to_csv(HERE / "intrahour_trend_scores.csv", index=False)
    print(scores.groupby("subset")[["original","momentum","reversal"]].mean())
    print(scores.groupby("subset")[["cells","eligible"]].sum())


if __name__ == "__main__":
    run()

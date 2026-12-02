"""Test geometric daylight as an outdoor predictor across the autumn clock change."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from study import DEV, HERE, features, fit, load_rows, predict_pair


def daylight(rows):
    utc = rows.time.dt.tz_localize("America/Toronto", ambiguous="NaT").dt.tz_convert("UTC")
    hour = utc.dt.hour + utc.dt.minute / 60 + utc.dt.second / 3600
    phase = 2 * np.pi / 365 * (utc.dt.dayofyear - 1 + (hour - 12) / 24)
    # Approximate solar declination and equation of time using annual harmonics.
    decl = (0.006918 - 0.399912*np.cos(phase) + 0.070257*np.sin(phase)
            - 0.006758*np.cos(2*phase) + 0.000907*np.sin(2*phase)
            - 0.002697*np.cos(3*phase) + 0.00148*np.sin(3*phase))
    minutes = 229.18*(0.000075 + 0.001868*np.cos(phase) - 0.032077*np.sin(phase)
                      - 0.014615*np.cos(2*phase) - 0.040849*np.sin(2*phase))
    angle = np.deg2rad(15*(hour - 12) + rows.lon + minutes/4)
    lat = np.deg2rad(rows.lat)
    elevation_sine = np.sin(lat)*np.sin(decl) + np.cos(lat)*np.cos(decl)*np.cos(angle)
    return elevation_sine.clip(lower=0).fillna(0) * rows.setting.eq("Outdoor")


def evaluate(solar_feature):
    dates = sorted(DEV)
    rows = load_rows(dates)
    sun = solar_feature(rows)
    records = []
    for day in dates[7:]:
        train = rows.loc[rows.date < day]
        test = rows.loc[(rows.date == day) & rows.setting.isin(["Indoor", "Outdoor"])]
        if test.empty:
            continue
        models = {key: fit(train, spec) for key, spec in
                  [("primary", "station_spatial"), ("fallback", "spatial")]}
        original, covered = predict_pair(models, test)
        candidate = original.copy()
        for key, mask in [("primary", covered), ("fallback", ~covered)]:
            take = mask & test.setting.eq("Outdoor").to_numpy()
            if not take.any():
                continue
            model = models[key]
            def design(part):
                old = features(part, model["spec"], model["background_fill"])
                return np.column_stack((old, sun.loc[part.index]))
            ridge = Ridge(alpha=model["alpha"], solver="cholesky").fit(design(train), train.pm)
            candidate[take] = np.maximum(0, ridge.predict(design(test.loc[take])))
        for label, subset in [("all", test.index), ("outdoor", test.index[test.setting == "Outdoor"])]:
            selected = test.index.isin(subset)
            if selected.any():
                records.append(dict(day=day, subset=label, cells=len(subset),
                    original=np.sqrt(np.mean((original[selected]-test.loc[subset,"pm"])**2)),
                    daylight=np.sqrt(np.mean((candidate[selected]-test.loc[subset,"pm"])**2))))
    return pd.DataFrame(records)


def run():
    scores = evaluate(daylight)
    scores.to_csv(HERE / "daylight_scores.csv", index=False)
    print(scores.groupby("subset")[["original","daylight"]].mean())
    print(scores.groupby("subset").cells.sum())


if __name__ == "__main__":
    run()

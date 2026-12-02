"""Test a fixed two-week training half-life for later campus walks."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from study import DEV, HERE, features, fit, load_rows, predict_pair


def run():
    dates = sorted(DEV)
    rows = load_rows(dates)
    records = []
    for day in dates[7:]:
        train = rows.loc[rows.date < day]
        test = rows.loc[rows.date.eq(day) & rows.setting.isin(["Indoor", "Outdoor"])]
        if test.empty:
            continue
        age = (pd.Timestamp(day) - pd.to_datetime(train.date)).dt.days
        assert age.min() > 0
        weights = np.exp2(-age / 14)
        weights /= weights.mean()
        models = {key: fit(train, spec) for key, spec in
                  [("primary", "station_spatial"), ("fallback", "spatial")]}
        original, covered = predict_pair(models, test)
        updated = original.copy()
        for key, take in [("primary", covered), ("fallback", ~covered)]:
            if not take.any():
                continue
            model = models[key]
            spec, fill = model["spec"], model["background_fill"]
            x = features(train, spec, fill)
            ridge = Ridge(alpha=model["alpha"], solver="cholesky")
            ridge.fit(x, train.pm, sample_weight=weights)
            updated[take] = np.maximum(0, ridge.predict(features(test.loc[take], spec, fill)))
        for subset, part in [("all", test), ("outdoor", test.loc[test.setting.eq("Outdoor")])]:
            if part.empty:
                continue
            take = test.index.isin(part.index)
            records.append(dict(day=day, subset=subset, cells=len(part),
                original=np.sqrt(np.mean((original[take] - part.pm.to_numpy())**2)),
                recent=np.sqrt(np.mean((updated[take] - part.pm.to_numpy())**2))))
    scores = pd.DataFrame(records)
    baseline = pd.read_csv(HERE / "date_ensemble_scores.csv")
    keys = ["day", "subset", "cells"]
    paired = scores.merge(baseline[keys + ["original"]], on=keys, validate="one_to_one")
    assert len(paired) == len(scores) == len(baseline)
    np.testing.assert_allclose(paired.original_x, paired.original_y)
    scores.to_csv(HERE / "recency_weight_scores.csv", index=False)
    print(scores.groupby("subset")[["original","recent"]].mean())
    print(scores.assign(win=scores.recent < scores.original).groupby("subset").win.sum())


if __name__ == "__main__":
    run()

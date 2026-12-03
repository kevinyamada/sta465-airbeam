"""Test whether the outdoor station slope varies along the two campus axes."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from setting_pooling import DEV, HERE, design, fit, load_rows
from study import xy
from temporal_gap import adjusted_predictions


def matrix(rows, fill):
    base = design(rows, "station_spatial", fill, False)
    x, y = xy(rows.lon, rows.lat)
    background = (rows.background.fillna(fill) - fill) / 5
    exposure = background * rows.setting.eq("Outdoor")
    return np.column_stack((base, exposure * x / 1000, exposure * y / 1000))


def run():
    rows = load_rows(DEV)
    results = []
    for day in sorted(DEV)[7:]:
        train = rows.loc[rows.date < day]
        test = rows.loc[rows.date.eq(day) & rows.setting.isin(["Indoor", "Outdoor"])]
        if test.empty:
            continue
        baseline = adjusted_predictions(train, test)
        candidate = baseline.copy()
        take = test.setting.eq("Outdoor") & test.background.notna()
        if take.any():
            model = fit(train, "station_spatial")
            fill = model["background_fill"]
            reg = Ridge(alpha=model["alpha"], solver="cholesky").fit(matrix(train, fill), train.pm)
            candidate[take] = np.maximum(0, reg.predict(matrix(test.loc[take], fill)))
        for label, mask in [("all", np.ones(len(test), bool)), ("outdoor", test.setting.eq("Outdoor"))]:
            if mask.any():
                truth = test.pm[mask].to_numpy()
                results.append(dict(day=day, subset=label, cells=int(mask.sum()),
                                    baseline=np.sqrt(np.mean((baseline[mask]-truth)**2)),
                                    gradient=np.sqrt(np.mean((candidate[mask]-truth)**2))))
    scores = pd.DataFrame(results)
    keys = ["day", "subset", "cells"]
    previous = pd.read_csv(HERE / "station_hinge_scores.csv")
    paired = scores.merge(previous[keys + ["original", "hinge"]], on=keys, validate="one_to_one")
    assert len(paired) == len(scores) == len(previous)
    np.testing.assert_allclose(paired.baseline, paired.original)
    paired.drop(columns="original").to_csv(HERE / "station_gradient_scores.csv", index=False)
    print(paired.assign(wins=paired.gradient < paired.baseline).groupby("subset").agg(
        dict(baseline="mean", gradient="mean", hinge="mean", wins="sum")))


if __name__ == "__main__":
    run()

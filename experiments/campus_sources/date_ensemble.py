"""Test whether omitting one training date per member stabilizes forward predictions."""
import numpy as np
import pandas as pd

from study import DEV, HERE, fit, load_rows, predict_pair


def score_rows(train, test):
    models = {name: fit(train, spec) for name, spec in
              [("primary", "station_spatial"), ("fallback", "spatial")]}
    return predict_pair(models, test)[0]


def run():
    dates = sorted(DEV)
    rows = load_rows(dates)
    records = []
    for day in dates[7:]:
        train = rows.loc[rows.date < day]
        test = rows.loc[rows.date.eq(day) & rows.setting.isin(["Indoor", "Outdoor"])]
        if test.empty:
            continue
        original = score_rows(train, test)
        members = np.stack([score_rows(train.loc[train.date.ne(omit)], test)
                            for omit in train.date.unique()])
        predictions = {"original": original, "mean": members.mean(axis=0),
                       "median": np.median(members, axis=0)}
        for subset, part in [("all", test), ("outdoor", test.loc[test.setting.eq("Outdoor")])]:
            if part.empty:
                continue
            take = test.index.isin(part.index)
            errors = {name: np.sqrt(np.mean((pred[take] - part.pm.to_numpy())**2))
                      for name, pred in predictions.items()}
            records.append(dict(day=day, subset=subset, cells=len(part),
                                members=len(members), **errors))
    scores = pd.DataFrame(records)
    reference = pd.read_csv(HERE / "intrahour_trend_scores.csv")
    keys = ["day", "subset", "cells"]
    checked = scores.merge(reference[keys + ["original"]], on=keys, validate="one_to_one")
    assert len(checked) == len(scores) == len(reference)
    np.testing.assert_allclose(checked.original_x, checked.original_y)
    print(scores.groupby("subset")[["original", "mean", "median"]].mean())
    print(scores.assign(median_wins=scores["median"] < scores.original)
          .groupby("subset").median_wins.sum())
    scores.to_csv(HERE / "date_ensemble_scores.csv", index=False)


if __name__ == "__main__":
    run()

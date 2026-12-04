"""Test whether a major road's association with outdoor PM is stronger in light wind."""
import numpy as np
import pandas as pd

from daylight import HERE, evaluate
from predictors import environmental_table, make_features


def run():
    env = environmental_table()

    def terms(rows):
        f = make_features(rows, env)
        assert rows.index.equals(f.index)
        light = 1 / (1 + f.wind.clip(lower=0) / 10)
        return pd.DataFrame(dict(road=f.out_road, light=f.outdoor * light.fillna(0),
                                 wind_missing=f.outdoor * light.isna(),
                                 interaction=f.out_road * light.fillna(0)))

    control = evaluate(lambda rows: terms(rows).drop(columns="interaction"))
    candidate = evaluate(terms)
    keys = ["day", "subset", "cells"]
    scores = control.rename(columns={"daylight": "additive"}).merge(
        candidate.rename(columns={"daylight": "interaction"}), on=keys, validate="one_to_one",
        suffixes=("", "_check"))
    reference = pd.read_csv(HERE / "wet_road_scores.csv")
    check = scores.merge(reference[keys + ["original"]], on=keys, validate="one_to_one")
    assert len(check) == len(scores) == len(reference)
    np.testing.assert_allclose(check.original_x, check.original_y)
    np.testing.assert_allclose(scores.original, scores.pop("original_check"))
    scores.to_csv(HERE / "wind_road_scores.csv", index=False)
    print(scores.groupby("subset")[["original", "additive", "interaction"]].mean())
    print(scores.assign(win=scores.interaction < scores.original).groupby("subset").win.sum())


if __name__ == "__main__":
    run()

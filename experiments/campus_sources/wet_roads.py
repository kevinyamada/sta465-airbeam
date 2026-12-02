"""Test whether recent rain changes the association of outdoor PM with arterial roads."""
import numpy as np
import pandas as pd

from daylight import HERE, evaluate
from predictors import environmental_table, make_features


def run():
    env = environmental_table()
    env["rain_complete"] = env.rain.rolling(6, min_periods=6).sum()
    counts = {}

    def design(rows):
        f = make_features(rows, env)
        assert rows.index.equals(f.index)
        outside = f.outdoor
        wet = outside * f.rain_complete.gt(0)
        terms = pd.DataFrame(dict(road=f.out_road, wet=wet,
                                  missing=outside*f.rain_complete.isna()))
        terms["wet_road"] = wet * f.road
        counts["wet"] = set(rows.loc[wet.eq(1), "date"])
        return terms

    # Same design and ridge penalty, with one added interaction in the second fit.
    terms = {}
    def base(rows):
        terms["all"] = design(rows)
        return terms["all"].drop(columns="wet_road")

    control = evaluate(base).rename(columns={"daylight": "additive"})
    candidate = evaluate(lambda rows: terms["all"].loc[rows.index]).rename(
        columns={"daylight": "interaction"})
    keys = ["day", "subset", "cells"]
    scores = control.merge(candidate, on=keys, validate="one_to_one", suffixes=("", "_check"))
    np.testing.assert_allclose(scores.original, scores.pop("original_check"))
    scores["wet_date"] = scores.day.isin(counts["wet"])
    scores.to_csv(HERE / "wet_road_scores.csv", index=False)
    print(scores.groupby("subset")[["original", "additive", "interaction"]].mean())
    print("Evaluated dates with outdoor rain exposure:", scores.loc[scores.wet_date,"day"].nunique())


if __name__ == "__main__":
    run()

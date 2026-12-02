"""Compare seasonal daylight to an identical feature traced on one fixed civil date."""
import numpy as np
import pandas as pd

from daylight import HERE, daylight, evaluate


def clock_control(rows):
    # The reference date is the autumn equinox period, in Toronto daylight time.
    clock = rows.time - rows.time.dt.normalize()
    return daylight(rows.assign(time=pd.Timestamp("2026-09-22") + clock))


def run():
    fixed = evaluate(clock_control)
    actual = pd.read_csv(HERE / "daylight_scores.csv")
    scores = actual.merge(fixed, on=["day", "subset", "cells"], validate="one_to_one",
                          suffixes=("", "_fixed"))
    assert len(scores) == len(actual) == len(fixed)
    np.testing.assert_allclose(scores.original, scores.original_fixed)
    scores = scores.rename(columns={"daylight_fixed": "fixed_date"}).drop(columns="original_fixed")
    scores.to_csv(HERE / "daylight_clock_control_scores.csv", index=False)
    print(scores.groupby("subset")[["original", "daylight", "fixed_date"]].mean())
    all_dates = scores[scores.subset == "all"]
    print("Seasonal beats fixed:", (all_dates.daylight < all_dates.fixed_date).sum(),
          "of", len(all_dates))


if __name__ == "__main__":
    run()

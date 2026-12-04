"""Locate residual variation using September/October discovery dates only."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "campus_sources"))
from temporal_gap import DEV, adjusted_predictions, load_rows
from study import xy

DISCOVERY = sorted(day for day in DEV if day < "2026-11-01")
CHECK = sorted(set(DEV) - set(DISCOVERY))


def metrics(rows, predictions):
    error = predictions - rows.pm.to_numpy()
    raw_sse = np.sum(rows.n * error**2 + (rows.sumsq - rows.n * rows.pm**2).clip(lower=0))
    return dict(cells=len(rows), readings=int(rows.n.sum()), sse=float(error @ error),
                raw_sse=float(raw_sse), bias=float(error.mean()),
                rmse=float(np.sqrt(np.mean(error**2))))


def run():
    rows = load_rows(DISCOVERY)
    held = []
    for day in DISCOVERY[7:]:
        train = rows.loc[rows.date < day]
        test = rows.loc[rows.date.eq(day) & rows.setting.isin(["Indoor", "Outdoor"])].copy()
        if test.empty:
            continue
        test["error"] = adjusted_predictions(train, test) - test.pm
        for setting, group in test.groupby("setting"):
            history = train.loc[train.setting.eq(setting)]
            if history.empty:
                test.loc[group.index, "distance"] = np.inf
            else:
                tree = cKDTree(np.column_stack(xy(history.lon, history.lat)))
                test.loc[group.index, "distance"] = tree.query(np.column_stack(xy(group.lon, group.lat)))[0]
        held.append(test)
    tested = pd.concat(held)
    tested["hour"] = tested.time.dt.floor("h")
    reference = pd.read_csv(HERE.parent / "campus_sources/station_hinge_scores.csv")
    summary = []
    for setting, block in [("all", tested), *tested.groupby("setting")]:
        total = np.square(block.error).sum()
        day_signal = np.square(block.groupby("date").error.transform("mean")).sum()
        hour_signal = np.square(block.groupby("hour").error.transform("mean")).sum()
        summary.append(dict(setting=setting, cells=len(block), dates=block.date.nunique(),
                            hours=block.hour.nunique(), prior_distance_median_m=block.distance.median(),
                            within_50m_fraction=block.distance.le(50).mean(),
                            day_offset_sse_fraction=day_signal / total,
                            additional_hour_sse_fraction=(hour_signal-day_signal) / total,
                            within_hour_sse_fraction=1-hour_signal / total))
        if setting in ("all", "Outdoor"):
            observed = block.groupby("date").error.apply(lambda x: np.sqrt(np.mean(x**2)))
            ref = reference.loc[reference.subset.eq(setting.lower())].set_index("day")
            np.testing.assert_allclose(observed, ref.loc[observed.index, "original"])
    result = pd.DataFrame(summary)
    result.to_csv(HERE / "discovery_error.csv", index=False)
    print(result.round(3).to_string(index=False))
    cells = rows.groupby(["date", "setting"]).agg(cells=("pm","size"), hours=("time",lambda x: x.dt.floor("h").nunique()),
                                                  pm_median=("pm","median"), station_median=("background","median"))
    cells.to_csv(HERE / "discovery_coverage.csv")
    print("Discovery dates", len(DISCOVERY), "later development dates set aside", len(CHECK))


if __name__ == "__main__":
    run()

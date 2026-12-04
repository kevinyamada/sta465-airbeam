"""Replay the candidate CSV scorer and measure whole-date sensitivity without model selection."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from discovery_audit import CHECK, HERE, load_rows


def run():
    scores = pd.read_csv(HERE / "factor_confirm_days.csv")
    days = []
    for scenario, part in scores.loc[scores.subset.eq("all")].groupby("scenario"):
        paired = part.pivot(index="day", columns="model", values="rmse")
        delta = paired.local_anomaly - paired.adjusted
        dropped = (delta.sum() - delta) / (len(delta) - 1)
        days.append(dict(scenario=scenario, days=len(delta), wins=int(delta.lt(0).sum()),
                         largest_delta_omitting_one=float(dropped.max()), smallest_delta_omitting_one=float(dropped.min())))
    rows = load_rows(CHECK)
    rows = rows.loc[rows.setting.isin(["Indoor","Outdoor"])].sample(frac=1, random_state=465).reset_index(drop=True)
    inputs = rows[["time","lon","lat","setting"]].assign(row_id=np.arange(len(rows)))
    # Add a repeated row to test row preservation and an independent timestamp with no cached station hour.
    sample = inputs.iloc[[0]].copy()
    extended = pd.concat([inputs, sample.assign(row_id=len(rows)),
                          sample.assign(time=pd.Timestamp("2026-12-01 10:30"), row_id=len(rows)+1)], ignore_index=True)
    with TemporaryDirectory() as folder:
        source, dest = Path(folder)/"inputs.csv", Path(folder)/"predictions.csv"
        extended.to_csv(source, index=False)
        subprocess.run([sys.executable, str(HERE/"score_local.py"), str(source), str(dest)], check=True)
        predicted = pd.read_csv(dest)
        np.testing.assert_array_equal(predicted.row_id, extended.row_id)
        values = predicted.pm2_5_prediction
        assert len(values) == len(extended) and np.isfinite(values).all() and values.ge(0).all()
        assert values.iloc[len(rows)] == values.iloc[0]
        comparison = rows.assign(error=values.iloc[:len(rows)].to_numpy()-rows.pm)
        for subset, part in [("all", comparison), *comparison.groupby("setting")]:
            actual = part.groupby("date").error.apply(lambda v: np.sqrt(np.mean(v**2)))
            expected = scores.loc[scores.scenario.eq("november_forward") & scores.subset.eq(subset)
                                  & scores.model.eq("local_anomaly")].set_index("day")
            np.testing.assert_allclose(actual, expected.loc[actual.index, "rmse"], atol=1e-5, rtol=0)
    summary = dict(replayed_labelled_cells=len(rows), repeated_row_checked=True,
                   missing_station_prediction_checked=True, sensitivity=days)
    (HERE/"local_verification.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    run()

"""Evaluate regional substitution in gaps in the previous-hour Downtown record."""
import numpy as np
import pandas as pd

from study import DEV, BLOCKS, HERE, fit, load_rows, predict_pair
from predictors import environmental_table


def run():
    rows = load_rows(DEV)
    env = environmental_table()
    region = env.region1
    bias = (env.dt1 - region).shift(1).rolling(168, min_periods=24).median()
    hours = rows.time.dt.floor("h").dt.tz_localize(
        "America/Toronto", ambiguous="NaT", nonexistent="NaT"
    ).dt.tz_convert("UTC") - pd.Timedelta(hours=1)
    regional = hours.map(region)
    calibrated = hours.map((region + bias).clip(lower=0))
    # Compare the two substitutes on identical rows.
    eligible = rows.background.isna() & calibrated.notna()
    records = []
    for split, groups in [("day", [[day] for day in DEV]), ("block", BLOCKS)]:
        for group in groups:
            held = rows.date.isin(group)
            test = rows.loc[held & rows.setting.isin(["Outdoor", "Indoor"])]
            if test.empty:
                continue
            models = {key: fit(rows.loc[~held], spec) for key, spec in
                      [("primary", "station_spatial"), ("fallback", "spatial")]}
            affected = eligible.loc[test.index]
            for name, replacement in [("original", None), ("regional", regional),
                                      ("calibrated", calibrated)]:
                inputs = test.copy()
                if replacement is not None:
                    idx = inputs.index[affected]
                    inputs.loc[idx, "background"] = replacement.loc[idx]
                pred, _ = predict_pair(models, inputs)
                scored = test.assign(sq=(pred - test.pm)**2, affected=affected)
                for day, part in scored.groupby("date"):
                    records.append(dict(split=split, day=day, model=name,
                                        n=len(part), affected=int(part.affected.sum()),
                                        rmse=np.sqrt(part.sq.mean()),
                                        affected_rmse=np.sqrt(part.loc[part.affected, "sq"].mean())))
    scores = pd.DataFrame(records)
    table = scores.groupby(["split", "model"]).agg(
        rmse=("rmse", "mean"), affected=("affected", "sum"),
        affected_dates=("affected", lambda x: (x > 0).sum()),
        affected_rmse=("affected_rmse", "mean"))
    assert np.isclose(table.loc[("day", "original"), "rmse"], 3.23177194577, atol=1e-7, rtol=0)
    scores.to_csv(HERE / "gap_calibration_scores.csv", index=False)
    print(table.to_string())


if __name__ == "__main__":
    run()

"""Limit exceptional Downtown-regional differences using prior stationary-monitor hours."""
import numpy as np
import pandas as pd

from study import DEV, HERE, fit, load_rows, predict_pair
from predictors import environmental_table


def run():
    dates = sorted(DEV)
    rows = load_rows(dates)
    env = environmental_table()
    past = (env.dt1 - env.region1).shift(1).rolling(168, min_periods=24)
    lo, hi = past.quantile(0.25), past.quantile(0.75)
    spread = hi - lo
    clipped = (env.dt1 - env.region1).clip(lo - 1.5 * spread, hi + 1.5 * spread)
    adjusted = (env.region1 + clipped).clip(lower=0).where(lo.notna() & hi.notna())
    hours = (rows.time.dt.floor("h").dt.tz_localize("America/Toronto", ambiguous="NaT")
             .dt.tz_convert("UTC") - pd.Timedelta(hours=1))
    proposed = hours.map(adjusted)
    valid = rows.background.notna() & proposed.notna() & hours.map(env.dt1).eq(rows.background)
    changed = valid & ~np.isclose(rows.background, proposed, equal_nan=True)
    records = []
    for day in dates[7:]:
        train = rows.loc[rows.date < day]
        test = rows.loc[(rows.date == day) & rows.setting.isin(["Indoor", "Outdoor"])]
        if test.empty:
            continue
        models = {key: fit(train, spec) for key, spec in
                  [("primary", "station_spatial"), ("fallback", "spatial")]}
        take = changed.loc[test.index]
        inputs = test.copy()
        inputs.loc[take, "background"] = proposed.loc[test.index[take]]
        base, _ = predict_pair(models, test)
        pred, _ = predict_pair(models, inputs)
        assert np.array_equal(base[~take], pred[~take])
        records.append(dict(day=day, cells=len(test), changed=int(take.sum()),
                            changed_hours=hours.loc[test.index[take]].nunique(),
                            original=np.sqrt(np.mean((test.pm - base)**2)),
                            clipped=np.sqrt(np.mean((test.pm - pred)**2))))
    scores = pd.DataFrame(records)
    scores.to_csv(HERE / "station_disagreement_scores.csv", index=False)
    print(scores.to_string(index=False))
    print(scores[["original", "clipped"]].mean())
    print(scores[["changed", "changed_hours"]].sum())


if __name__ == "__main__":
    run()

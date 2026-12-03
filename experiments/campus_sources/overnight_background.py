"""Test whether the last complete night's monitor level adds to the previous hour."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from setting_pooling import DEV, HERE, design, fit, load_rows
from predictors import environmental_table


def run():
    rows = load_rows(DEV)
    station = environmental_table().dt1.tz_convert("America/Toronto")
    night = station.loc[station.index.hour < 6]
    grouped = night.groupby(night.index.date)
    medians = grouped.median().where(grouped.count() >= 4)
    # Apply only after the full midnight-to-06:00 window has elapsed locally.
    level = rows.time.dt.date.map(medians).where(rows.time.dt.hour >= 6)
    valid = level.notna() & rows.background.notna() & rows.setting.eq("Outdoor")
    gap = ((level - rows.background) / 5).where(valid, 0)
    records = []
    for day in sorted(DEV)[7:]:
        train = rows.loc[rows.date < day]
        test = rows.loc[rows.date.eq(day) & rows.setting.isin(["Indoor","Outdoor"])]
        if test.empty:
            continue
        preds = {name: np.zeros(len(test)) for name in ["baseline","night"]}
        for covered, spec in [(True, "station_spatial"), (False, "spatial")]:
            take = test.background.notna().to_numpy() == covered
            if not take.any():
                continue
            model = fit(train, spec)
            x = design(train, spec, model["background_fill"], False)
            target = test.loc[take]
            xt = design(target, spec, model["background_fill"], False)
            ridge = Ridge(alpha=model["alpha"], solver="cholesky").fit(x, train.pm)
            preds["baseline"][take] = np.maximum(0, ridge.predict(xt))
            preds["night"][take] = preds["baseline"][take]
            eligible = valid.loc[target.index]
            if eligible.any():
                xt_extra = np.column_stack((xt[eligible], gap.loc[target.index[eligible]]))
                ridge.fit(np.column_stack((x, gap.loc[train.index])), train.pm)
                preds["night"][valid.loc[test.index].to_numpy() & take] = np.maximum(0, ridge.predict(xt_extra))
        for label, mask in [("all", np.ones(len(test), bool)), ("outdoor", test.setting.eq("Outdoor"))]:
            if mask.any():
                errors = {k: np.sqrt(np.mean((v[mask]-test.pm[mask].to_numpy())**2))
                          for k, v in preds.items()}
                records.append(dict(day=day, subset=label, cells=int(mask.sum()),
                                    eligible=int(valid.loc[test.index[mask]].sum()), **errors))
    scores = pd.DataFrame(records)
    ref = pd.read_csv(HERE / "sqrt_response_scores.csv")
    checked = scores.merge(ref, on=["day","subset","cells"], validate="one_to_one")
    assert len(checked) == len(scores) == len(ref)
    np.testing.assert_allclose(checked.baseline_x, checked.baseline_y)
    scores.to_csv(HERE / "overnight_background_scores.csv", index=False)
    print(scores.groupby("subset").agg(dict(baseline="mean", night="mean", eligible="sum")))


if __name__ == "__main__":
    run()

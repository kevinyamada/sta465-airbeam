"""Test one change in the outdoor response to higher previous-hour Downtown PM."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from setting_pooling import DEV, HERE, design, fit, load_rows
from temporal_gap import adjusted_predictions


def run(gap_days=0):
    rows = load_rows(DEV)
    records = []
    for day in sorted(DEV)[7:]:
        cutoff = pd.Timestamp(day) - pd.Timedelta(days=gap_days)
        train = rows.loc[rows.time < cutoff]
        assert train.time.max() < cutoff
        test = rows.loc[rows.date.eq(day) & rows.setting.isin(["Indoor","Outdoor"])]
        if test.empty:
            continue
        original = adjusted_predictions(train, test)
        updated = original.copy()
        # Each previously sampled outdoor station hour gets one vote in the knot.
        outdoor = train.loc[train.setting.eq("Outdoor") & train.background.notna()]
        hourly = outdoor.groupby(outdoor.time.dt.floor("h")).background.first()
        knot = hourly.quantile(0.75)
        assert pd.notna(knot)
        take = test.setting.eq("Outdoor") & test.background.notna()
        if take.any():
            model = fit(train, "station_spatial")
            def matrix(part):
                base = design(part, "station_spatial", model["background_fill"], False)
                hinge = (part.background - knot).clip(lower=0).fillna(0)/5
                return np.column_stack((base, hinge * part.setting.eq("Outdoor")))
            reg = Ridge(alpha=model["alpha"], solver="cholesky").fit(matrix(train), train.pm)
            updated[take] = np.maximum(0, reg.predict(matrix(test.loc[take])))
        for label, mask in [("all", np.ones(len(test), bool)), ("outdoor", test.setting.eq("Outdoor"))]:
            if mask.any():
                truth = test.pm[mask].to_numpy()
                records.append(dict(day=day, subset=label, cells=int(mask.sum()), knot=knot,
                                    above=int((mask & take & test.background.gt(knot)).sum()),
                                    original=np.sqrt(np.mean((original[mask]-truth)**2)),
                                    hinge=np.sqrt(np.mean((updated[mask]-truth)**2))))
    scores = pd.DataFrame(records)
    reference = "temporal_gap_scores.csv" if gap_days else "overnight_background_scores.csv"
    comparison = "adjusted" if gap_days else "baseline"
    ref = pd.read_csv(HERE / reference)[["day", "subset", "cells", comparison]]
    paired = scores.merge(ref, on=["day","subset","cells"], validate="one_to_one")
    assert len(paired) == len(scores) == len(ref)
    np.testing.assert_allclose(paired.original, paired[comparison])
    filename = f"station_hinge_gap{gap_days}_scores.csv" if gap_days else "station_hinge_scores.csv"
    scores.to_csv(HERE / filename, index=False)
    print(scores.assign(win=scores.hinge < scores.original).groupby("subset").win.sum())
    print(scores.groupby("subset").agg(dict(original="mean", hinge="mean", above="sum")))


if __name__ == "__main__":
    run()

"""Absorb temporary shifts on unknown-setting training dates with penalized intercepts."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from setting_pooling import DEV, HERE, design, fit, load_rows


def run():
    rows = load_rows(DEV)
    records = []
    for day in sorted(DEV)[7:]:
        train = rows.loc[rows.date < day]
        test = rows.loc[rows.date.eq(day)]
        unknown = ~train.setting.isin(["Indoor", "Outdoor"])
        dates = sorted(train.loc[unknown, "date"].unique())
        offsets = np.column_stack([(unknown & train.date.eq(d)).to_numpy() for d in dates])
        predictions = {name: np.full(len(test), np.nan) for name in ["shared", "offsets"]}
        for covered, spec in [(True, "station_spatial"), (False, "spatial")]:
            take = test.background.notna().to_numpy() == covered
            if not take.any():
                continue
            model = fit(train, spec)
            fill = model["background_fill"]
            x = design(train, spec, fill, False)
            xt = design(test.loc[take], spec, fill, False)
            for name, matrix in [("shared", x), ("offsets", np.column_stack((x, offsets)))]:
                reg = Ridge(alpha=model["alpha"], solver="cholesky").fit(matrix, train.pm)
                # All date-specific columns are zero for the unseen prediction date.
                predictions[name][take] = np.maximum(0, reg.intercept_ + xt @ reg.coef_[:xt.shape[1]])
        known = test.setting.isin(["Indoor", "Outdoor"])
        for subset, mask in [("all", known), ("outdoor", test.setting.eq("Outdoor")),
                             ("indoor", test.setting.eq("Indoor")), ("unknown", ~known)]:
            if mask.any():
                errors = {k: np.sqrt(np.mean((v[mask] - test.pm[mask].to_numpy())**2))
                          for k, v in predictions.items()}
                records.append(dict(day=day, subset=subset, cells=int(mask.sum()), **errors))
    scores = pd.DataFrame(records)
    ref = pd.read_csv(HERE / "setting_pooling_scores.csv")
    paired = scores.merge(ref, on=["day","subset","cells"], validate="one_to_one")
    assert len(paired) == len(ref) == len(scores)
    np.testing.assert_allclose(paired.shared, paired.unknown_only)
    scores.to_csv(HERE / "unknown_day_offsets_scores.csv", index=False)
    print(scores.groupby("subset")[["shared", "offsets"]].mean())
    print(scores.assign(win=scores.offsets < scores.shared).groupby("subset").win.sum())


if __name__ == "__main__":
    run()

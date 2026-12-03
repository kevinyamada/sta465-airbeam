"""Evaluate building-outline context for readings without a reported setting."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from setting_pooling import DEV, HERE, design, fit, load_rows
from prepare import footprint_classifier


def run():
    rows = load_rows(DEV)
    unknown = ~rows.setting.isin(["Indoor", "Outdoor"])
    footprint = footprint_classifier()(rows.lon, rows.lat)
    extra = pd.DataFrame({"inside": unknown & (footprint == "Inside outline"),
                          "edge": unknown & (footprint == "Near edge")}, index=rows.index)
    assert extra.any().all()
    results = []
    for day in sorted(DEV)[7:]:
        train = rows.loc[rows.date < day]
        test = rows.loc[rows.date.eq(day)]
        predictions = {name: np.full(len(test), np.nan) for name in ["baseline", "outline"]}
        for covered, spec in [(True, "station_spatial"), (False, "spatial")]:
            take = test.background.notna().to_numpy() == covered
            if not take.any():
                continue
            model = fit(train, spec)
            fill = model["background_fill"]
            x = design(train, spec, fill, False)
            target = test.loc[take]
            xt = design(target, spec, fill, False)
            for name in predictions:
                a, b = x, xt
                if name == "outline":
                    a = np.column_stack((a, extra.loc[train.index]))
                    b = np.column_stack((b, extra.loc[target.index]))
                ridge = Ridge(alpha=model["alpha"], solver="cholesky").fit(a, train.pm)
                predictions[name][take] = np.maximum(0, ridge.predict(b))
        for label, mask in [("all", ~unknown.loc[test.index]), ("unknown", unknown.loc[test.index]),
                            ("outdoor", test.setting.eq("Outdoor")), ("indoor", test.setting.eq("Indoor"))]:
            if mask.any():
                errors = {k: np.sqrt(np.mean((p[mask] - test.pm[mask].to_numpy())**2))
                          for k, p in predictions.items()}
                results.append(dict(day=day, subset=label, cells=int(mask.sum()), **errors))
    scores = pd.DataFrame(results)
    previous = pd.read_csv(HERE / "setting_pooling_scores.csv")
    checked = scores.merge(previous, on=["day","subset","cells"], validate="one_to_one")
    assert len(checked) == len(scores) == len(previous)
    np.testing.assert_allclose(checked.baseline, checked.unknown_only)
    scores.to_csv(HERE / "unknown_footprint_scores.csv", index=False)
    print(scores.groupby("subset")[["baseline","outline"]].mean())


if __name__ == "__main__":
    run()

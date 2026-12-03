"""Test whether all three recorded settings benefit from distinct ridge deviations."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from study import DEV, HERE, features, fit, load_rows


def design(rows, spec, fill, symmetric):
    x = features(rows, spec, fill)
    indoor = rows.setting.eq("Indoor").to_numpy()
    outdoor = rows.setting.eq("Outdoor").to_numpy()
    masks = [~(indoor | outdoor)]
    if symmetric:
        masks.extend([indoor, outdoor])
    return np.column_stack([x] + [x * mask[:, None] for mask in masks])


def run():
    rows = load_rows(DEV)
    records = []
    for day in sorted(DEV)[7:]:
        train = rows.loc[rows.date < day]
        test = rows.loc[rows.date.eq(day)]
        scores = {}
        for name, symmetric in [("unknown_only", False), ("all_settings", True)]:
            predictions = np.full(len(test), np.nan)
            for covered, spec in [(True, "station_spatial"), (False, "spatial")]:
                take = test.background.notna().to_numpy() == covered
                if not take.any():
                    continue
                model = fit(train, spec)
                fill = model["background_fill"]
                reg = Ridge(alpha=model["alpha"], solver="cholesky")
                reg.fit(design(train, spec, fill, symmetric), train.pm)
                predictions[take] = np.maximum(0, reg.predict(design(test.loc[take], spec, fill, symmetric)))
            assert np.isfinite(predictions).all()
            scores[name] = predictions
        known = test.setting.isin(["Outdoor", "Indoor"])
        for subset, take in [("all", known), ("outdoor", test.setting.eq("Outdoor")),
                             ("indoor", test.setting.eq("Indoor")), ("unknown", ~known)]:
            if take.any():
                errors = {key: np.sqrt(np.mean((pred[take] - test.pm[take].to_numpy())**2))
                          for key, pred in scores.items()}
                records.append(dict(day=day, subset=subset, cells=int(take.sum()), **errors))
    results = pd.DataFrame(records)
    previous = pd.read_csv(HERE / "unknown_transfer_scores.csv")
    paired = results.merge(previous, on=["day","subset","cells"], validate="one_to_one")
    assert len(paired) == len(previous)
    np.testing.assert_allclose(paired.unknown_only, paired.separate)
    results.to_csv(HERE / "setting_pooling_scores.csv", index=False)
    print(results.groupby("subset").agg(days=("day","size"), cells=("cells","sum"),
          unknown_only=("unknown_only","mean"), all_settings=("all_settings","mean")))


if __name__ == "__main__":
    run()

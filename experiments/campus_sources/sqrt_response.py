"""Compare PM-scale ridge with a square-root response and training-only variance correction."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from setting_pooling import DEV, HERE, design, fit, load_rows


def run():
    rows = load_rows(DEV)
    assert rows.pm.ge(0).all()
    records = []
    for day in sorted(DEV)[7:]:
        train = rows.loc[rows.date < day]
        test = rows.loc[rows.date.eq(day) & rows.setting.isin(["Outdoor", "Indoor"])]
        if test.empty:
            continue
        preds = {k: np.full(len(test), np.nan) for k in ["baseline", "squared", "corrected"]}
        for covered, spec in [(True, "station_spatial"), (False, "spatial")]:
            take = test.background.notna().to_numpy() == covered
            if not take.any():
                continue
            model = fit(train, spec)
            fill = model["background_fill"]
            x = design(train, spec, fill, False)
            xt = design(test.loc[take], spec, fill, False)
            ridge = Ridge(alpha=model["alpha"], solver="cholesky")
            ridge.fit(x, train.pm)
            preds["baseline"][take] = np.maximum(0, ridge.predict(xt))
            root = np.sqrt(train.pm)
            ridge.fit(x, root)
            squared = np.maximum(0, ridge.predict(xt))**2
            residuals = root - ridge.predict(x)
            variance = residuals.groupby(train.setting).var(ddof=0)
            correction = test.loc[take, "setting"].map(variance).fillna(residuals.var(ddof=0))
            preds["squared"][take] = squared
            preds["corrected"][take] = squared + correction
        for label, mask in [("all", np.ones(len(test), dtype=bool)), ("outdoor", test.setting.eq("Outdoor"))]:
            if mask.any():
                loss = {k: np.sqrt(np.mean((v[mask] - test.pm[mask].to_numpy())**2))
                        for k, v in preds.items()}
                records.append(dict(day=day, subset=label, cells=int(mask.sum()), **loss))
    scores = pd.DataFrame(records)
    ref = pd.read_csv(HERE / "unknown_transfer_scores.csv")
    paired = scores.merge(ref, on=["day","subset","cells"], validate="one_to_one")
    assert len(scores) == len(paired) == len(ref)
    np.testing.assert_allclose(paired.baseline, paired.separate)
    scores.to_csv(HERE / "sqrt_response_scores.csv", index=False)
    print(scores.groupby("subset")[["baseline","squared","corrected"]].mean())


if __name__ == "__main__":
    run()

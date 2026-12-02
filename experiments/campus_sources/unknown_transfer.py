"""Check whether unknown-setting rows need a separate spatial and clock response."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from date_ensemble import score_rows
from study import DEV, HERE, fit, features, load_rows, predict_pair


def run():
    rows = load_rows(DEV)
    known = rows.setting.isin(["Indoor", "Outdoor"])
    records = []
    for day in sorted(DEV)[7:]:
        train = rows.loc[rows.date < day]
        test = rows.loc[rows.date.eq(day) & known]
        if test.empty:
            continue
        labelled = known.loc[train.index]
        models = {k: fit(train, spec) for k, spec in
                  [("primary", "station_spatial"), ("fallback", "spatial")]}
        base, covered = predict_pair(models, test)
        shared = base.copy()
        for key, take in [("primary", covered), ("fallback", ~covered)]:
            if not take.any():
                continue
            m = models[key]
            x = features(train, m["spec"], m["background_fill"])
            # Unknown rows share the labelled response plus a ridge-penalized deviation.
            extra = x * (~labelled).to_numpy()[:, None]
            reg = Ridge(alpha=m["alpha"], solver="cholesky").fit(
                np.column_stack((x, extra)), train.pm)
            xt = features(test.loc[take], m["spec"], m["background_fill"])
            shared[take] = np.maximum(0, reg.intercept_ + xt @ reg.coef_[:xt.shape[1]])
        excluded = score_rows(train.loc[labelled], test)
        for subset, part in [("all", test), ("outdoor", test.loc[test.setting.eq("Outdoor")])]:
            if part.empty:
                continue
            take = test.index.isin(part.index)
            errors = {name: np.sqrt(np.mean((p[take] - part.pm.to_numpy())**2))
                      for name, p in [("original", base), ("separate", shared), ("exclude", excluded)]}
            records.append(dict(day=day, subset=subset, cells=len(part),
                                unknown_training=int((~labelled).sum()), **errors))
    scores = pd.DataFrame(records)
    ref = pd.read_csv(HERE / "recency_weight_scores.csv")
    paired = scores.merge(ref, on=["day","subset","cells"], validate="one_to_one")
    assert len(paired) == len(scores) == len(ref)
    np.testing.assert_allclose(paired.original_x, paired.original_y)
    print(scores.groupby("subset")[["original","separate","exclude"]].mean())
    print(scores.unknown_training.agg(["min","max"]))
    scores.to_csv(HERE / "unknown_transfer_scores.csv", index=False)


if __name__ == "__main__":
    run()

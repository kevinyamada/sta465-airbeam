"""Compare missing-setting strategies with two full calendar days held out before prediction."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from setting_pooling import DEV, HERE, design, fit, load_rows
from date_ensemble import score_rows


def adjusted_predictions(train, target, sample_weight=None):
    pred = np.full(len(target), np.nan)
    for covered, spec in [(True, "station_spatial"), (False, "spatial")]:
        take = target.background.notna().to_numpy() == covered
        if take.any():
            model = fit(train, spec)
            fill = model["background_fill"]
            x = design(train, spec, fill, False)
            reg = Ridge(alpha=model["alpha"], solver="cholesky").fit(x, train.pm, sample_weight=sample_weight)
            xt = design(target.loc[take], spec, fill, False)
            pred[take] = np.maximum(0, reg.predict(xt))
    assert np.isfinite(pred).all()
    return pred


def run():
    rows = load_rows(DEV)
    labelled = rows.setting.isin(["Indoor", "Outdoor"])
    records = []
    for day in sorted(DEV)[7:]:
        test = rows.loc[rows.date.eq(day) & labelled]
        if test.empty:
            continue
        cutoff = pd.Timestamp(day) - pd.Timedelta(days=2)
        train = rows.loc[rows.time < cutoff]
        assert train.time.max() < cutoff and test.time.min() >= pd.Timestamp(day)
        predictions = {"original": score_rows(train, test),
                       "exclude": score_rows(train.loc[labelled.loc[train.index]], test),
                       "adjusted": adjusted_predictions(train, test)}
        for subset, part in [("all", test), ("outdoor", test.loc[test.setting.eq("Outdoor")])]:
            if part.empty:
                continue
            mask = test.index.isin(part.index)
            scores = {k: np.sqrt(np.mean((v[mask]-part.pm.to_numpy())**2))
                      for k, v in predictions.items()}
            records.append(dict(day=day, subset=subset, cells=len(part),
                                latest_training=train.time.max(), **scores))
    scores = pd.DataFrame(records)
    keys = ["day","subset","cells"]
    reference = pd.read_csv(HERE / "unknown_transfer_scores.csv")
    paired = scores.merge(reference[keys], on=keys, validate="one_to_one")
    assert len(paired) == len(scores) == len(reference)
    scores.to_csv(HERE / "temporal_gap_scores.csv", index=False)
    print(scores.groupby("subset")[["original","exclude","adjusted"]].mean())
    print(scores.assign(win=scores.adjusted < scores.exclude).groupby("subset").win.sum())


if __name__ == "__main__":
    run()

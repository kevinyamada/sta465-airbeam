"""Screen on the first development wave, then score only its locked shortlist."""
import json
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.linear_model import Ridge

from discovery_audit import CHECK, DISCOVERY, HERE, metrics
from factors import INPUTS, MODELS, factor_table
from model import xy
from setting_pooling import design, load_rows
from temporal_gap import adjusted_predictions
from date_ensemble import score_rows


def local_training_cells(train):
    # Fit only past training responses. Remove the observed training hour's mean residual
    # so an unusually smoky hour cannot by itself create a permanent hotspot.
    past = train.loc[train.setting.isin(["Indoor", "Outdoor"])].copy()
    residual = past.pm - adjusted_predictions(train, past)
    past["residual"] = residual - residual.groupby([past.setting, past.time.dt.floor("h")]).transform("mean")
    return past.groupby(["setting","date","gx","gy"], as_index=False).agg(
        residual=("residual","mean"), lon=("lon","mean"), lat=("lat","mean"))


def local_components(train, target):
    cells = local_training_cells(train)
    correction = pd.Series(0.0, index=target.index)
    support = pd.Series(0.0, index=target.index)
    days_nearby = pd.Series(0, index=target.index, dtype=int)
    for (setting, _), day in cells.groupby(["setting","date"]):
        part = target.loc[target.setting.eq(setting)]
        if part.empty:
            continue
        tree = cKDTree(np.column_stack(xy(day.lon, day.lat)))
        distances, idx = tree.query(np.column_stack(xy(part.lon, part.lat)), distance_upper_bound=75)
        covered = np.isfinite(distances)
        weights = np.exp(-0.5*(distances[covered]/50)**2)
        ids = part.index[covered]
        correction.loc[ids] += weights * day.residual.to_numpy()[idx[covered]]
        support.loc[ids] += weights
        days_nearby.loc[ids] += 1
    return (correction/(3+support)).to_numpy(), days_nearby.to_numpy()


def local_adjustment(train, target):
    correction, _ = local_components(train, target)
    return correction


def predict_models(train, test, factors, names):
    base = adjusted_predictions(train, test)
    preds = {"adjusted": base, "original": score_rows(train,test)}
    for name in names:
        if name == "local_anomaly":
            preds[name] = np.maximum(0, base + local_adjustment(train,test))
        else:
            preds[name] = base.copy()
    for is_observed, spec in [(True, "station_spatial"), (False, "spatial")]:
        covered = test.background.notna().eq(is_observed)
        if not covered.any():
            continue
        fill = train.background.median() if train.background.notna().any() else 0.
        base_x = design(train, spec, fill, False)
        base_t = design(test, spec, fill, False)
        for name in names:
            if name == "local_anomaly":
                continue
            _, cols, scope = MODELS[name]
            historical = factors.loc[train.index,cols]
            target = factors.loc[test.index,cols]
            mask = covered & target.notna().all(axis=1)
            train_mask = historical.notna().all(axis=1)
            if scope != "both":
                mask &= test.setting.eq(scope)
                train_mask &= train.setting.eq(scope)
            if not mask.any() or not train_mask.any():
                continue
            extra = historical.where(train_mask, 0, axis=0)
            reg = Ridge(alpha=15, solver="cholesky").fit(np.column_stack([base_x, extra]), train.pm)
            design_target = np.column_stack([base_t[mask], target.loc[mask]])
            preds[name][mask] = np.maximum(0, reg.predict(design_target))
    return preds


def evaluate(days, rows, factors, names, scenario):
    records = []
    for day in days:
        cutoff = min(CHECK) if scenario == "november_frozen" else day
        train = rows.loc[rows.date < cutoff]
        test = rows.loc[rows.date.eq(day) & rows.setting.isin(["Indoor","Outdoor"])]
        if test.empty:
            continue
        assert train.date.max() < day
        models = predict_models(train, test, factors, names)
        for name, pred in models.items():
            assert np.isfinite(pred).all() and len(pred) == len(test)
            for subset, part in [("all",test), *test.groupby("setting")]:
                select = test.index.isin(part.index)
                records.append(dict(scenario=scenario, day=day, subset=subset, model=name,
                                    **metrics(part, pred[select])))
    scores = pd.DataFrame(records)
    if scenario != "november_frozen":
        ref = pd.read_csv(HERE.parent / "campus_sources/station_hinge_scores.csv")
        for subset in ["all","Outdoor"]:
            actual = scores.loc[scores.model.eq("adjusted") & scores.subset.eq(subset)].set_index("day")
            saved = ref.loc[ref.subset.eq(subset.lower())].set_index("day").loc[actual.index]
            np.testing.assert_array_equal(actual.cells, saved.cells)
            np.testing.assert_allclose(actual.rmse, saved.original)
    return scores


def summarize(scores):
    summary = scores.groupby(["scenario","subset","model"], as_index=False).agg(
        days=("day","size"), cells=("cells","sum"), readings=("readings","sum"), daily=("rmse","mean"),
        sse=("sse","sum"), raw_sse=("raw_sse","sum"))
    summary["pooled"] = np.sqrt(summary.pop("sse")/summary.cells)
    summary["raw"] = np.sqrt(summary.pop("raw_sse")/summary.readings)
    return summary


def run(mode):
    lock = HERE / "shortlist.json"
    discovery = mode == "factor_screen"
    if not discovery and mode != "factor_confirm":
        raise ValueError("Specify factor_screen or factor_confirm")
    selected = list(MODELS) if discovery else json.loads(lock.read_text())["models"]
    rows = load_rows(DISCOVERY if discovery else sorted(DISCOVERY + CHECK))
    factors = factor_table(rows[INPUTS])
    if discovery:
        scores = evaluate(DISCOVERY[7:], rows, factors, selected, "october")
    else:
        scores = pd.concat([evaluate(CHECK, rows, factors, selected, scenario) for scenario in
                            ["november_frozen","november_forward"]], ignore_index=True)
    summary = summarize(scores)
    scores.to_csv(HERE / f"{mode}_days.csv", index=False)
    summary.to_csv(HERE / f"{mode}_summary.csv", index=False)
    full = summary.loc[summary.subset.eq("all")].set_index("model")
    print(full[["scenario","days","cells","daily","pooled","raw"]].round(4).to_string())
    if discovery:
        ranking = full.loc[list(MODELS)].sort_values(["daily","pooled"])
        measures = ["daily","pooled","raw"]
        eligible = ranking.loc[ranking[measures].lt(full.loc["adjusted",measures].astype(float)).all(axis=1)]
        shortlist = list(eligible.index[:2])
        payload = dict(models=shortlist, discovery=DISCOVERY, metric="known-setting mean daily RMSE",
                       require_improvement=measures)
        if lock.exists() and json.loads(lock.read_text()) != payload:
            raise ValueError("Discovery results disagree with frozen shortlist")
        lock.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print("Locked candidates:", shortlist)


if __name__ == "__main__":
    run(sys.argv[1])

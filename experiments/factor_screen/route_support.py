"""Audit the frozen correction when earlier walks omit a target's 250 m square."""
import numpy as np
import pandas as pd

from discovery_audit import DISCOVERY, HERE, adjusted_predictions, load_rows, metrics
from screen import local_components


def predict(train, target):
    base = adjusted_predictions(train, target)
    change, nearby = local_components(train, target[["lon", "lat", "setting"]])
    local = np.maximum(0, base + change)
    np.testing.assert_array_equal(local[nearby == 0], base[nearby == 0])
    assert np.isfinite(local).all()
    return target.assign(baseline=base, local=local, prior_dates=nearby)


def summarize(scored):
    records = []
    for (scenario, day), block in scored.groupby(["scenario", "date"]):
        for setting, part in [("all", block), *block.groupby("setting")]:
            bands = part.prior_dates.clip(upper=2).map({0:"none", 1:"one", 2:"two_or_more"})
            for band, group in [("all", part), *part.groupby(bands)]:
                record = dict(scenario=scenario, day=day, setting=setting, band=band,
                              cells=len(group), readings=int(group.n.sum()),
                              supported=int(group.prior_dates.gt(0).sum()))
                for model in ("baseline", "local"):
                    result = metrics(group, group[model].to_numpy())
                    for measure in ("rmse", "sse", "raw_sse"):
                        record[f"{model}_{measure}"] = result[measure]
                records.append(record)
    return pd.DataFrame(records)


def run():
    rows = load_rows(DISCOVERY)
    rows["tile_x"] = rows.gx // 5
    rows["tile_y"] = rows.gy // 5
    groups = []
    for day in DISCOVERY[7:]:
        past = rows.loc[rows.date < day]
        target = rows.loc[rows.date.eq(day) & rows.setting.isin(["Indoor", "Outdoor"])]
        if target.empty:
            continue
        groups.append(predict(past, target).assign(scenario="observed_routes"))
        for (tx, ty), part in target.groupby(["tile_x", "tile_y"]):
            outside = past.tile_x.ne(tx) | past.tile_y.ne(ty)
            groups.append(predict(past.loc[outside], part).assign(scenario="unvisited_square"))
    scored = pd.concat(groups)
    ordinary = scored.loc[scored.scenario.eq("observed_routes")].sort_index()
    withheld = scored.loc[scored.scenario.eq("unvisited_square")].sort_index()
    assert ordinary.index.is_unique and ordinary.index.equals(withheld.index)
    assert (withheld.prior_dates <= ordinary.prior_dates).all()
    daily = summarize(scored)
    ref = pd.read_csv(HERE / "factor_screen_days.csv")
    normal = daily.loc[daily.scenario.eq("observed_routes") & daily.band.eq("all")]
    for name, saved in [("baseline","adjusted"), ("local","local_anomaly")]:
        paired = normal.merge(ref.loc[ref.model.eq(saved)], left_on=["day","setting","cells","readings"],
                              right_on=["day","subset","cells","readings"], validate="one_to_one")
        assert len(paired) == len(normal) == ref.model.eq(saved).sum()
        np.testing.assert_allclose(paired[f"{name}_rmse"], paired.rmse)
        np.testing.assert_allclose(paired[f"{name}_raw_sse"], paired.raw_sse)
    daily.to_csv(HERE / "route_support_days.csv", index=False)
    output = []
    for (scenario, setting, band), part in daily.groupby(["scenario","setting","band"]):
        record = dict(scenario=scenario, setting=setting, band=band, days=len(part), cells=part.cells.sum(),
                      supported=part.supported.sum(), readings=part.readings.sum())
        for model in ("baseline", "local"):
            record[model+"_daily"] = part[model+"_rmse"].mean()
            record[model+"_pooled"] = np.sqrt(part[model+"_sse"].sum()/record["cells"])
            record[model+"_raw"] = np.sqrt(part[model+"_raw_sse"].sum()/record["readings"])
        output.append(record)
    summary = pd.DataFrame(output)
    summary.to_csv(HERE / "route_support_summary.csv", index=False)
    print(summary.loc[summary.setting.eq("all") | summary.band.eq("all")].round(4).to_string(index=False))


if __name__ == "__main__":
    run()

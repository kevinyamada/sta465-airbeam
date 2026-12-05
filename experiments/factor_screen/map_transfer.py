"""Test a single map-based fallback for outdoor cells without nearby training dates."""
import numpy as np
import pandas as pd
import shapely
from sklearn.linear_model import Ridge

from discovery_audit import DISCOVERY, HERE, adjusted_predictions, metrics, xy
from factors import building_fraction
from diagnostics import roads
from model import MX, MY, read_station
from route_support import predict
from sources import MAP_EXTENT
from strict_data import INPUTS, cells, load_official


def descriptors(coords):
    x, y = xy(coords.lon, coords.lat)
    # Road length inside 100 m of a 20 m lattice point, in hundreds of metres.
    centres, inverse = np.unique(np.rint(np.column_stack([x,y])/20)*20, axis=0, return_inverse=True)
    disks = shapely.buffer(shapely.points(centres), 100, quad_segs=16)
    geom, _, kind = roads()
    arterial = geom[np.isin(kind, ["Major Arterial","Minor Arterial"])]
    assert len(arterial) > 0
    i, j = shapely.STRtree(arterial).query(disks, predicate="intersects")
    length = shapely.length(shapely.intersection(disks[i], arterial[j]))
    metres = np.bincount(i, weights=length, minlength=len(centres))
    west,south,east,north = MAP_EXTENT
    safe = coords.lon.between(west+115/MX, east-115/MX) & coords.lat.between(south+115/MY, north-115/MY)
    desc = pd.DataFrame(dict(road=metres[inverse]/100, cover=building_fraction(coords,x,y)), index=coords.index)
    return desc.where(safe, axis=0)


def transfer(past, target, geo):
    result = predict(past, target)
    result["map_pred"] = result.local
    result["eligible"] = result.setting.eq("Outdoor") & result.prior_dates.eq(0)
    mapped = result.eligible & geo.loc[result.index].notna().all(axis=1)
    result["mapped"] = False
    if not mapped.any():
        return result
    outdoor = past.loc[past.setting.eq("Outdoor") & geo.loc[past.index].notna().all(axis=1)]
    if outdoor.empty:
        return result
    residual = outdoor.pm - adjusted_predictions(past, outdoor)
    design = geo.loc[outdoor.index]
    hour = outdoor.time.dt.floor("h")
    centred = design - design.groupby(hour).transform("mean")
    weights = 1 / hour.groupby(hour).transform("size")
    reg = Ridge(alpha=1, fit_intercept=False, solver="cholesky")
    reg.fit(centred, residual - residual.groupby(hour).transform("mean"), sample_weight=weights)
    reference = design.groupby(hour).mean().mean()
    ids = result.index[mapped]
    delta = reg.predict(geo.loc[ids] - reference)
    result.loc[ids,"map_pred"] = np.maximum(0, result.loc[ids,"local"] + delta)
    result.loc[ids,"mapped"] = True
    return result


def run():
    rows = cells(load_official(DISCOVERY), read_station())
    geo = descriptors(rows[["lon", "lat"]])
    rows = rows.assign(tx=rows.gx//5, ty=rows.gy//5)
    expected = rows.loc[rows.date.isin(DISCOVERY[7:]) & rows.setting.isin(["Indoor", "Outdoor"])]
    folds = []
    for day in DISCOVERY[7:]:
        past = rows.loc[rows.date < day]
        for (tx, ty), part in expected.loc[expected.date.eq(day)].groupby(["tx", "ty"]):
            train = past.loc[past.tx.ne(tx) | past.ty.ne(ty)]
            assert train.time.max() < pd.Timestamp(day) and not (train.tx.eq(tx) & train.ty.eq(ty)).any()
            assert train.index.intersection(part.index).empty
            prediction = transfer(train, part[INPUTS + ["background"]], geo)
            folds.append(prediction.join(part[["date", "pm", "n", "sumsq"]], validate="one_to_one"))
    tested = pd.concat(folds).sort_index()
    assert tested.index.is_unique and tested.index.equals(expected.sort_index().index)
    np.testing.assert_array_equal(tested.local[~tested.mapped], tested.map_pred[~tested.mapped])
    records = []
    for subset, group in [("all", tested), ("outdoor_zero", tested.loc[tested.eligible])]:
        for day, part in group.groupby("date"):
            record = dict(subset=subset, day=day, cells=len(part), readings=int(part.n.sum()), mapped=int(part.mapped.sum()))
            for model in ["local", "map_pred"]:
                result = metrics(part, part[model].to_numpy())
                record.update({model+"_"+key: result[key] for key in ("rmse", "sse", "raw_sse")})
            records.append(record)
    scores = pd.DataFrame(records)
    for subset, group in scores.groupby("subset"):
        for model in ["local", "map_pred"]:
            print(subset, model, "days", len(group), "cells", group.cells.sum(), "mapped", group.mapped.sum(),
                  "daily", group[model+"_rmse"].mean(), "pooled", np.sqrt(group[model+"_sse"].sum()/group.cells.sum()),
                  "raw", np.sqrt(group[model+"_raw_sse"].sum()/group.readings.sum()))
        print(subset, "days improved", (group.map_pred_rmse < group.local_rmse).sum())
    scores.to_csv(HERE/"map_transfer_days.csv", index=False)


if __name__ == "__main__":
    run()

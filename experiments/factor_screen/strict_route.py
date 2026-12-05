"""Score the unchanged local methods with each target's 250 m tile excluded before fitting."""
import numpy as np
import pandas as pd

from discovery_audit import DISCOVERY, HERE
from model import read_station, xy
from score_strict import METHODS
from strict_data import INPUTS, load_official
from strict_forward import forecast, summaries


def run():
    rows = load_official(DISCOVERY)
    x, y = xy(rows.lon, rows.lat)
    rows = rows.assign(tx=np.floor(x/250).astype(int), ty=np.floor(y/250).astype(int))
    targets = rows.loc[rows.date.isin(DISCOVERY[7:]) & rows.setting.isin(["Indoor", "Outdoor"])]
    station = read_station()
    predictions = []
    tile_counts = {}
    for day, target in targets.groupby("date"):
        past = rows.loc[rows.date < day]
        tiles = target.groupby(["tx", "ty"])
        tile_counts[day] = len(tiles)
        for (tx, ty), part in tiles:
            train = past.loc[past.tx.ne(tx) | past.ty.ne(ty)]
            assert train.index.intersection(part.index).empty and train.time.max() < pd.Timestamp(day)
            assert not (train.tx.eq(tx) & train.ty.eq(ty)).any()
            predictions.append(forecast(train, part[INPUTS], station, methods=METHODS))
        print("Completed date and tile exclusions", day, len(tiles), flush=True)
    pred = pd.concat(predictions).sort_index()
    assert pred.index.is_unique and pred.index.equals(targets.sort_index().index)
    scored = targets[["date", "setting", "pm"]].join(pred, validate="one_to_one")
    records = []
    for day, block in scored.groupby("date"):
        for setting, part in [("all", block), *block.groupby("setting")]:
            for model in METHODS:
                err = part[model].to_numpy() - part.pm.to_numpy()
                sse = float(err @ err)
                records.append(dict(day=day, gap_days=0, setting=setting, model=model, tiles_on_day=tile_counts[day],
                                    readings=len(part), sse=sse, rmse=np.sqrt(sse/len(part))))
    scores = pd.DataFrame(records)
    keys = ["day", "setting", "model", "readings"]
    reference = pd.read_csv(HERE/"strict_days.csv")
    earlier = reference.loc[reference.gap_days.eq(0) & reference.model.isin(METHODS), keys]
    assert len(scores.merge(earlier, on=keys, validate="one_to_one")) == len(scores) == len(earlier)
    scores.to_csv(HERE/"strict_route_days.csv", index=False)
    print(summaries(scores).round(5).to_string(index=False))


if __name__ == "__main__":
    run()

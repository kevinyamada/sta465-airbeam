"""Forward validation on held-out 250 m squares with a 100 m training buffer."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from setting_pooling import DEV, HERE, design, fit, load_rows
from model import features, xy


def run():
    rows = load_rows(DEV)
    x, y = xy(rows.lon, rows.lat)
    rows = rows.assign(x_m=x, y_m=y, tile_x=np.floor(x/250), tile_y=np.floor(y/250))
    chunks = []
    for day in sorted(DEV)[7:]:
        prior = rows.loc[rows.date < day]
        labelled = rows.loc[rows.date.eq(day) & rows.setting.isin(["Indoor", "Outdoor"])]
        for (tx, ty), part in labelled.groupby(["tile_x", "tile_y"]):
            # Exclude the square plus a 100 m margin on every side.
            nearby = (prior.x_m.between(250*tx-100, 250*(tx+1)+100)
                      & prior.y_m.between(250*ty-100, 250*(ty+1)+100))
            train = prior.loc[~nearby]
            assert len(train) > 0
            for covered, spec in [(True, "station_spatial"), (False, "spatial")]:
                target = part.loc[part.background.notna().eq(covered)]
                if target.empty:
                    continue
                model = fit(train, spec)
                fill = model["background_fill"]
                errors = {}
                for name in ["original", "adjusted"]:
                    def matrix(data):
                        if name == "adjusted":
                            return design(data, spec, fill, False)
                        return features(data, spec, fill)
                    reg = Ridge(alpha=model["alpha"], solver="cholesky").fit(matrix(train), train.pm)
                    pred = np.maximum(0, reg.predict(matrix(target)))
                    errors[name] = (pred - target.pm.to_numpy())**2
                chunks.append(pd.DataFrame(dict(day=day, setting=target.setting, **errors)))
    cells = pd.concat(chunks)
    assert cells.index.is_unique
    records = []
    for subset, part in [("all", cells), ("outdoor", cells.loc[cells.setting.eq("Outdoor")])]:
        for day, group in part.groupby("day"):
            records.append(dict(day=day, subset=subset, cells=len(group),
                                original=np.sqrt(group.original.mean()),
                                adjusted=np.sqrt(group.adjusted.mean())))
    scores = pd.DataFrame(records)
    prior_scores = pd.read_csv(HERE / "unknown_transfer_scores.csv")
    pairs = scores.merge(prior_scores, on=["day","subset","cells"], validate="one_to_one")
    assert len(pairs) == len(scores) == len(prior_scores)
    scores.to_csv(HERE / "spatial_transfer_scores.csv", index=False)
    print(scores.groupby("subset")[["original","adjusted"]].mean())
    print(scores.assign(win=scores.adjusted < scores.original).groupby("subset").win.sum())


if __name__ == "__main__":
    run()

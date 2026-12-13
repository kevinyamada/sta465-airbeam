"""Exploratory test of bounding a missing-setting forecast on October discovery rows."""
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from build_walks import DEST, get_release
from discovery_audit import DISCOVERY, HERE
from model import read_station, xy
from strict_data import INPUTS, ROOT, load_official
from strict_forward import forecast

OUT = HERE / "setting_bounds"
RADIUS = 100  # metres, within the same Toronto clock hour of day
DAYS = DISCOVERY[7:]
POLICIES = ("hidden", "bounded", "provided")
SLICES = ("all", "nearby_hour", "other", "indoor", "outdoor")


def overlap(rows, targets):
    """Symmetric coverage diagnostic. Neither set supplies PM or setting values."""
    def one_way(a, b):
        result = pd.Series(False, index=a.index)
        for hour, part in a.groupby(a.time.dt.hour):
            pool = b.loc[b.time.dt.hour.eq(hour)]
            if len(pool):
                tree = cKDTree(np.column_stack(xy(pool.lon, pool.lat)))
                dist = tree.query(np.column_stack(xy(part.lon, part.lat)))[0]
                result.loc[part.index] = dist <= RADIUS
        return result
    return one_way(rows, targets), one_way(targets, rows)


def policies(past, inputs, station):
    # The two unlabelled policies see the same time and location, no real settings.
    assert inputs.setting.eq("Unknown").all()
    scenarios = pd.concat([inputs.assign(setting=s) for s in ("Unknown","Indoor","Outdoor")],
                          ignore_index=True)
    predictions = forecast(past, scenarios, station, methods=("local",)).local
    hidden, inside, outside = predictions.to_numpy().reshape(3, -1)
    bounded = np.clip(hidden, np.minimum(inside, outside), np.maximum(inside, outside))
    return pd.DataFrame(dict(hidden=hidden, bounded=bounded, inside=inside, outside=outside),
                        index=inputs.index)


def metrics(part, name, day, which):
    error = (part[name] - part.pm).to_numpy()
    squares = np.square(error)
    return dict(day=day, subset=which, policy=name, n=len(part), rmse=np.sqrt(squares.mean()),
                mae=np.mean(abs(error)), median_ae=np.median(abs(error)), bias=error.mean(),
                within_2_pct=100*np.mean(abs(error)<=2), sse=squares.sum(),
                sae=abs(error).sum(), top1_sse_pct=100*np.sort(squares)[-int(np.ceil(len(part)/100)):].sum()
                /squares.sum() if squares.sum() else 0.0)


def summarize(daily):
    output = []
    for subset in SLICES:
        sub = daily.loc[daily.subset.eq(subset)]
        if sub.empty:
            continue
        base = sub.loc[sub.policy.eq("hidden")].set_index("day")
        for name in POLICIES:
            group = sub.loc[sub.policy.eq(name)].set_index("day")
            pd.testing.assert_series_equal(base.n, group.n)
            d = group.rmse - base.rmse
            output.append(dict(subset=subset, policy=name, days=len(group), n=group.n.sum(),
                       daily_rmse=group.rmse.mean(), daily_mae=group.mae.mean(),
                       pooled_rmse=np.sqrt(group.sse.sum()/group.n.sum()),
                       pooled_mae=group.sae.sum()/group.n.sum(),
                       pooled_within_2_pct=np.average(group.within_2_pct, weights=group.n),
                       days_better=int((d < -1e-9).sum()),
                       worst_drop_one_delta=(d.sum()-d).max()/(len(group)-1) if len(group)>1 else np.nan))
    return pd.DataFrame(output)


def run():
    OUT.mkdir(exist_ok=True)
    _, targets = get_release()
    dates = set(targets.time.dt.strftime("%Y-%m-%d"))
    reserved = set(json.loads((ROOT/"results/model_selection.json").read_text())["test_days"])
    eligible = sorted(set(DISCOVERY)-dates)
    assert len(reserved)==7 and len(eligible)==13 and len(DAYS)==7
    assert not reserved.intersection(eligible) and not dates.intersection(DAYS)
    assert max(eligible)=="2026-10-12" and set(DAYS)<=set(eligible)
    meta = load_official(eligible, include_outcomes=False)
    scored = meta.loc[meta.date.isin(DAYS) & meta.setting.ne("Unknown")]
    assert len(scored)==34388 and len(targets)==15937
    columns = ["time","lon","lat"]
    match, supported = overlap(scored[columns],targets[columns])
    coverage = dict(radius_m=RADIUS, same_local_hour=True, class_rows=int(match.sum()),
                    target_rows=int(supported.sum()), total_target_rows=len(targets),
                    total_class_rows=len(scored), no_overlap_with_reserved_or_instructor_dates=True)
    print("Metadata coverage",coverage,flush=True)
    (OUT/"coverage.json").write_text(json.dumps(coverage,indent=2)+"\n")
    raw = load_official(eligible)
    pd.testing.assert_frame_equal(meta, raw[meta.columns])
    station = read_station()
    expected = pd.read_csv(ROOT/"results/walk_validation.csv").set_index(["day","settings"])
    frames, folds = [], []
    for day in DAYS:
        past = raw.loc[raw.date.lt(day)]
        test = scored.loc[scored.date.eq(day)]
        assert past.time.max() < pd.Timestamp(day) <= test.time.min()
        assert past.index.intersection(test.index).empty
        assert not set(past.session.dropna()).intersection(test.session.dropna())
        assert not set(past.date).intersection(reserved | dates)
        x = test[INPUTS].assign(setting="Unknown")
        result = policies(past, x, station)
        shuffled = policies(past, x.sample(frac=1,random_state=465), station).reindex(x.index)
        np.testing.assert_allclose(shuffled, result, rtol=0, atol=1e-8)
        # True labels enter the supplied-setting benchmark only. Read held PM last.
        result["provided"] = np.where(test.setting.eq("Indoor"),result.inside,result.outside)
        result["pm"] = raw.loc[test.index,"pm"]
        result["nearby_hour"] = match.loc[test.index]
        result["setting"] = test.setting
        result["day"] = day
        for name in ("hidden","provided"):
            reference = expected.loc[(day,name)]
            stats = metrics(result,name,day,"all")
            for col in ("rmse","mae","sse"):
                np.testing.assert_allclose(stats[col], reference[col],rtol=1e-9,atol=1e-9)
        folds.append(dict(day=day, last_training=past.time.max(), dates=past.date.nunique(),
                          readings=len(test), near=int(result.nearby_hour.sum()),
                          changed=int((result.hidden-result.bounded).abs().gt(1e-9).sum())))
        frames.append(result)
        print("Verified",day,flush=True)
    data = pd.concat(frames)
    assert data.index.is_unique
    masks = dict(all=pd.Series(True,index=data.index),nearby_hour=data.nearby_hour,
                 other=~data.nearby_hour,indoor=data.setting.eq("Indoor"),outdoor=data.setting.eq("Outdoor"))
    daily = pd.DataFrame([metrics(part,name,day,subset) for subset,mask in masks.items()
                          for day,part in data.loc[mask].groupby("day") for name in POLICIES])
    summary = summarize(daily)
    print(summary.round(4).to_string(index=False))
    for name,frame in [("daily",daily),("summary",summary),("folds",pd.DataFrame(folds))]:
        frame.to_csv(OUT/(name+".csv"),index=False,lineterminator="\n")
    assert hashlib.sha256(DEST.read_bytes()).hexdigest()==json.loads(
        (ROOT/"results/walk_audit.json").read_text())["output_sha256"]
    print("Prediction file unchanged")


if __name__=="__main__":
    run()

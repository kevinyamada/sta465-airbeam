"""Test the fixed five-location outdoor forecast on prior-only discovery histories."""
import json

import numpy as np
import pandas as pd

from discovery_audit import DISCOVERY, HERE
from model import lonlat, read_station, xy
from score_strict import METHODS
from strict_data import INPUTS, load_official
from strict_forward import forecast

OFFSETS = ((15, 0), (-15, 0), (0, 15), (0, -15))
CANDIDATE = "five_locations"


def predictions(history, inputs, station, gap):
    at_point = forecast(history, inputs, station, gap, methods=METHODS)
    candidate = at_point.local.copy()
    outdoor = inputs[inputs.setting.eq("Outdoor")]
    if len(outdoor):
        x, y = xy(outdoor.lon, outdoor.lat)
        shifted = []
        for east, north in OFFSETS:
            lon, lat = lonlat(x+east, y+north)
            xx, yy = xy(lon, lat)
            np.testing.assert_allclose(np.hypot(xx-x, yy-y), 15, rtol=0, atol=1e-7)
            shifted.append(outdoor.assign(lon=lon, lat=lat))
        # Keep the same row order in every offset block. Each synthetic input gets a unique ID.
        expanded = pd.concat(shifted, ignore_index=True)
        around = forecast(history, expanded, station, gap, methods=("local",)).local
        other = around.to_numpy().reshape(len(OFFSETS), len(outdoor))
        candidate.loc[outdoor.index] = (candidate.loc[outdoor.index].to_numpy()+other.sum(axis=0))/5
    fixed = inputs.setting.ne("Outdoor")
    np.testing.assert_array_equal(candidate[fixed], at_point.local[fixed])
    return at_point.assign(five_locations=candidate)


def metrics(test, pred, gap):
    assert test.index.equals(pred.index) and test.date.nunique() == 1
    records = []
    for setting, part in [("all", test), *test.groupby("setting")]:
        for name in pred.columns:
            err = pred.loc[part.index, name].to_numpy()-part.pm.to_numpy()
            sse = float(err @ err)
            records.append(dict(day=part.date.iloc[0], gap_days=gap, setting=setting, model=name,
                                readings=len(part), sse=sse, rmse=np.sqrt(sse/len(part))))
    return records


def compare(daily, reference_file):
    official = pd.read_csv(reference_file)
    official = official[official.model.isin(METHODS)]
    reproduced = daily[daily.model.isin(METHODS)]
    paired = reproduced.merge(official, on=["day","gap_days","setting","model","readings"], validate="one_to_one")
    assert len(paired) == len(official) == len(reproduced)
    np.testing.assert_allclose(paired.rmse_x, paired.rmse_y, rtol=0, atol=1e-9)
    result = []
    for (gap, setting), part in daily.groupby(["gap_days", "setting"]):
        by_day = part.pivot(index="day", columns="model", values="rmse")
        by_model = part.groupby("model")
        pooled = np.sqrt(by_model.sse.sum()/by_model.readings.sum())
        for ref in METHODS:
            diff = by_day[CANDIDATE]-by_day[ref]
            omit = (diff.sum()-diff)/(len(diff)-1) if len(diff)>1 else pd.Series([np.nan])
            result.append(dict(gap_days=gap, setting=setting, reference=ref, dates=len(diff),
                               readings=int(by_model.readings.sum()[ref]), daily_reference=by_day[ref].mean(),
                               daily_candidate=by_day[CANDIDATE].mean(), pooled_reference=pooled[ref],
                               pooled_candidate=pooled[CANDIDATE], wins=int(diff.lt(-1e-10).sum()),
                               ties=int(diff.abs().le(1e-10).sum()), worst_omit_one_delta=omit.max()))
    return pd.DataFrame(result)


def spatial_stress(raw, station):
    x, y = xy(raw.lon, raw.lat)
    tiled = raw.assign(tx=np.floor(x/250).astype(int), ty=np.floor(y/250).astype(int))
    records = []
    for day in DISCOVERY[7:]:
        past = tiled[tiled.date.lt(day)]
        test = tiled[tiled.date.eq(day) & tiled.setting.isin(["Outdoor", "Indoor"])]
        blocks = []
        for (tx, ty), part in test.groupby(["tx","ty"]):
            history = past[past.tx.ne(tx) | past.ty.ne(ty)]
            assert not (history.tx.eq(tx) & history.ty.eq(ty)).any()
            blocks.append(predictions(history, part[INPUTS], station, 0))
        pred = pd.concat(blocks).reindex(test.index)
        assert pred.notna().all().all()
        records.extend(metrics(test, pred, 0))
    daily = pd.DataFrame(records)
    summary = compare(daily, HERE/"strict_route_days.csv")
    daily.to_csv(HERE/"gps_average_route_days.csv", index=False)
    summary.to_csv(HERE/"gps_average_route_comparison.csv", index=False)


def run():
    raw = load_official(DISCOVERY)
    station = read_station()
    records, checks = [], []
    for day in DISCOVERY[7:]:
        test = raw[raw.date.eq(day) & raw.setting.isin(["Indoor", "Outdoor"])]
        inputs = test[INPUTS]
        for gap in (0, 1):
            cutoff = pd.Timestamp(day)-pd.Timedelta(days=gap)
            history = raw[raw.time.lt(cutoff)]
            assert history.time.max() < cutoff <= test.time.min() and history.index.intersection(test.index).empty
            assert not set(history.session.dropna()).intersection(test.session.dropna())
            pred = predictions(history, inputs, station, gap)
            poisoned = raw.assign(pm=raw.pm.where(raw.time.lt(cutoff), -99999.0))
            shuffled = inputs.sample(frac=1, random_state=465)
            replay = predictions(poisoned, shuffled, station, gap).reindex(inputs.index)
            np.testing.assert_allclose(pred, replay, rtol=0, atol=1e-9)
            shift = (pred[CANDIDATE]-pred.local).abs()[test.setting.eq("Outdoor")]
            checks.append(dict(day=day, gap_days=gap, train_last=history.time.max(), target_first=test.time.min(),
                               earlier_dates=history.date.nunique(), readings=len(test), outdoor_readings=len(shift),
                               shared_known_sessions=0, largest_shuffle_poison_delta=float((pred-replay).abs().max().max()),
                               outdoor_median_abs_change=shift.median(), outdoor_p95_abs_change=shift.quantile(.95)))
            records.extend(metrics(test, pred, gap))
        print("Verified both schedules", day, flush=True)
    daily = pd.DataFrame(records)
    summary = compare(daily, HERE/"strict_days.csv")
    daily.to_csv(HERE/"gps_average_days.csv", index=False)
    pd.DataFrame(checks).to_csv(HERE/"gps_average_folds.csv", index=False)
    summary.to_csv(HERE/"gps_average_comparison.csv", index=False)
    all_rows = summary[summary.setting.eq("all")]
    gate = dict(beats_both_daily=bool((all_rows.daily_candidate<all_rows.daily_reference).all()),
                beats_both_pooled=bool((all_rows.pooled_candidate<all_rows.pooled_reference).all()),
                survives_ordinary_omissions=bool(all_rows[all_rows.gap_days.eq(0)].worst_omit_one_delta.lt(0).all()))
    gate["passed"] = all(gate.values())
    (HERE/"gps_average_gate.json").write_text(json.dumps(gate, indent=2)+"\n", encoding="utf-8")
    print(all_rows.to_string(index=False), flush=True)
    print(json.dumps(gate), flush=True)
    if gate["passed"]:
        spatial_stress(raw, station)


if __name__ == "__main__":
    run()

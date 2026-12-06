"""Test the locked increment from a prior-evening near-surface wildfire smoke forecast."""
import json

import numpy as np
import pandas as pd

from discovery_audit import DISCOVERY, HERE
from model import read_station
from strict_data import INPUTS, ZONE, load_official
from strict_forward import forecast

SNAPSHOT = HERE / "smoke_forecasts.csv"
BASES = ("local", "neighbour_average")


def forecast_hours(inputs):
    outdoor = inputs.loc[inputs.setting.eq("Outdoor"), "time"].dt.floor("h").drop_duplicates().sort_values()
    local = {day: pd.DatetimeIndex(hours) for day, hours in outdoor.groupby(outdoor.dt.strftime("%Y-%m-%d"))}
    requests = {}
    for day, hours in local.items():
        utc = hours.tz_localize(ZONE).tz_convert("UTC")
        requests[day] = utc.union(utc-pd.Timedelta(hours=1))
    return local, requests


def smoke_changes(inputs):
    local, requests = forecast_hours(inputs)
    if SNAPSHOT.exists():
        source = pd.read_csv(SNAPSHOT)
    else:
        from mixing_source import fetch_fields
        source = fetch_fields(requests, SNAPSHOT, "MASSDEN")
    source["valid_utc"] = pd.to_datetime(source.valid_utc, utc=True)
    source["run_utc"] = pd.to_datetime(source.run_utc, utc=True)
    if source.duplicated(["day", "valid_utc"]).any() or set(source.day) != set(requests):
        raise ValueError("The smoke snapshot does not match the requested dates")
    ok = source.loc[source.status.eq("ok")].copy()
    if not ok.empty:
        # Both values came from the same original forecast file and must agree on its time and grid.
        file_index = pd.read_csv(HERE/"mixing_forecasts.csv").query("status == 'ok'").copy()
        for col in ["valid_utc", "run_utc", "available_utc"]:
            file_index[col] = pd.to_datetime(file_index[col], utc=True)
            ok[col] = pd.to_datetime(ok[col], utc=True)
        joined = ok.merge(file_index, on=["day","valid_utc","run_utc","available_utc","row","col"],
                          validate="one_to_one", suffixes=("", "_mixing"))
        if len(joined) != len(ok):
            raise ValueError("Forecast file provenance changed")
        for col in ["latitude", "longitude"]:
            np.testing.assert_allclose(joined[col], joined[col+"_mixing"], rtol=0, atol=1e-9)
        assert ok.sha256.str.fullmatch("[0-9a-f]{64}").all()
        assert (ok.range_end-ok.range_start+1).eq(ok.field_bytes).all()
        assert np.isfinite(ok.smoke_ug_m3).all() and ok.smoke_ug_m3.ge(0).all()
    parts = []
    for day, hours in local.items():
        batch = source[source.day.eq(day)]
        cycle = pd.Timestamp(day, tz="UTC")-pd.Timedelta(hours=6)
        assert batch.run_utc.eq(cycle).all()
        assert pd.DatetimeIndex(batch.valid_utc).sort_values().equals(requests[day])
        usable = ok.loc[ok.day.eq(day)]
        field = pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC"))
        if len(usable):
            assert usable.available_utc.ge(cycle).all()
            assert usable.available_utc.lt(pd.Timestamp(day, tz=ZONE).tz_convert("UTC")).all()
            field = usable.set_index("valid_utc").smoke_ug_m3
        utc = hours.tz_localize(ZONE).tz_convert("UTC")
        current = field.reindex(utc).to_numpy()
        previous = field.reindex(utc-pd.Timedelta(hours=1)).to_numpy()
        parts.append(pd.DataFrame(dict(day=day, current=current, previous=previous, change=current-previous), index=hours))
    return pd.concat(parts).sort_index()


def coverage(changes):
    rows = []
    for day in DISCOVERY[7:]:
        part = changes.loc[changes.day.eq(day)]
        observed = part.change.dropna()
        rows.append(dict(day=day, outdoor_hours=len(part), paired_hours=len(observed),
                         hours_changing_by_one=int(observed.abs().ge(1).sum()),
                         max_abs_hourly_change=observed.abs().max(),
                         max_current_smoke=part.current.max()))
    table = pd.DataFrame(rows)
    n = int(table.outdoor_hours.sum())
    paired = int(table.paired_hours.sum())
    active = int(table.hours_changing_by_one.sum())
    dates = int(table.hours_changing_by_one.gt(0).sum())
    passed = n > 0 and paired >= .9*n and active >= 4 and dates >= 3
    return table, dict(outdoor_hours=n, paired_hours=paired, hours_changing_by_one=active,
                       dates_changing_by_one=dates, passed=bool(passed))


def score(changes, destination):
    raw = load_official(DISCOVERY)
    station = read_station()
    daily = []
    for day in DISCOVERY[7:]:
        test = raw[raw.date.eq(day) & raw.setting.isin(["Indoor", "Outdoor"])]
        delta = test.time.dt.floor("h").map(changes.change).where(test.setting.eq("Outdoor"), 0.0)
        delta = delta.fillna(0.0).clip(-5, 5)
        for gap in (0, 1):
            cutoff = pd.Timestamp(day)-pd.Timedelta(days=gap)
            train = raw[raw.time < cutoff]
            assert train.time.max() < cutoff <= test.time.min() and train.index.intersection(test.index).empty
            assert not set(train.session.dropna()).intersection(test.session.dropna())
            base = forecast(train, test[INPUTS], station, gap, methods=BASES)
            for name in BASES:
                corrected = (base[name]+delta).clip(lower=0)
                np.testing.assert_array_equal(corrected[delta.eq(0)], base.loc[delta.eq(0), name])
                for which, pred in [(name, base[name]), (name+"_smoke", corrected)]:
                    for group, part in [("all", test), *test.groupby("setting")]:
                        error = pred.reindex(part.index).to_numpy()-part.pm.to_numpy()
                        sse = float(error @ error)
                        daily.append(dict(day=day, gap_days=gap, setting=group, model=which,
                                          readings=len(part), sse=sse, rmse=np.sqrt(sse/len(part))))
    scores = pd.DataFrame(daily)
    baseline = pd.read_csv(HERE/"strict_days.csv")
    baseline = baseline[baseline.model.isin(BASES)]
    actual = scores[scores.model.isin(BASES)]
    joined = baseline.merge(actual, on=["day","gap_days","setting","model","readings"], validate="one_to_one")
    assert len(joined) == len(actual) == len(baseline)
    np.testing.assert_allclose(joined.rmse_x, joined.rmse_y, rtol=0, atol=1e-9)
    scores.to_csv(destination/"smoke_days.csv", index=False)
    paired = []
    for gap, group in scores[scores.setting.eq("all")].groupby("gap_days"):
        by_day = group.pivot(index="day", columns="model", values="rmse")
        pooled = np.sqrt(group.groupby("model").sse.sum()/group.groupby("model").readings.sum())
        for base in BASES:
            candidate = base+"_smoke"
            diff = by_day[candidate]-by_day[base]
            paired.append(dict(gap_days=gap, reference=base, daily_reference=by_day[base].mean(),
                               daily_smoke=by_day[candidate].mean(), pooled_reference=pooled[base],
                               pooled_smoke=pooled[candidate], wins=int(diff.lt(-1e-10).sum()),
                               worst_omit_one_delta=((diff.sum()-diff)/(len(diff)-1)).max()))
    summary = pd.DataFrame(paired)
    summary.to_csv(destination/"smoke_comparison.csv", index=False)
    print(summary.to_string(index=False))


def run(destination=HERE):
    inputs = load_official(DISCOVERY[7:], include_outcomes=False)[INPUTS]
    changes = smoke_changes(inputs)
    table, gate = coverage(changes)
    table.to_csv(destination/"smoke_coverage.csv", index=False)
    (destination/"smoke_gate.json").write_text(json.dumps(gate, indent=2)+"\n", encoding="utf-8")
    print(table.to_string(index=False), flush=True)
    print(json.dumps(gate), flush=True)
    if gate["passed"]:
        score(changes, destination)


if __name__ == "__main__":
    run()

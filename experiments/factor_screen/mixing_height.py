"""Evaluate a prior-evening mixing-depth forecast on the locked discovery folds."""
import json

import numpy as np
import pandas as pd

from discovery_audit import DISCOVERY, HERE, adjusted_predictions
from model import read_station
from strict_data import INPUTS, ZONE, cells, load_official
from strict_forward import forecast

SNAPSHOT = HERE / "mixing_forecasts.csv"
NAMES = ["local", "clock", "mixing"]


def weather_features(source, gap):
    values = []
    by_clock = []
    for day, block in source.groupby("day", sort=True):
        midnight = pd.Timestamp(day, tz=ZONE).tz_convert("UTC")
        cycle = pd.Timestamp(day, tz="UTC") - pd.Timedelta(hours=6)
        valid = pd.to_datetime(block.valid_utc, utc=True)
        assert pd.to_datetime(block.run_utc, utc=True).eq(cycle).all()
        expected = pd.date_range(midnight-pd.Timedelta(hours=1), periods=25, freq="h")
        if not np.array_equal(valid.to_numpy(), expected.to_numpy()):
            raise ValueError(f"Incomplete time axis on {day}")
        ok = block.status.eq("ok")
        if not pd.to_datetime(block.loc[ok, "available_utc"], utc=True).le(expected[0]).all():
            raise ValueError("Archive object arrived after cutoff")
        z = pd.Series(block.height_m.where(ok).to_numpy(), index=expected).clip(lower=50)
        change = np.log2(z.shift(1)/z).clip(-2, 2).iloc[1:]
        change.index = change.index.tz_convert(ZONE).tz_localize(None)
        past = [s for d, s in by_clock if pd.Timestamp(d) < pd.Timestamp(day)-pd.Timedelta(days=gap)]
        clock = pd.Series(np.nan, index=range(24))
        if len(past) >= 3:
            earlier = pd.concat(past, axis=1)
            clock = earlier.mean(axis=1).where(earlier.count(axis=1) >= 3)
        values.append(pd.DataFrame({"mixing":change, "clock":clock.reindex(change.index.hour).to_numpy()}))
        by_clock.append((day, pd.Series(change.to_numpy(), index=change.index.hour)))
    return pd.concat(values).sort_index()


def outdoor_hours(frame):
    return pd.DatetimeIndex(frame.loc[frame.setting.eq("Outdoor"), "time"].dt.floor("h").unique()).sort_values()


def score_fold(history, test, station, gap, x, xt, supported):
    local = forecast(history, test[INPUTS], station, gap, methods=("local",)).local
    values = {name: local.copy() for name in NAMES}
    slopes = dict.fromkeys(NAMES, 0.0)
    if supported:
        train = cells(history, station)
        outdoors = train.loc[train.setting.eq("Outdoor")]
        residual = outdoors.pm - adjusted_predictions(train, outdoors)
        response = residual.groupby(outdoors.time.dt.floor("h")).mean().reindex(x.index)
        assert response.notna().all()
        hours = test.time.dt.floor("h")
        mask = test.setting.eq("Outdoor") & hours.isin(xt.index)
        for name in ["clock", "mixing"]:
            field = x[name].to_numpy()
            slope = max(0.0, float(field @ response.to_numpy() / (4 + field @ field)))
            slopes[name] = slope
            values[name].loc[mask] = (local[mask] + slope * hours[mask].map(xt[name])).clip(lower=0)
            np.testing.assert_array_equal(values[name][~mask], local[~mask])
    result = []
    for group, part in [("all", test), *test.groupby("setting")]:
        for name in NAMES:
            error = values[name].reindex(part.index).to_numpy()-part.pm.to_numpy()
            sse = float(error @ error)
            result.append(dict(setting=group, model=name, readings=len(part), slope=slopes[name],
                               sse=sse, rmse=np.sqrt(sse/len(part))))
    return result


def compare(records, destination):
    table = pd.DataFrame(records)
    prior = pd.read_csv(HERE/"strict_days.csv").query("model == 'local'")
    current = table[table.model.eq("local")]
    replay = prior.merge(current, on=["day","gap_days","setting","readings"], validate="one_to_one")
    assert len(replay) == len(prior) == len(current)
    np.testing.assert_allclose(replay.rmse_x, replay.rmse_y, rtol=0, atol=1e-9)
    table.to_csv(destination/"mixing_days.csv", index=False)
    metric = []
    for gap, block in table[table.setting.eq("all")].groupby("gap_days"):
        daily = block.pivot(index="day", columns="model", values="rmse")
        pooled = np.sqrt(block.groupby("model").sse.sum()/block.groupby("model").readings.sum())
        for ref in ["local", "clock"]:
            delta = daily.mixing-daily[ref]
            metric.append(dict(gap_days=gap, reference=ref, daily_reference=daily[ref].mean(),
                               daily_mixing=daily.mixing.mean(), pooled_reference=pooled[ref],
                               pooled_mixing=pooled.mixing, wins=int(delta.lt(-1e-10).sum()),
                               ties=int(delta.abs().le(1e-10).sum()),
                               worst_omit_one_delta=((delta.sum()-delta)/(len(delta)-1)).max()))
    paired = pd.DataFrame(metric)
    paired.to_csv(destination/"mixing_comparison.csv", index=False)
    print(paired.to_string(index=False), flush=True)


def run(destination=HERE):
    if SNAPSHOT.exists():
        source = pd.read_csv(SNAPSHOT)
    else:
        from mixing_source import fetch_runs
        source = fetch_runs(DISCOVERY, SNAPSHOT)
    assert set(source.day) == set(DISCOVERY)
    good = source.loc[source.status.eq("ok")]
    if good.empty or good[["row","col","latitude","longitude"]].drop_duplicates().shape[0] != 1:
        raise ValueError("No verified single campus grid cell")
    inputs = load_official(DISCOVERY, include_outcomes=False)
    folds, audit = {}, []
    for gap in (0, 1):
        wx = weather_features(source, gap)
        for day in DISCOVERY[7:]:
            cutoff = pd.Timestamp(day)-pd.Timedelta(days=gap)
            past = inputs[inputs.time < cutoff]
            today = inputs[inputs.date.eq(day)]
            th = outdoor_hours(today)
            x = wx.reindex(outdoor_hours(past)).dropna()
            xt = wx.reindex(th).dropna()
            supported = len(x) >= 12 and x.index.normalize().nunique() >= 3
            short = weather_features(source.loc[source.day.le(day)], gap)
            pd.testing.assert_frame_equal(xt, short.reindex(th).dropna())
            folds[day, gap] = x, xt, bool(supported)
            audit.append(dict(day=day, gap_days=gap, target_hours=len(th), covered_hours=len(xt),
                              prior_hours=len(x), prior_dates=x.index.normalize().nunique(),
                              eligible=bool(supported and len(xt))))
    coverage = pd.DataFrame(audit)
    coverage.to_csv(destination/"mixing_coverage.csv", index=False)
    ordinary = coverage[coverage.gap_days.eq(0)]
    passed = ordinary.covered_hours.sum() >= .8*ordinary.target_hours.sum() and ordinary.eligible.sum() >= 4
    gate = dict(target_hours=int(ordinary.target_hours.sum()), paired_hours=int(ordinary.covered_hours.sum()),
                eligible_dates=int(ordinary.eligible.sum()), passed=bool(passed))
    (destination/"mixing_gate.json").write_text(json.dumps(gate, indent=2)+"\n", encoding="utf-8")
    print("Coverage", gate, flush=True)
    if not passed:
        return
    station = read_station()
    raw = load_official(DISCOVERY)
    records = []
    for (day, gap), (x, xt, supported) in folds.items():
        cutoff = pd.Timestamp(day)-pd.Timedelta(days=gap)
        past = raw[raw.time < cutoff]
        test = raw[raw.date.eq(day) & raw.setting.isin(["Indoor", "Outdoor"])]
        assert past.time.max() < cutoff <= test.time.min() and past.index.intersection(test.index).empty
        assert not set(past.session.dropna()).intersection(test.session.dropna())
        for row in score_fold(past, test, station, gap, x, xt, supported):
            records.append(dict(day=day, gap_days=gap, **row))
    compare(records, destination)


if __name__ == "__main__":
    run()

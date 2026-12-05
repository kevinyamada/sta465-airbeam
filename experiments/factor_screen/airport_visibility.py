"""Screen previous-hour airport visibility against the locked October discovery protocol."""
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

from discovery_audit import DISCOVERY, HERE, adjusted_predictions
from model import read_station
from strict_data import INPUTS, ZONE, cells, load_official
from strict_forward import forecast, summaries
from weather_source import STATION, URL, connection

CACHE = HERE / "airport_visibility_hours.csv"
FLAGS = ["visibility_km", "rh"]


def airport_hours():
    if CACHE.is_file():
        return pd.read_csv(CACHE, index_col="hour_utc", parse_dates=True)
    start = pd.Timestamp(min(DISCOVERY)).tz_localize(ZONE).tz_convert("UTC") - pd.Timedelta(days=1)
    end = (pd.Timestamp(max(DISCOVERY)) + pd.Timedelta(days=1)).tz_localize(ZONE).tz_convert("UTC")
    months = pd.period_range(start.date(), end.date(), freq="M")
    pieces = []
    with connection() as client:
        for month in months:
            params = dict(format="csv", stationID=STATION, Year=month.year, Month=month.month,
                          Day=1, timeframe=1, time="LST", submit="Download Data")
            response = client.get(URL, params=params, timeout=(10, 30))
            response.raise_for_status()
            data = pd.read_csv(io.BytesIO(response.content), encoding="utf-8-sig")
            names = data["Station Name"].dropna().unique()
            if len(names) != 1 or "TORONTO CITY CENTRE" not in names[0].upper():
                raise ValueError("Unexpected airport source")
            clock = pd.to_datetime(data["Date/Time (LST)"]).dt.tz_localize("Etc/GMT+5").dt.tz_convert("UTC")
            part = pd.DataFrame(index=pd.DatetimeIndex(clock, name="hour_utc"))
            for source, field in [("Visibility (km)", "visibility_km"), ("Rel Hum (%)", "rh")]:
                part[field] = pd.to_numeric(data[source], errors="coerce").to_numpy()
            pieces.append(part)
    weather = pd.concat(pieces).sort_index()
    weather = weather.loc[(weather.index >= start) & (weather.index < end)]
    if not weather.index.is_unique or weather.empty:
        raise ValueError("Duplicate or absent airport hours")
    weather["visibility_km"] = weather.visibility_km.where(weather.visibility_km >= 0)
    weather["rh"] = weather.rh.where(weather.rh.between(0, 100))
    temp = CACHE.with_suffix(".tmp")
    weather.to_csv(temp)
    temp.replace(CACHE)
    return weather


def lookup(hours, weather):
    hours = pd.DatetimeIndex(hours).unique().sort_values()
    start = hours.tz_localize(ZONE, ambiguous="NaT", nonexistent="NaT").tz_convert("UTC")
    earlier = start - pd.Timedelta(hours=1)
    assert (earlier[start.notna()] < start[start.notna()]).all()
    return weather.reindex(earlier).set_axis(hours)


def strength(wx, clear):
    usable = wx[FLAGS].notna().all(axis=1) & wx.rh.lt(85)
    if not np.isfinite(clear) or clear <= 0:
        return pd.Series(0.0, index=wx.index)
    return np.log(clear / wx.visibility_km.clip(lower=1)).clip(lower=0).where(usable, 0.0)


def fold_features(past, target, weather):
    past_out = past.loc[past.setting.eq("Outdoor"), "time"].dt.floor("h")
    target_out = target.loc[target.setting.eq("Outdoor"), "time"].dt.floor("h")
    historical = lookup(past_out, weather)
    current = lookup(target_out, weather)
    clear = historical.loc[historical.rh.lt(85), "visibility_km"].quantile(0.90)
    train_x = strength(historical, clear)
    active = train_x.loc[train_x.gt(0)]
    enough = len(active) >= 4 and active.index.normalize().nunique() >= 2
    target_x = strength(current, clear)
    covered = current[FLAGS].notna().all(axis=1)
    counts = dict(outdoor_hours=len(current), covered_hours=int(covered.sum()),
                  training_active_hours=len(active), training_active_dates=active.index.normalize().nunique(),
                  clear_km=clear, target_active_hours=int((target_x > 0).sum()),
                  eligible_hours=int((target_x > 0).sum()) if enough else 0)
    if not enough:
        target_x = target_x * 0
    return train_x, target_x, counts


def run():
    rows = load_official(DISCOVERY)
    weather = airport_hours()
    train_inputs = rows[INPUTS]
    audit, designs = [], {}
    for day in DISCOVERY[7:]:
        target = rows.loc[rows.date.eq(day) & rows.setting.isin(["Indoor", "Outdoor"]), INPUTS]
        for gap in (0, 1):
            cutoff = pd.Timestamp(day) - pd.Timedelta(days=gap)
            past = train_inputs.loc[train_inputs.time < cutoff]
            train_x, target_x, counts = fold_features(past, target, weather)
            designs[day, gap] = train_x, target_x
            audit.append(dict(day=day, gap_days=gap, **counts))
    coverage = pd.DataFrame(audit)
    coverage.to_csv(HERE/"airport_visibility_coverage.csv", index=False)
    ordinary = coverage.loc[coverage.gap_days.eq(0)]
    gate = dict(total_outdoor_hours=int(ordinary.outdoor_hours.sum()),
                covered_hours=int(ordinary.covered_hours.sum()),
                eligible_hours=int(ordinary.eligible_hours.sum()),
                eligible_dates=int(ordinary.eligible_hours.gt(0).sum()))
    gate["passed"] = bool(gate["covered_hours"] >= .70 * gate["total_outdoor_hours"]
                          and gate["eligible_hours"] >= 4 and gate["eligible_dates"] >= 2)
    (HERE/"airport_visibility_gate.json").write_text(json.dumps(gate, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(gate), flush=True)
    if not gate["passed"]:
        print("Insufficient exposure variation or coverage. No PM errors compared.")
        return

    station = read_station()
    records = []
    for (day, gap), (train_x, target_x) in designs.items():
        cutoff = pd.Timestamp(day) - pd.Timedelta(days=gap)
        past = rows.loc[rows.time < cutoff]
        test = rows.loc[rows.date.eq(day) & rows.setting.isin(["Indoor", "Outdoor"])]
        assert past.time.max() < cutoff and past.index.intersection(test.index).empty
        base = forecast(past, test[INPUTS], station, gap, methods=("local",)).local
        beta = 0.
        if target_x.gt(0).any():
            training = cells(past, station)
            outdoor = training.loc[training.setting.eq("Outdoor")]
            residual = outdoor.pm - adjusted_predictions(training, outdoor)
            by_hour = residual.groupby(outdoor.time.dt.floor("h")).mean().reindex(train_x.index)
            assert by_hour.notna().all()
            beta = max(0., float(train_x @ by_hour) / (1 + float(train_x @ train_x)))
        x = test.time.dt.floor("h").map(target_x).fillna(0).where(test.setting.eq("Outdoor"), 0)
        predictions = pd.DataFrame({"local": base, "visibility": base + beta*x}, index=test.index)
        np.testing.assert_array_equal(predictions.local[x.eq(0)], predictions.visibility[x.eq(0)])
        for setting, part in [("all", test), *test.groupby("setting")]:
            for model in predictions:
                errors = predictions.loc[part.index, model].to_numpy() - part.pm.to_numpy()
                sse = float(errors @ errors)
                records.append(dict(day=day, gap_days=gap, setting=setting, model=model, readings=len(part),
                                    slope=beta, sse=sse, rmse=np.sqrt(sse/len(part))))
    scores = pd.DataFrame(records)
    reference = pd.read_csv(HERE/"strict_days.csv").query("model == 'local'")
    actual = scores.loc[scores.model.eq("local")]
    paired = actual.merge(reference, on=["day","gap_days","setting","readings"], validate="one_to_one")
    assert len(paired) == len(actual) == len(reference)
    np.testing.assert_allclose(paired.rmse_x, paired.rmse_y)
    scores.to_csv(HERE/"airport_visibility_days.csv", index=False)
    summary = summaries(scores)
    print(summary.loc[summary.setting.eq("all")].round(5).to_string(index=False))


if __name__ == "__main__":
    run()

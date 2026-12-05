"""Test an inland-waterfront temperature contrast on frozen, earlier-date folds."""
import hashlib
import io
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from airport_visibility import lookup
from discovery_audit import DISCOVERY, HERE, adjusted_predictions
from model import read_station
from strict_data import INPUTS, ZONE, cells, load_official
from strict_forward import forecast
from weather_source import CACHE as ARCHIVED_WEATHER
from weather_source import STATION, URL, connection

SNAPSHOT = HERE / "airport_temperature_hours.csv"
METADATA = HERE / "airport_temperature_sources.json"
SITES = {"waterfront": (STATION, "TORONTO CITY CENTRE", 43.63, -79.40),
         "inland": (51459, "TORONTO INTL A", 43.68, -79.63)}
MODELS = ["local", "waterfront", "contrast"]


def temperatures():
    if SNAPSHOT.is_file() and METADATA.is_file():
        return pd.read_csv(SNAPSHOT, index_col="hour_utc", parse_dates=True)
    start = pd.Timestamp(min(DISCOVERY)).tz_localize(ZONE).tz_convert("UTC") - pd.Timedelta(days=1)
    end = (pd.Timestamp(max(DISCOVERY)) + pd.Timedelta(days=1)).tz_localize(ZONE).tz_convert("UTC")
    parts, sources = [], []
    with connection() as client:
        for site, (station, name, latitude, longitude) in SITES.items():
            monthly = []
            for month in pd.period_range(start.date(), end.date(), freq="M"):
                params = dict(format="csv", stationID=station, Year=month.year, Month=month.month,
                              Day=1, timeframe=1, time="LST", submit="Download Data")
                response = client.get(URL, params=params, timeout=(10, 30))
                response.raise_for_status()
                data = pd.read_csv(io.BytesIO(response.content), encoding="utf-8-sig")
                identity = data[["Station Name", "Climate ID", "Latitude (y)", "Longitude (x)"]].drop_duplicates()
                if len(identity) != 1:
                    raise ValueError(f"Ambiguous ECCC station in {site}, {month}")
                label, climate_id, lat, lon = identity.iloc[0]
                if name not in label.upper() or abs(lat-latitude) > .04 or abs(lon-longitude) > .04:
                    raise ValueError(f"Unexpected station: {label} at {lat}, {lon}")
                if site == "inland" and str(climate_id) != "6158731":
                    raise ValueError(f"Unexpected Pearson climate identifier: {climate_id}")
                times = pd.to_datetime(data["Date/Time (LST)"]).dt.tz_localize("Etc/GMT+5").dt.tz_convert("UTC")
                values = pd.to_numeric(data["Temp (°C)"], errors="coerce")
                monthly.append(pd.Series(values.to_numpy(), index=times, name=site))
                sources.append(dict(site=site, station_id=station, station_name=label, climate_id=str(climate_id),
                                    latitude=float(lat), longitude=float(lon), month=str(month), url=response.url,
                                    sha256=hashlib.sha256(response.content).hexdigest()))
            series = pd.concat(monthly).sort_index()
            if not series.index.is_unique:
                raise ValueError("Duplicate weather hours")
            parts.append(series.loc[(series.index >= start) & (series.index < end)])
    paired = pd.concat(parts, axis=1).rename_axis("hour_utc")
    if paired.empty or paired.dropna().empty:
        raise ValueError("No paired airport temperatures")
    existing = pd.read_csv(ARCHIVED_WEATHER, index_col="hour_utc", parse_dates=True)
    compare = pd.concat([paired.waterfront, existing.temp.reindex(paired.index)], axis=1).dropna()
    if compare.empty:
        raise ValueError("No overlap for the independent waterfront clock replay")
    audit = dict(months=sources, paired_hours=int(paired.dropna().shape[0]), city_cache_hours=len(compare),
                 city_cache_max_absolute_difference=float((compare.waterfront-compare.temp).abs().max()))
    SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
    paired.to_csv(SNAPSHOT)
    METADATA.write_text(json.dumps(audit, indent=2)+"\n", encoding="utf-8")
    return paired


def weather_design(history, target, wx):
    h = history.loc[history.setting.eq("Outdoor"), "time"].dt.floor("h")
    t = target.loc[target.setting.eq("Outdoor"), "time"].dt.floor("h")
    past = lookup(h, wx).dropna()
    current = lookup(t, wx)
    observed = current.dropna()
    past = past.assign(contrast=past.inland-past.waterfront)[["waterfront", "contrast"]]
    observed = observed.assign(contrast=observed.inland-observed.waterfront)[past.columns]
    spread = past.contrast.quantile(.75) - past.contrast.quantile(.25)
    enough = len(past) >= 12 and past.index.normalize().nunique() >= 3 and spread >= 1
    counts = dict(target_hours=len(current), covered_hours=len(observed), train_hours=len(past),
                  train_weather_dates=past.index.normalize().nunique(), contrast_iqr_c=spread,
                  usable_target_hours=len(observed) if enough else 0)
    center = past.mean()
    historical = (past-center)/5
    prospective = (observed.clip(past.min(), past.max(), axis="columns")-center)/5
    return historical, prospective, counts


def predictions(history, target, station, gap, x, xt, usable):
    reference = forecast(history, target, station, gap, methods=("local",)).local
    values = pd.DataFrame({model: reference.copy() for model in MODELS}, index=target.index)
    if not usable:
        return values
    training = cells(history, station)
    outdoor = training.loc[training.setting.eq("Outdoor")]
    residual = outdoor.pm - adjusted_predictions(training, outdoor)
    residual = residual.groupby(outdoor.time.dt.floor("h")).mean().reindex(x.index)
    assert residual.notna().all()
    when = target.time.dt.floor("h")
    apply = target.setting.eq("Outdoor") & when.isin(xt.index)
    for model, columns in [("waterfront", ["waterfront"]), ("contrast", ["waterfront", "contrast"])]:
        reg = Ridge(alpha=1, fit_intercept=False, solver="cholesky").fit(x[columns], residual)
        hourly = pd.Series(reg.predict(xt[columns]), index=xt.index)
        values.loc[apply, model] = (reference.loc[apply] + when.loc[apply].map(hourly)).clip(lower=0)
        np.testing.assert_array_equal(values.loc[~apply, model], reference.loc[~apply])
    return values


def compare(scores):
    records = []
    for gap, group in scores.loc[scores.setting.eq("all")].groupby("gap_days"):
        rmse = group.pivot(index="day", columns="model", values="rmse")
        pooled = np.sqrt(group.groupby("model").sse.sum()/group.groupby("model").readings.sum())
        for ref in ["local", "waterfront"]:
            delta = rmse.contrast-rmse[ref]
            records.append(dict(gap_days=gap, reference=ref, dates=len(delta), days_won=int(delta.lt(0).sum()),
                                reference_daily=rmse[ref].mean(), contrast_daily=rmse.contrast.mean(),
                                reference_pooled=pooled[ref], contrast_pooled=pooled.contrast,
                                worst_omit_one_delta=((delta.sum()-delta)/(len(delta)-1)).max()))
    return pd.DataFrame(records)


def run():
    wx = temperatures()
    raw = load_official(DISCOVERY)
    evaluation = raw.date.isin(DISCOVERY[7:]) & raw.setting.eq("Outdoor")
    target_hours = raw.loc[evaluation, "time"].dt.floor("h").unique()
    for local_hour in target_hours:
        utc_hour = pd.Timestamp(local_hour).tz_localize(ZONE).tz_convert("UTC")
        earlier_only = wx.loc[wx.index < utc_hour]
        expected = wx.reindex([utc_hour-pd.Timedelta(hours=1)]).to_numpy()
        np.testing.assert_allclose(lookup([local_hour], wx).to_numpy(), expected, equal_nan=True)
        np.testing.assert_allclose(lookup([local_hour], earlier_only).to_numpy(), expected, equal_nan=True)
    print("Truncated-source lookups reproduced", len(target_hours), "outdoor hours", flush=True)
    audit, folds = [], {}
    for day in DISCOVERY[7:]:
        test = raw.loc[raw.date.eq(day) & raw.setting.isin(["Indoor", "Outdoor"]), INPUTS]
        for gap in (0, 1):
            cutoff = pd.Timestamp(day)-pd.Timedelta(days=gap)
            history = raw.loc[raw.time < cutoff, INPUTS]
            x, xt, counts = weather_design(history, test, wx)
            folds[day, gap] = x, xt, counts["usable_target_hours"]
            audit.append(dict(day=day, gap_days=gap, **counts))
    coverage = pd.DataFrame(audit)
    coverage.to_csv(HERE/"airport_temperature_coverage.csv", index=False)
    ordinary = coverage.loc[coverage.gap_days.eq(0)]
    passed = (ordinary.covered_hours.sum() >= .8*ordinary.target_hours.sum()
              and ordinary.usable_target_hours.gt(0).sum() >= 4)
    print("Covered and total target hours", ordinary.covered_hours.sum(), ordinary.target_hours.sum(),
          "eligible dates", ordinary.usable_target_hours.gt(0).sum(), "passed", passed, flush=True)
    if not passed:
        return
    station = read_station()
    records = []
    for (day, gap), (x, xt, usable) in folds.items():
        cutoff = pd.Timestamp(day)-pd.Timedelta(days=gap)
        history = raw.loc[raw.time < cutoff]
        test = raw.loc[raw.date.eq(day) & raw.setting.isin(["Indoor", "Outdoor"])]
        assert history.index.intersection(test.index).empty and history.time.max() < cutoff
        values = predictions(history, test[INPUTS], station, gap, x, xt, usable)
        np.testing.assert_array_equal(values.loc[test.setting.eq("Indoor"), "contrast"],
                                      values.loc[test.setting.eq("Indoor"), "local"])
        for setting, part in [("all", test), *test.groupby("setting")]:
            for model in MODELS:
                error = values.loc[part.index, model].to_numpy()-part.pm.to_numpy()
                sse = float(error @ error)
                records.append(dict(day=day, gap_days=gap, setting=setting, model=model, readings=len(part),
                                    rmse=np.sqrt(sse/len(part)), sse=sse))
    scores = pd.DataFrame(records)
    saved = pd.read_csv(HERE/"strict_days.csv").query("model == 'local'")
    actual = scores.loc[scores.model.eq("local")]
    checked = actual.merge(saved, on=["day", "gap_days", "setting", "readings"], validate="one_to_one")
    assert len(checked) == len(saved) == len(actual)
    np.testing.assert_allclose(checked.rmse_x, checked.rmse_y)
    result = compare(scores)
    scores.to_csv(HERE/"airport_temperature_days.csv", index=False)
    result.to_csv(HERE/"airport_temperature_comparison.csv", index=False)
    print(result.round(5).to_string(index=False))


if __name__ == "__main__":
    run()

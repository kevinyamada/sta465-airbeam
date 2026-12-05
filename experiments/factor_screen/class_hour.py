"""Check support for matched ten-minute campus windows using date, setting and GPS."""
import json

import numpy as np
import pandas as pd

from discovery_audit import DISCOVERY, HERE, adjusted_predictions
from model import read_station, xy
from strict_data import INPUTS, cells, load_official
from strict_forward import forecast

WINDOWS = {"class_change": 0, "placebo": 30}
KEYS = ["hour", "tile_x", "tile_y"]


def window_rows(inputs, start_minute):
    t = inputs.time
    elapsed = t.dt.minute - start_minute
    select = (inputs.setting.eq("Outdoor") & t.dt.dayofweek.lt(5)
              & t.dt.normalize().between("2026-09-28", "2026-10-09")
              & t.dt.hour.between(9, 16) & elapsed.between(0, 19))
    part = inputs.loc[select]
    x, y = xy(part.lon, part.lat)
    return pd.DataFrame(dict(hour=part.time.dt.floor("h"), tile_x=np.floor(x/100).astype(int),
                             tile_y=np.floor(y/100).astype(int), second=elapsed[select].ge(10)), index=part.index)


def paired(table, value):
    if table.empty:
        return pd.DataFrame(columns=[False, True], index=pd.MultiIndex.from_arrays([[], [], []], names=KEYS))
    return (table.groupby(KEYS+["second"])[value].mean().unstack("second")
            .reindex(columns=[False, True]).dropna())


def coverage(inputs):
    records = []
    for name, start in WINDOWS.items():
        win = window_rows(inputs, start)
        pairs = paired(win.assign(present=1), "present")
        hours = pairs.index.get_level_values("hour")
        for day in DISCOVERY[7:]:
            begin = pd.Timestamp(day)
            today = hours.normalize() == begin
            for gap in (0, 1):
                past = hours[hours < begin-pd.Timedelta(days=gap)]
                supported = past.nunique() >= 4 and past.normalize().nunique() >= 2
                records.append(dict(method=name, day=day, gap_days=gap, prior_paired_hours=past.nunique(),
                                    prior_paired_dates=past.normalize().nunique(), target_paired_hours=hours[today].nunique(),
                                    target_paired_square_hours=int(today.sum()), train_supported=supported,
                                    evaluable=bool(supported and today.any())))
    return pd.DataFrame(records)


def score(audit):
    raw = load_official(DISCOVERY)
    station = read_station()
    records = []
    for day in DISCOVERY[7:]:
        test = raw.loc[raw.date.eq(day) & raw.setting.isin(["Indoor", "Outdoor"])]
        inputs = test[INPUTS]
        for gap in (0, 1):
            cutoff = pd.Timestamp(day)-pd.Timedelta(days=gap)
            past = raw.loc[raw.time < cutoff]
            assert past.time.max() < cutoff and past.index.intersection(test.index).empty
            local = forecast(past, inputs, station, gap, methods=("local",)).local
            train = cells(past, station)
            outdoor = train.loc[train.setting.eq("Outdoor")]
            residual = outdoor.pm - adjusted_predictions(train, outdoor)
            values = {"local": local}
            effects = {"local": 0.0}
            for method, start in WINDOWS.items():
                train_win = window_rows(outdoor[INPUTS], start)
                differences = paired(train_win.assign(residual=residual.reindex(train_win.index)), "residual")
                hour_effect = (differences[False]-differences[True]).groupby(level="hour").mean()
                date_effect = hour_effect.groupby(hour_effect.index.normalize()).mean()
                check = audit.loc[audit.method.eq(method) & audit.gap_days.eq(gap) & audit.day.eq(day)].iloc[0]
                assert len(hour_effect) == check.prior_paired_hours and len(date_effect) == check.prior_paired_dates
                effect = float(date_effect.mean()) if check.train_supported else 0.0
                target_win = window_rows(inputs, start)
                delta = pd.Series(0.0, index=inputs.index)
                delta.loc[target_win.index] = np.where(target_win.second, -effect/2, effect/2)
                values[method] = (local + delta).clip(lower=0)
                np.testing.assert_array_equal(values[method][delta.eq(0)], local[delta.eq(0)])
                effects[method] = effect
            for setting, part in [("all", test), *test.groupby("setting")]:
                for method, prediction in values.items():
                    err = prediction.loc[part.index].to_numpy()-part.pm.to_numpy()
                    sse = float(err @ err)
                    records.append(dict(day=day, gap_days=gap, setting=setting, model=method, readings=len(part),
                                        difference=effects[method], sse=sse, rmse=np.sqrt(sse/len(part))))
    scores = pd.DataFrame(records)
    reference = pd.read_csv(HERE/"strict_days.csv").query("model == 'local'")
    actual = scores.loc[scores.model.eq("local")]
    validated = actual.merge(reference, on=["day","gap_days","setting","readings"], validate="one_to_one")
    assert len(validated) == len(actual) == len(reference)
    np.testing.assert_allclose(validated.rmse_x, validated.rmse_y, rtol=0, atol=1e-9)
    scores.to_csv(HERE/"class_hour_days.csv", index=False)
    records = []
    for gap, part in scores.loc[scores.setting.eq("all")].groupby("gap_days"):
        daily = part.pivot(index="day", columns="model", values="rmse")
        pooled = np.sqrt(part.groupby("model").sse.sum()/part.groupby("model").readings.sum())
        for ref in ["local", "placebo"]:
            delta = daily.class_change - daily[ref]
            records.append(dict(gap_days=gap, reference=ref, daily_reference=daily[ref].mean(),
                                daily_candidate=daily.class_change.mean(), pooled_reference=pooled[ref],
                                pooled_candidate=pooled.class_change, wins=int(delta.lt(-1e-10).sum()),
                                ties=int(delta.abs().le(1e-10).sum()),
                                worst_omit_one_delta=((delta.sum()-delta)/(len(delta)-1)).max()))
    comparison = pd.DataFrame(records)
    comparison.to_csv(HERE/"class_hour_comparison.csv", index=False)
    print(comparison.round(5).to_string(index=False))


def run():
    inputs = load_official(DISCOVERY, include_outcomes=False)[INPUTS]
    audit = coverage(inputs)
    audit.to_csv(HERE/"class_hour_coverage.csv", index=False)
    ordinary = audit.loc[audit.gap_days.eq(0) & audit.method.eq("class_change")]
    count = int(ordinary.evaluable.sum())
    decision = dict(evaluable_dates=count, required_dates=3, passed=bool(count >= 3))
    (HERE/"class_hour_gate.json").write_text(json.dumps(decision, indent=2)+"\n", encoding="utf-8")
    print(audit.loc[audit.gap_days.eq(0)].to_string(index=False))
    print(json.dumps(decision), flush=True)
    if decision["passed"]:
        score(audit)


if __name__ == "__main__":
    run()

"""Forward-score the two locked alternatives at each individual official reading."""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.linear_model import Ridge

from discovery_audit import DISCOVERY, HERE, adjusted_predictions
from model import fit, read_station, xy
from screen import local_components, local_training_cells
from setting_pooling import design
from strict_data import INPUTS, cells, load_official, station_inputs


def hourly_intercepts(train, target):
    # New target hours have no training-hour indicator. Their offsets are exactly zero.
    hours = pd.get_dummies(train.time.dt.floor("h"), dtype=float).to_numpy()
    predictions = np.empty(len(target))
    for observed, spec in [(True, "station_spatial"), (False, "spatial")]:
        selected = target.background.notna().eq(observed)
        if not selected.any():
            continue
        reference = fit(train, spec)
        x = design(train, spec, reference["background_fill"], False)
        xt = design(target.loc[selected], spec, reference["background_fill"], False)
        reg = Ridge(alpha=reference["alpha"], solver="cholesky")
        reg.fit(np.column_stack([x, hours]), train.pm)
        predictions[selected] = reg.intercept_ + xt @ reg.coef_[:x.shape[1]]
    return np.maximum(0, predictions)


def average_neighbours(train, target):
    history = local_training_cells(train)
    increment = pd.Series(0.0, index=target.index)
    support = pd.Series(0.0, index=target.index)
    for setting, part in target.groupby("setting"):
        lookup = cKDTree(np.column_stack(xy(part.lon, part.lat)))
        for _, day in history.loc[history.setting.eq(setting)].groupby("date"):
            sites = cKDTree(np.column_stack(xy(day.lon, day.lat)))
            pairs = lookup.sparse_distance_matrix(sites, 75, output_type="coo_matrix")
            keep = pairs.data < 75
            i, j = pairs.row[keep], pairs.col[keep]
            weight = np.exp(-0.5*(pairs.data[keep]/50)**2)
            total = np.bincount(i, weights=weight, minlength=len(part))
            amounts = np.bincount(i, weights=weight*day.residual.to_numpy()[j], minlength=len(part))
            average = np.divide(amounts, total, out=np.zeros(len(part)), where=total > 0)
            day_weight = np.zeros(len(part))
            np.maximum.at(day_weight, i, weight)
            increment.loc[part.index] += average * day_weight
            support.loc[part.index] += day_weight
    return (increment / (3 + support)).to_numpy()


METHODS = ("local", "hour_offsets", "neighbour_average")


def forecast(raw, inputs, station, gap=0, methods=METHODS, *, history_station=None):
    if not methods or set(methods).difference(METHODS):
        raise ValueError("Unknown forecast method")
    if list(inputs.columns) != INPUTS or not inputs.index.is_unique:
        raise ValueError("Forecasting requires uniquely identified instructor-input rows")
    target_days = inputs.time.dt.normalize().unique()
    if len(target_days) != 1:
        raise ValueError("Use one target date per fit")
    cutoff = pd.Timestamp(target_days[0]) - pd.Timedelta(days=gap)
    past = raw.loc[raw.time < cutoff]
    if past.empty or not past.time.max() < cutoff:
        raise ValueError("No eligible earlier training history")
    train = cells(past, station if history_station is None else history_station)
    target = station_inputs(inputs, station)
    base = adjusted_predictions(train, target)
    local, support = local_components(train, target)
    values = {"local": np.maximum(0, base + local)}
    if "hour_offsets" in methods:
        values["hour_offsets"] = np.maximum(0, hourly_intercepts(train, target) + local)
    if "neighbour_average" in methods:
        smoothed = average_neighbours(train, target)
        assert (smoothed[support == 0] == 0).all()
        values["neighbour_average"] = np.maximum(0, base + smoothed)
    result = pd.DataFrame({name: values[name] for name in methods}, index=target.index)
    if not np.isfinite(result).all().all():
        raise ValueError("Non-finite forward prediction")
    return result


def summaries(daily):
    records = []
    for (gap, subset, name), group in daily.groupby(["gap_days", "setting", "model"]):
        ref = daily.loc[daily.gap_days.eq(gap) & daily.setting.eq(subset) & daily.model.eq("local")]
        paired = group.merge(ref, on=["day", "readings"], suffixes=("", "_ref"), validate="one_to_one")
        assert len(paired) == len(ref) == len(group)
        delta = paired.rmse - paired.rmse_ref
        drop_one = (delta.sum() - delta) / (len(delta)-1)
        records.append(dict(gap_days=gap, setting=subset, model=name, days=len(paired),
                            readings=int(paired.readings.sum()), daily_rmse=paired.rmse.mean(),
                            pooled_rmse=np.sqrt(paired.sse.sum()/paired.readings.sum()),
                            days_won=int(delta.lt(0).sum()), worst_omit_one_delta=drop_one.max()))
    return pd.DataFrame(records)


def run():
    raw = load_official(DISCOVERY)
    station = read_station()
    folds, records = [], []
    for day in DISCOVERY[7:]:
        test = raw.loc[raw.date.eq(day) & raw.setting.isin(["Indoor", "Outdoor"])]
        inputs = test[INPUTS]
        # Withhold all station values from the target clock hour onward. Each lookup must replay.
        for hour, part in inputs.groupby(inputs.time.dt.floor("h")):
            full = station_inputs(part, station)
            truncated = station_inputs(part, station.loc[station.index < hour])
            pd.testing.assert_series_equal(full.background, truncated.background)
        for gap in (0, 1):
            cutoff = pd.Timestamp(day) - pd.Timedelta(days=gap)
            past = raw.loc[raw.time < cutoff]
            shared_sessions = set(past.session.dropna()) & set(test.session.dropna())
            assert not shared_sessions and past.index.intersection(test.index).empty
            assert set(past.date).isdisjoint(test.date)
            assert set(past.date).issubset(DISCOVERY) and past.time.max() < cutoff <= inputs.time.min()
            predicted = forecast(raw, inputs, station, gap)
            poisoned = raw.copy()
            poisoned.loc[poisoned.time >= cutoff, "pm"] = -99999.0
            shuffled = inputs.sample(frac=1, random_state=465)
            replay = forecast(poisoned, shuffled, station, gap).reindex(inputs.index)
            np.testing.assert_allclose(predicted, replay, rtol=0, atol=1e-9)
            folds.append(dict(day=day, gap_days=gap, last_train=past.time.max(), first_target=inputs.time.min(),
                              separation_hours=(inputs.time.min()-past.time.max()).total_seconds()/3600,
                              train_dates=past.date.nunique(), train_raw_rows=len(past), target_rows=len(inputs),
                              target_known_session_rows=int(test.session.notna().sum()), shared_known_sessions=len(shared_sessions),
                              prior_station_rows=int(station_inputs(inputs, station).background.notna().sum()),
                              shuffled_poison_max_delta=float(np.max(np.abs(predicted-replay).to_numpy()))))
            for subset, part in [("all", test), *test.groupby("setting")]:
                for name in predicted:
                    errors = predicted.loc[part.index, name].to_numpy() - part.pm.to_numpy()
                    sse = float(errors @ errors)
                    records.append(dict(day=day, gap_days=gap, setting=subset, model=name,
                                        readings=len(part), sse=sse, rmse=np.sqrt(sse/len(part))))
        print("Completed both forward fits and leakage checks", day, flush=True)
    daily = pd.DataFrame(records)
    summary = summaries(daily)
    pd.DataFrame(folds).to_csv(HERE/"strict_folds.csv", index=False)
    daily.to_csv(HERE/"strict_days.csv", index=False)
    summary.to_csv(HERE/"strict_summary.csv", index=False)
    print(summary.loc[summary.setting.eq("all")].round(5).to_string(index=False))
    print("Clock/GPS matched official discovery rows", int(raw.session.notna().sum()),
          "identified sessions", raw.session.nunique(), flush=True)


if __name__ == "__main__":
    run()

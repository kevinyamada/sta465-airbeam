"""Audit which walks depend on setting. Optionally score a metadata-only revision by ID."""
import argparse
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from build_walks import DEST, HERE, ROOT, get_release
from model import read_station
from predict import key
from predict_walks import IDENTIFIERS, MODEL, PREDICTION, predict_walks, targets
from sources import fetch_hours


def align(raw, rows, original, reference):
    """Reject new, duplicated, moved or retimed targets before applying a locked fit."""
    ids = [c for c in raw if key(c) in IDENTIFIERS]
    if len(ids) != 1:
        raise ValueError("Need one instructor ID column")
    current = pd.Index(raw[ids[0]])
    old = pd.Index(original.iloc[:, 0])
    if not old.is_unique or not current.is_unique or len(old) != len(current) or "" in current:
        raise ValueError("Missing or duplicate target IDs")
    positions = old.get_indexer(current)
    if (positions < 0).any():
        raise ValueError("Target ID set changed")
    expected = reference.iloc[positions].reset_index(drop=True)
    if not rows.time.equals(expected.time):
        raise ValueError("Timestamp changed for a target ID")
    if "date" in raw and not raw.date.eq(rows.time.dt.strftime("%Y-%m-%d")).all():
        raise ValueError("Date and time disagree")
    if not np.allclose(rows[["lon","lat"]], expected[["lon","lat"]], atol=1e-10, rtol=0):
        raise ValueError("Coordinates changed for a target ID")
    return positions


def checked_revision(path, original, reference, scenarios, bundle, station):
    raw, rows = targets(path)  # loads only ID and permitted metadata
    positions = align(raw, rows, original, reference)
    if rows.setting.eq("Unknown").all():
        raise ValueError("No supplied settings recognized")
    baseline = scenarios.iloc[positions].reset_index(drop=True)
    expected = np.select([rows.setting.eq("Indoor"), rows.setting.eq("Outdoor")],
                         [baseline.Indoor, baseline.Outdoor], default=baseline.Unknown)
    estimates = predict_walks(rows, bundle, station).round(6)
    np.testing.assert_allclose(estimates, expected, atol=1e-6, rtol=0)
    raw[PREDICTION] = estimates
    print("Setting counts", rows.setting.value_counts().to_dict())
    return raw


def self_test(original, rows, scenarios, bundle, station, temp):
    shuffled = original.assign(indoor=np.resize(["Indoor", "Outdoor", ""], len(rows)),
                               pm2_5="decoy").sample(frac=1, random_state=465)
    path = temp / "mixed.csv"
    shuffled.to_csv(path, index=False)
    result = checked_revision(path, original, rows, scenarios, bundle, station)
    assert "pm2_5" not in result and result.iloc[:, 0].tolist() == shuffled.iloc[:, 0].tolist()
    for case in ("duplicated", "swapped", "retimed", "moved"):
        raw, changed = original.copy(), rows.copy()
        if case == "duplicated":
            raw.iloc[0, 0] = raw.iloc[1, 0]
        if case == "swapped":
            raw.iloc[[0, -1], 0] = raw.iloc[[-1, 0], 0].to_numpy()
        if case == "retimed":
            changed.loc[0, "time"] += pd.Timedelta(seconds=1)
        if case == "moved":
            changed.loc[0, "lat"] += 0.0001
        try:
            align(raw, changed, original, rows)
        except ValueError:
            continue
        raise AssertionError(case)
    print("Shuffled replay and four rejection checks passed")


def summarize(part, day, availability):
    gap = (part.Outdoor - part.Indoor).abs()
    shift = pd.concat([(part[s] - part.Unknown).abs() for s in ("Indoor","Outdoor")], axis=1).max(axis=1)
    return dict(date=day, station=availability, rows=len(part),
                mean_abs_setting_gap=gap.mean(), median_abs_setting_gap=gap.median(),
                p90_abs_setting_gap=gap.quantile(.90), mean_max_shift=shift.mean(),
                outside_pair=int(((part.Unknown < part[["Indoor","Outdoor"]].min(axis=1)) |
                                  (part.Unknown > part[["Indoor","Outdoor"]].max(axis=1))).sum()))


def run(revision=None, refresh=False):
    original, rows = get_release()
    station = read_station()
    with gzip.open(MODEL, "rt", encoding="utf-8") as stream:
        bundle = json.load(stream)
    reserved = set(json.loads((ROOT/"results/model_selection.json").read_text())["test_days"])
    assert len(reserved) == 7
    for fit in bundle["fits"].values():
        assert reserved.isdisjoint(fit["training_dates"])
    scenarios = pd.read_csv(HERE/"walk_scenarios.csv", index_col="row_zero_based")
    assert scenarios.index.equals(rows.index)
    for setting in ("Indoor", "Outdoor", "Unknown"):
        estimate = predict_walks(rows.assign(setting=setting), bundle, station)
        np.testing.assert_allclose(estimate, scenarios[setting], atol=5.01e-7, rtol=0)
    frozen = pd.read_csv(DEST, dtype=str, keep_default_na=False)
    assert frozen.iloc[:, 0].tolist() == original.iloc[:, 0].tolist()
    np.testing.assert_allclose(frozen[PREDICTION].astype(float), scenarios.Unknown, rtol=0, atol=0)
    hours = rows.time.dt.floor("h") - pd.Timedelta(hours=1)
    covered = hours.map(station).notna()
    day = rows.time.dt.strftime("%Y-%m-%d")
    stats = [summarize(scenarios, "all", "all")]
    for d, part in scenarios.groupby(day):
        stats.append(summarize(part, d, "all"))
    for (d, ok), part in scenarios.groupby([day, covered]):
        if not covered[day.eq(d)].all():
            stats.append(summarize(part, d, "available" if ok else "missing"))
    with TemporaryDirectory() as folder:
        temp = Path(folder)
        self_test(original, rows, scenarios, bundle, station, temp)
        if refresh:
            for date in sorted(hours.loc[~covered].dt.date.unique()):
                dest = temp / "station.csv"
                fetch_hours(date, date, dest)
                used = hours.loc[hours.dt.date.eq(date)].drop_duplicates()
                np.testing.assert_allclose(used.map(station), used.map(read_station(dest)),
                                           atol=0, rtol=0, equal_nan=True)
                print(date, "unchanged public hours, missing", int(used.map(station).isna().sum()))
    table = pd.DataFrame(stats).round(6)
    print(table.to_string(index=False))
    table.to_csv(HERE/"walk_setting_sensitivity.csv", index=False)
    if revision is not None:
        result = checked_revision(revision, original, rows, scenarios, bundle, station)
        destination = ROOT/"data/private/updated_walk_predictions.csv"
        result.to_csv(destination, index=False, mode="x")
        print("Saved private revision", destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", type=Path)
    parser.add_argument("--refresh-gap", action="store_true")
    args = parser.parse_args()
    run(args.revision, args.refresh_gap)

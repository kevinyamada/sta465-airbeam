"""Score the released STA465 walks with the frozen earlier-date spatial fits."""
import argparse
import csv
import gzip
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from model import MODELS, features, read_station, xy
from predict import key, parse_rows, target_columns

MODEL = MODELS / "campus_forward.json.gz"
PREDICTION = "pm2_5_prediction"
IDENTIFIERS = {"", "unnamed0", "id", "row", "index", "rowid", "targetid",
               "sampleid", "observationid", "locationid"}


def targets(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        header = next(csv.reader(handle))
    names = pd.read_csv(path, nrows=0, encoding="utf-8-sig").columns
    fields = target_columns(names)
    if not all(fields[:3]) or len(set(header)) != len(header):
        raise ValueError("Expected distinct target fields including time and GPS")
    # Only identifiers, time, GPS and the supplied setting may cross this boundary.
    keep = [c for c in names if c in fields or key(c) in IDENTIFIERS]
    raw = pd.read_csv(path, dtype=str, usecols=keep, keep_default_na=False, encoding="utf-8-sig")
    if raw.empty:
        raise ValueError("Empty target file")
    parsed = parse_rows(raw)
    raw.columns = [header[names.get_loc(c)] for c in keep]
    return raw, parsed


def local_effect(sites, block):
    points = np.column_stack(xy(block.lon, block.lat))
    total = np.zeros(len(block))
    weight = np.zeros(len(block))
    for group in sites:
        data = np.asarray(group, dtype=float)
        tree = cKDTree(np.column_stack(xy(data[:, 0], data[:, 1])))
        distance, index = tree.query(points, distance_upper_bound=75)
        hit = np.isfinite(distance)
        w = np.exp(-0.5 * (distance[hit] / 50) ** 2)
        total[hit] += w * data[index[hit], 2]
        weight[hit] += w
    return total / (3 + weight)


def predict_walks(inputs, bundle, station):
    days = inputs.time.dt.strftime("%Y-%m-%d")
    output = pd.Series(np.nan, index=inputs.index)
    for day, part in inputs.groupby(days):
        if day not in bundle["dates"]:
            raise ValueError(f"No locked fit for {day}. Rebuild from approved training history.")
        model = bundle["fits"][bundle["dates"][day]]
        if max(model["training_dates"]) >= day or set(model["training_dates"]) & set(bundle["dates"]):
            raise ValueError("Invalid training cutoff")
        previous = part.time.dt.floor("h") - pd.Timedelta(hours=1)
        part = part.assign(background=previous.map(station))
        for (setting, covered), block in part.groupby(["setting", part.background.notna()]):
            params = model["station_spatial" if covered else "spatial"]
            x = features(block, params["spec"], params["background_fill"])
            design = np.column_stack([x, x if setting == "Unknown" else np.zeros_like(x)])
            fitted = np.maximum(0, params["intercept"] + design @ params["weights"])
            adjustment = local_effect(model["sites"].get(setting, []), block)
            output.loc[block.index] = np.maximum(0, fitted + adjustment)
    if not np.isfinite(output).all():
        raise ValueError("Incomplete predictions")
    return output


def score(source, destination):
    if source.resolve() == destination.resolve():
        raise ValueError("Choose a separate prediction file")
    raw, inputs = targets(source)
    with gzip.open(MODEL, "rt", encoding="utf-8") as f:
        bundle = json.load(f)
    raw[PREDICTION] = predict_walks(inputs, bundle, read_station()).round(6)
    destination.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as tmp:
        path = Path(tmp.name)
    try:
        raw.to_csv(path, index=False, lineterminator="\n")
        os.replace(path, destination)
    finally:
        path.unlink(missing_ok=True)
    print(f"Wrote {len(raw):,} predictions. Missing settings: {inputs.setting.eq('Unknown').sum():,}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    score(args.input, args.output)

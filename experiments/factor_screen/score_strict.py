"""Score a private target file from official observations on strictly earlier development dates."""
import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from strict_data import DEV, INPUTS, ZONE, load_official
from strict_forward import forecast
from model import read_station
from predict import key, parse_rows, station_for_targets, target_columns

METHODS = ("local", "neighbour_average")
IDS = {"id", "row", "index", "rowid", "targetid", "sampleid", "observationid", "locationid"}
RESPONSES = {"pm25", "pm25prediction", "predictedpm25", "prediction"}


def score_file(source, destination, method="local", timezone=ZONE, station_path=None, refresh=False, column=None):
    if method not in METHODS:
        raise ValueError("Choose an available private scoring method")
    if source.resolve() == destination.resolve():
        raise ValueError("Choose an output path separate from the target file")
    header = pd.read_csv(source, nrows=0, encoding="utf-8-sig").columns
    fields = target_columns(header)
    if not all(fields[:3]):
        raise ValueError("Need a target timestamp, latitude and longitude")
    # Read only known identity and prediction-input columns, even when extra sensor columns exist.
    keep = [name for name in header if name in fields or key(name) in IDS]
    raw = pd.read_csv(source, usecols=keep, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    if raw.empty:
        raise ValueError("Empty target file")
    candidates = [name for name in header if key(name) in RESPONSES]
    output_name = column or (candidates[0] if len(candidates) == 1 else "pm2_5_prediction")
    if output_name in keep:
        raise ValueError("The prediction column conflicts with a target identifier or predictor")
    inputs = parse_rows(raw, timezone)[INPUTS]
    days = inputs.time.dt.strftime("%Y-%m-%d")
    historical_days = [d for d in DEV if d < days.max()]
    if not historical_days or min(historical_days) >= days.min():
        raise ValueError("At least one target date has no earlier official development history")
    history = load_official(historical_days)
    past_station = read_station()
    station = station_for_targets(inputs.time, station_path, refresh)
    predictions = pd.Series(np.nan, index=inputs.index, dtype=float)
    for _, target in inputs.groupby(days, sort=False):
        predictions.loc[target.index] = forecast(history, target, station, methods=(method,),
                                                 history_station=past_station)[method]
    if not np.isfinite(predictions).all() or predictions.lt(0).any():
        raise ValueError("Invalid strict predictions")
    result = raw.assign(**{output_name: predictions.round(6)})
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False, suffix=".csv") as tmp:
        temporary = Path(tmp.name)
    try:
        result.to_csv(temporary, index=False)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Wrote {len(result)} private {method} predictions to {destination}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--method", choices=METHODS, default="local")
    parser.add_argument("--timezone", default=ZONE)
    parser.add_argument("--station", type=Path, help="Override independent station hours for targets")
    parser.add_argument("--refresh-station", action="store_true")
    parser.add_argument("--column")
    args = parser.parse_args()
    score_file(args.input, args.output, args.method, args.timezone, args.station, args.refresh_station, args.column)

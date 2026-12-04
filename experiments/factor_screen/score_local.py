"""Score a private target CSV with the locked local correction, using earlier development dates."""
import argparse
from pathlib import Path

import numpy as np

from discovery_audit import DEV, load_rows
from screen import local_adjustment
from temporal_gap import adjusted_predictions
from predict import score


def score_file(input_path, output_path, timezone="America/Toronto", refresh=False, station=None, column=None):
    history = load_rows(DEV)

    def predict_rows(_bundle, target):
        predictions = np.empty(len(target))
        dates = target.time.dt.strftime("%Y-%m-%d")
        for day in dates.unique():
            train = history.loc[history.date < day]
            if train.empty:
                raise ValueError(f"No earlier class development dates for a forward prediction on {day}")
            mask = dates.eq(day)
            part = target.loc[mask]
            predictions[mask] = np.maximum(0, adjusted_predictions(train, part) + local_adjustment(train, part))
        return predictions, target.background.notna().to_numpy()

    return score(input_path, output_path, timezone=timezone, refresh=refresh,
                 station_path=station, column=column, prediction_fn=predict_rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--timezone", default="America/Toronto")
    parser.add_argument("--refresh-station", action="store_true")
    parser.add_argument("--station", type=Path)
    parser.add_argument("--column")
    args = parser.parse_args()
    score_file(args.input, args.output, args.timezone, args.refresh_station, args.station, args.column)

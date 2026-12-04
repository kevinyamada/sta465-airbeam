"""Use non-PM training channels to diagnose the uncertain class clock."""
import io
import subprocess

import numpy as np
import pandas as pd

from discovery_audit import DISCOVERY, HERE
from predictors import environmental_table
from prepare import UPSTREAM


def run():
    root = HERE.parents[1]
    locations = [root / "data/source", root.parent / "sta465-airbeam/data/source"]
    source = next(path for path in locations if (path / ".git").exists())
    payload = subprocess.check_output(["git", "-C", str(source), "show", UPSTREAM + ":data/train.csv"])
    raw = pd.read_csv(io.BytesIO(payload), usecols=["timestamp", "date", "lat", "lon", "indoor",
                                                     "temperature_f", "humidity_pct"])
    raw = raw.loc[pd.to_datetime(raw.date).dt.strftime("%Y-%m-%d").isin(DISCOVERY)].copy()
    raw["clock"] = pd.to_datetime(raw.timestamp)
    personal = pd.read_csv(root / "data/personal.csv.gz", usecols=["time", "latitude", "longitude"])
    personal = personal.rename(columns={"latitude":"lat", "longitude":"lon"})
    personal["clock"] = pd.to_datetime(personal.time, utc=True).dt.tz_localize(None)
    keys = ["clock", "lat", "lon"]
    for frame in (raw, personal):
        frame[["lat", "lon"]] = frame[["lat", "lon"]].round(6)
    known = pd.MultiIndex.from_frame(raw[keys]).isin(pd.MultiIndex.from_frame(personal[keys]))
    raw["provenance"] = np.where(known, "matched_UTC", "unverified")
    raw = raw.loc[known | raw.indoor.eq(0)].copy()
    raw["temp"] = (raw.temperature_f - 32) * (5/9)
    raw["rh"] = raw.humidity_pct
    raw["hour"] = raw.clock.dt.floor("h")
    groups = raw.groupby(["provenance", "hour"])[["temp", "rh"]].median().reset_index()
    env = environmental_table()
    output = []
    for provenance, part in groups.groupby("provenance"):
        for channel in ["temp", "rh"]:
            observed = part[channel]
            diffs = {}
            for zone in ["America/Toronto", "UTC"]:
                hour = part.hour.dt.tz_localize(zone).dt.tz_convert("UTC") - pd.Timedelta(hours=1)
                diffs[zone] = observed - hour.map(env[channel])
            errors = pd.DataFrame(diffs).dropna()
            for day, daily in errors.groupby(part.loc[errors.index, "hour"].dt.date):
                output.append(dict(provenance=provenance, channel=channel, day=day, hours=len(daily),
                                   local_mae=daily["America/Toronto"].abs().mean(),
                                   utc_mae=daily.UTC.abs().mean(),
                                   local_bias=daily["America/Toronto"].mean(), utc_bias=daily.UTC.mean()))
    scores = pd.DataFrame(output, columns=["provenance","channel","day","hours","local_mae","utc_mae","local_bias","utc_bias"])
    scores.to_csv(HERE / "clock_audit_scores.csv", index=False)
    print(raw.groupby("provenance").agg(rows=("clock","size"), labelled_temp=("temp","count"), labelled_rh=("rh","count")))
    if not scores.empty:
        print(scores.groupby(["provenance","channel"]).agg(days=("day","size"), hours=("hours","sum"),
                                                           local_mae=("local_mae","mean"), utc_mae=("utc_mae","mean")))


if __name__ == "__main__":
    run()

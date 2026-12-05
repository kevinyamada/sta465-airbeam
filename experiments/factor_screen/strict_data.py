"""Prepare official course observations without using an outcome to identify a walk."""
import gzip
import hashlib
import io
import subprocess

import numpy as np
import pandas as pd

from discovery_audit import DEV, HERE
from model import xy
from prepare import PERSONAL_HASH, TRAIN_HASH, UPSTREAM

ROOT = HERE.parents[1]
INPUTS = ["time", "lon", "lat", "setting"]
ZONE = "America/Toronto"


def course_payload():
    locations = [ROOT / "data/source", ROOT.parent / "sta465-airbeam/data/source"]
    source = next((path for path in locations if (path / ".git").exists()), None)
    if source is None:
        raise FileNotFoundError("Clone the course repository into data/source to replay the pinned snapshot")
    raw = subprocess.check_output(["git", "-C", str(source), "show", UPSTREAM + ":data/train.csv"])
    if hashlib.sha256(raw).hexdigest() != TRAIN_HASH:
        raise ValueError("Unexpected official training snapshot")
    return raw


def identity_keys(times, longitude, latitude):
    return pd.MultiIndex.from_arrays([times, longitude.round(6), latitude.round(6)])


def load_official(days, *, include_outcomes=True):
    allowed = set(days)
    if not allowed or not allowed.issubset(DEV):
        raise ValueError("Requested dates must belong to the established development split")
    raw = course_payload()
    meta = pd.read_csv(io.BytesIO(raw), usecols=["timestamp", "lon", "lat", "indoor"])
    bundle = gzip.decompress((ROOT / "data/personal.csv.gz").read_bytes())
    if hashlib.sha256(bundle).hexdigest() != PERSONAL_HASH:
        raise ValueError("Unexpected private clock provenance snapshot")
    personal = pd.read_csv(io.BytesIO(bundle), usecols=["time", "longitude", "latitude", "session_id"],
                           dtype={"session_id": str})
    clock = pd.to_datetime(meta.pop("timestamp"))
    utc = pd.to_datetime(personal.time, utc=True)
    course_keys = identity_keys(clock, meta.lon, meta.lat)
    personal_keys = identity_keys(utc.dt.tz_localize(None), personal.longitude, personal.latitude)
    if not personal_keys.is_unique:
        raise ValueError("Cannot identify a personal record unambiguously without its PM")
    match = personal_keys.get_indexer(course_keys)
    known = match >= 0
    if not course_keys[known].is_unique:
        raise ValueError("A personal record matches multiple official rows")
    meta["time"] = clock
    meta.loc[known, "time"] = utc.dt.tz_convert(ZONE).dt.tz_localize(None).to_numpy()[match[known]]
    meta["session"] = pd.Series(pd.NA, index=meta.index, dtype="string")
    meta.loc[known, "session"] = personal.session_id.to_numpy()[match[known]]
    meta["setting"] = meta.pop("indoor").map({0: "Outdoor", 1: "Indoor"}).fillna("Unknown")
    meta.loc[known & meta.setting.eq("Unknown"), "setting"] = "Outdoor"
    meta["date"] = meta.time.dt.strftime("%Y-%m-%d")
    selected = meta.date.isin(allowed).to_numpy()
    rows = meta.loc[selected].copy()
    rows.index.name = "course_row"
    if set(rows.date) != allowed:
        raise ValueError("Missing requested development dates")
    if not include_outcomes:
        return rows
    # Read responses only for selected development rows, after identity and eligibility are fixed.
    skip = np.flatnonzero(~selected) + 1  # CSV line 0 is the header
    outcome = pd.read_csv(io.BytesIO(raw), usecols=["pm2_5"], skiprows=skip)
    if len(outcome) != len(rows):
        raise ValueError("The metadata and selected outcome rows do not align")
    rows["pm"] = outcome.pm2_5.to_numpy()
    if not np.isfinite(rows.pm).all() or rows.pm.lt(0).any():
        raise ValueError("Invalid official development response")
    return rows


def station_inputs(inputs, station):
    if list(inputs.columns) != INPUTS:
        raise ValueError(f"Pass only the instructor fields in this order: {INPUTS}")
    times = inputs.time.dt.tz_localize(ZONE, ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC")
    completed = times.dt.floor("h") - pd.Timedelta(hours=1)
    available = times.notna()
    assert (completed[available] + pd.Timedelta(hours=1) <= times[available]).all()
    cache = station.copy()
    cache.index = cache.index.tz_localize(ZONE, ambiguous="NaT", nonexistent="NaT").tz_convert("UTC")
    cache = cache.loc[cache.index.notna()]
    if not cache.index.is_unique:
        raise ValueError("Duplicate independent station hours")
    return inputs.assign(background=completed.map(cache))


def cells(rows, station):
    # Every grouping key is local to one minute. Grid origin and cell width are fixed.
    x, y = xy(rows.lon, rows.lat)
    points = rows.assign(minute=rows.time.dt.floor("min"), gx=np.floor(x/50).astype(int),
                         gy=np.floor(y/50).astype(int), square=rows.pm**2)
    grouped = points.groupby(["minute", "gx", "gy", "setting"], as_index=False).agg(
        lon=("lon", "mean"), lat=("lat", "mean"), pm=("pm", "mean"), n=("pm", "size"), sumsq=("square", "sum"))
    grouped = grouped.rename(columns={"minute": "time"})
    grouped["date"] = grouped.time.dt.strftime("%Y-%m-%d")
    grouped["background"] = station_inputs(grouped[INPUTS], station).background
    assert grouped.n.sum() == len(rows)
    return grouped

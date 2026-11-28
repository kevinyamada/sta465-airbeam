"""Spatial coordinates, Toronto clock handling and portable ridge predictors."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "data/work"
REF = ROOT / "data/reference"
RES = ROOT / "results"
MODELS = ROOT / "models"
LAT0, LON0 = 43.664, -79.395
MY, MX = 111132., 111320. * np.cos(np.radians(LAT0))
# Fixed sites cover the class and personal study area, independent of any responses.
CENTRES = np.array([(x,y) for x in range(-900,1101,300) for y in range(-900,901,300)])
SPECS = {
    "mean": (False, False, False),
    "clock_setting": (True, False, False),
    "spatial": (True, True, False),
    "station_context": (True, False, True),
    "station_spatial": (True, True, True),
}


def xy(lon, lat):
    return (np.asarray(lon)-LON0)*MX, (np.asarray(lat)-LAT0)*MY


def lonlat(x, y):
    return np.asarray(x)/MX+LON0, np.asarray(y)/MY+LAT0


def read_station(path=None):
    s = pd.read_csv(path or REF/"station31130.csv", parse_dates=["hour_local"]).set_index("hour_local").pm25_station
    if not s.index.is_unique or (s.dropna() < 0).any():
        raise ValueError("Invalid station cache")
    return s


def add_station(df, series):
    df = df.copy()
    hour = pd.to_datetime(df["time"]).dt.floor("h")
    df["background"] = (hour - pd.Timedelta(hours=1)).map(series)
    df["same_hour"] = hour.map(series)
    df["next_hour"] = (hour + pd.Timedelta(hours=1)).map(series)
    return df


def features(d, spec, fill):
    use_clock, use_space, use_bg = SPECS[spec]
    columns = [np.ones(len(d))]
    inside = (d.setting == "Indoor").to_numpy(dtype=float)
    outside = (d.setting == "Outdoor").to_numpy(dtype=float)
    if use_clock:
        hr = (d.time.dt.hour + d.time.dt.minute/60 + d.time.dt.second/3600).to_numpy()
        phase = hr*(2*np.pi/24)
        columns.extend([np.sin(phase),np.cos(phase),np.sin(2*phase),np.cos(2*phase),
                        (d.time.dt.dayofweek >= 5).astype(float),inside,outside])
    if use_space:
        x,y = xy(d.lon,d.lat)
        dist2 = (x[:,None]-CENTRES[:,0])**2 + (y[:,None]-CENTRES[:,1])**2
        columns.extend(np.exp(-dist2/(2*280.**2)).T)
    if use_bg:
        b = (d.background.fillna(fill).to_numpy()-fill)/5
        columns.extend([b,b*inside,b*outside,d.background.isna().astype(float)])
    return np.column_stack(columns)


def fit(d, spec, penalty=15.):
    available = d.background.dropna()
    fill = float(available.median()) if len(available) else 0.
    X = features(d,spec,fill)
    # The separate intercept is not penalized. Initial ones column makes the mean model legal.
    m = Ridge(alpha=penalty,solver="cholesky").fit(X,d.pm)
    return dict(spec=spec, alpha=penalty, background_fill=fill,
                intercept=float(m.intercept_), weights=m.coef_.tolist())


def predict(model, d):
    X = features(d,model["spec"],model["background_fill"])
    return np.maximum(0,model["intercept"]+X@model["weights"])


def predict_pair(bundle, d):
    use = d.background.notna().to_numpy() if bundle["primary"]["spec"]=="station_spatial" else np.zeros(len(d),bool)
    out = predict(bundle["fallback"],d)
    if use.any():
        out[use] = predict(bundle["primary"],d.loc[use])
    return out, use


def save_json(path, obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf-8")

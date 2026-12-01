"""Cache the hourly predictors available from Toronto City Centre Airport."""
import io
import json
import os
import sys
from importlib import metadata
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(ROOT/"src"))
from sources import connection
URL = "https://climate.weather.gc.ca/climate_data/bulk_data_e.html"
STATION = 48549
CACHE = HERE/"weather_hours.csv"
COLUMNS = {"Temp (\u00b0C)":"temp","Rel Hum (%)":"rh","Wind Spd (km/h)":"wind",
           "Wind Dir (10s deg)":"direction","Dew Point Temp (\u00b0C)":"dew",
           "Stn Press (kPa)":"pressure","Precip. Amount (mm)":"rain"}


def fetch(start,end):
    start,end = pd.Timestamp(start).normalize(),pd.Timestamp(end).normalize()
    # The UTC date can differ by a day from fixed UTC-5 near a month boundary.
    periods = pd.period_range(start-pd.Timedelta(days=1),end+pd.Timedelta(days=1),freq="M")
    client = connection()
    pieces = []
    for period in periods:
        args = dict(format="csv",stationID=STATION,Year=period.year,Month=period.month,Day=1,timeframe=1,
                    time="LST",submit="Download Data")
        r = client.get(URL,params=args,timeout=30)
        r.raise_for_status()
        raw = pd.read_csv(io.BytesIO(r.content),encoding="utf-8-sig")
        if raw["Station Name"].nunique()!=1 or "TORONTO CITY CENTRE" not in raw["Station Name"].iloc[0].upper():
            raise ValueError("Unexpected weather station")
        clock = pd.to_datetime(raw["Date/Time (LST)"]).dt.tz_localize("Etc/GMT+5").dt.tz_convert("UTC")
        data = pd.DataFrame(index=pd.DatetimeIndex(clock,name="hour_utc"))
        for col,name in COLUMNS.items():
            data[name] = pd.to_numeric(raw[col],errors="coerce").to_numpy() if col in raw else float("nan")
        local = data.index.tz_convert("America/Toronto").tz_localize(None)
        pieces.append(data[(local>=start)&(local < end+pd.Timedelta(days=1))])
    table = pd.concat(pieces).sort_index()
    if not table.index.is_unique or table[["temp","rh","wind"]].count().min()==0:
        raise ValueError("Empty or duplicate weather data")
    return table


def run():
    if not CACHE.exists():
        frame = fetch("2026-09-25","2026-11-27")
        temp = CACHE.with_suffix(".tmp")
        frame.to_csv(temp);temp.replace(CACHE)
    data = pd.read_csv(CACHE)
    packages = {}
    for name in ("numpy","scipy","pandas","scikit-learn","xgboost","lightgbm","catboost","joblib","psutil"):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    print(json.dumps({"logical_cpus":os.cpu_count(),"packages":packages,"hours":len(data),
                      "valid":data.count().to_dict()},indent=2),flush=True)


if __name__=="__main__":
    run()

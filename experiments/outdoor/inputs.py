"""Fetch independent outdoor environmental predictors for the original development period."""
import io
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from sources import connection, fetch_hours

REFERENCE = HERE / "reference"
START, END = date(2026, 9, 27), date(2026, 11, 8)
STATIONS = {33003: "Toronto East", 34021: "Toronto North", 35125: "Toronto West"}
WEATHER_URL = "https://climate.weather.gc.ca/climate_data/bulk_data_e.html"
WEATHER_STATION = 48549


def regional_station(item):
    number, name = item
    path = REFERENCE / f"pm25_{number}.csv"
    if not path.exists():
        temp = path.with_suffix(".tmp")
        fetch_hours(START, END, temp, station_id=number, station_name=name)
        temp.replace(path)
    frame = pd.read_csv(path)
    return {"source": name, "station": number, "clock_labels": len(frame),
            "observed_hours": int(frame.pm25_station.notna().sum())}


def weather():
    path = REFERENCE / "weather.csv"
    if not path.exists():
        s = connection()
        frames = []
        for month in (9,10,11):
            params = dict(format="csv", stationID=WEATHER_STATION, Year=2026, Month=month,
                          Day=1, time= "LST", timeframe=1, submit="Download Data")
            r = s.get(WEATHER_URL, params=params, timeout=30)
            r.raise_for_status()
            raw = pd.read_csv(io.BytesIO(r.content),encoding="utf-8-sig")
            names = raw["Station Name"].dropna().unique()
            if len(names)!=1 or "TORONTO CITY CENTRE" not in names[0].upper():
                raise ValueError(f"Unexpected station metadata: {names!r}")
            # ECCC bulk CSV spells out LST in the header. Standard time is always UTC-5 here.
            clock = pd.to_datetime(raw["Date/Time (LST)"],errors="raise")
            local = clock.dt.tz_localize("Etc/GMT+5").dt.tz_convert("America/Toronto")
            frame = pd.DataFrame({"hour_utc":local.dt.tz_convert("UTC"),
                "temp_c":pd.to_numeric(raw["Temp (°C)"],errors="coerce"),
                "rh_pct":pd.to_numeric(raw["Rel Hum (%)"],errors="coerce"),
                "wind_kmh":pd.to_numeric(raw["Wind Spd (km/h)"],errors="coerce")})
            frames.append(frame[local.dt.date.between(START, END)])
        result = pd.concat(frames).sort_values("hour_utc")
        if not result.hour_utc.is_unique or result[["temp_c","rh_pct","wind_kmh"]].count().min()==0:
            raise ValueError("Incomplete ECCC source")
        if not result.rh_pct.dropna().between(0,100).all() or (result.wind_kmh.dropna()<0).any():
            raise ValueError("Unphysical ECCC predictor")
        temp = path.with_suffix(".tmp")
        result.to_csv(temp,index=False)
        temp.replace(path)
    t = pd.read_csv(path)
    return {"source":"Toronto City Centre weather", "station":WEATHER_STATION, "clock_labels":len(t),
            "available":t[["temp_c","rh_pct","wind_kmh"]].count().astype(int).to_dict()}


def run():
    REFERENCE.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        result = list(pool.map(regional_station,STATIONS.items()))
    result.append(weather())
    print(json.dumps(result,indent=2),flush=True)
    return result


if __name__=="__main__":
    run()

"""Score instructor-supplied rows in their original order. No PM observations are required."""
import argparse
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd
from model import MODELS, REF, add_station, read_station, predict_pair


def key(s):
    return re.sub(r"[^a-z0-9]","",s.lower())


def find(names,options):
    return next((names[x] for x in options if x in names),None)


def target_columns(columns):
    names={key(v):v for v in columns}
    lat=find(names,["lat","latitude"]);lon=find(names,["lon","longitude","lng","long"])
    clock=find(names,["timestamp","datetime","datetimelocal","timelocal","timeutc","time"])
    date=find(names,["date","localdate"])
    setting=find(names,["indoor","indoors","indooroutdoor","indoorsoutdoors","setting","environment"])
    return lat, lon, clock, date, setting


def parse_rows(raw, timezone="America/Toronto"):
    lat, lon, clock, date, setting = target_columns(raw.columns)
    if not (clock and lat and lon):
        raise ValueError("Need a timestamp or date/time, latitude and longitude. Found "+str(list(raw.columns)))
    values=raw[clock].astype(str)
    if date and key(clock)=="time" and values.str.match(r"^\d{1,2}:").all():
        values=raw[date].astype(str)+" "+values
    def when(v):
        if not str(v).strip() or not re.search(r"\d{4}",str(v)):
            raise ValueError(f"Expected an explicit year/date in timestamp {v!r}")
        t=pd.Timestamp(v)
        if t.tzinfo is None: t=t.tz_localize("UTC" if key(clock)=="timeutc" else timezone,ambiguous="raise",nonexistent="raise")
        return t.tz_convert("America/Toronto").tz_localize(None)
    t=values.map(when)
    if t.isna().any():
        raise ValueError("Missing timestamp")
    d=pd.DataFrame(dict(time=t,lat=pd.to_numeric(raw[lat],errors="raise"),lon=pd.to_numeric(raw[lon],errors="raise")))
    if not d.lat.between(-90,90).all() or not d.lon.between(-180,180).all():
        raise ValueError("Invalid latitude or longitude")
    labels={"1":"Indoor","1.0":"Indoor","true":"Indoor","yes":"Indoor","indoor":"Indoor","indoors":"Indoor","inside":"Indoor",
            "0":"Outdoor","0.0":"Outdoor","false":"Outdoor","no":"Outdoor","outdoor":"Outdoor","outdoors":"Outdoor","outside":"Outdoor",
            "":"Unknown","unknown":"Unknown","na":"Unknown","n/a":"Unknown","nan":"Unknown","unlabelled":"Unknown"}
    fields=raw[setting].str.strip().str.lower() if setting else pd.Series("",index=raw.index)
    d["setting"]=fields.map(labels)
    if d.setting.isna().any():
        raise ValueError("Unrecognized setting(s): "+str(fields[d.setting.isna()].unique().tolist()))
    return d


def station_for_targets(times, station_path=None, refresh=False):
    station=read_station(station_path)
    if refresh:
        from sources import fetch_hours
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/"station.csv"
            fetch_hours((times.min()-pd.Timedelta(days=1)).date(),times.max().date(),path)
            station=read_station(path).combine_first(station)
    return station


def score(input_path, output_path, model="campus", timezone="America/Toronto", refresh=False, station_path=None, column=None, prediction_fn=predict_pair):
    if input_path.resolve()==output_path.resolve():
        raise ValueError("Choose an output path separate from the instructor's file")
    raw=pd.read_csv(input_path,dtype=str,keep_default_na=False,encoding="utf-8-sig")
    if raw.empty: raise ValueError("No target rows")
    d=parse_rows(raw,timezone)
    station=station_for_targets(d.time, station_path, refresh)
    d=add_station(d,station)
    bundle=json.loads((MODELS/f"{model}.json").read_text(encoding="utf-8"))
    values,used=prediction_fn(bundle,d)
    if len(values)!=len(raw) or not np.isfinite(values).all() or (values<0).any():
        raise RuntimeError("Invalid prediction vector")
    empty_targets=[c for c in raw if key(c) in ("pm25","pm25prediction","predictedpm25","prediction") and raw[c].str.strip().eq("").all()]
    col=column or (empty_targets[0] if len(empty_targets)==1 else "pm2_5_prediction")
    if col in raw and not raw[col].str.strip().eq("").all():
        raise ValueError("Refusing to replace an existing populated column: "+col)
    raw[col]=np.round(values,6);output_path.parent.mkdir(parents=True,exist_ok=True)
    temp=output_path.with_suffix(output_path.suffix+".tmp")
    raw.to_csv(temp,index=False);temp.replace(output_path)
    a,b,c,f=bundle["extent"]
    outside=(~(d.lon.between(a,c)&d.lat.between(b,f))).sum()
    print(f"{len(raw)} predictions in {output_path}; {int(used.sum())} used station data; {int(outside)} outside training bounds.")
    return raw


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input",type=Path);ap.add_argument("output",type=Path)
    ap.add_argument("--model",choices=["campus","personal"],default="campus")
    ap.add_argument("--timezone",default="America/Toronto",help="Zone of offset-free target timestamps")
    ap.add_argument("--refresh-station",action="store_true",help="Look up historical public hours for the target dates")
    ap.add_argument("--station",type=Path,help="Override the supplied local hourly station cache")
    ap.add_argument("--column",help="Required name for the prediction column, if specified by the instructor")
    a=ap.parse_args()
    score(a.input,a.output,a.model,a.timezone,a.refresh_station,a.station,a.column)

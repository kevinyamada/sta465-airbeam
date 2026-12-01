"""Construct prediction-time features using reported setting, maps and earlier public hours."""
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import shapely

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for folder in (ROOT/"src",ROOT/"experiments/outdoor"):
    sys.path.insert(0,str(folder))
from candidate import history
from diagnostics import roads
from model import CENTRES, read_station, xy
from prepare import footprint_classifier
from weather_source import CACHE

CLOCK = ["sin1","cos1","sin2","cos2","weekend","indoor","outdoor"]
MAP = ["x","y","road","in_footprint","near_edge"]
PM = ["dt1","region1","city1","dt_gap","dt_missing","region_missing"]
LAGS = ["city3","city6","city12","city24","region3","dt3","pm_trend","pm_range",
        "pm_variation","east_west","north_south","station_count"]
WEATHER = ["temp","rh","wind","dew","pressure","rain","wind_e","wind_n"]
WEATHER_LAGS = ["temp6","temp_change","rh6","wind6","pressure_change","rain6","dew_depression",
                "humid_pm","calm_pm"]
INTER = ["out_bg","in_bg","out_trend","out_road","in_footprint_known"]


def utc_hours(s):
    s = s.copy()
    s.index = s.index.tz_localize("America/Toronto",ambiguous="NaT",nonexistent="NaT").tz_convert("UTC")
    return s.loc[~s.index.isna()]


def environmental_table(stations=None,weather=None):
    if stations is None:
        stations = pd.concat([read_station().rename("downtown"),history().rename(columns={
            33003:"east",34021:"north",35125:"west"})],axis=1)
    s = utc_hours(stations)
    if weather is None:
        weather = pd.read_csv(CACHE,index_col="hour_utc",parse_dates=True)
    times = pd.date_range(min(s.index.min(),weather.index.min()),max(s.index.max(),weather.index.max()),freq="h")
    s,w = s.reindex(times),weather.reindex(times)
    regional = s[["east","north","west"]]
    region = regional.median(axis=1).where(regional.count(axis=1)>=2)
    dt = s.downtown
    city = (.65*dt+.35*region).fillna(dt).fillna(region)
    c3,c6,c12,c24 = [city.rolling(h,min_periods=max(1,h//3)).mean() for h in (3,6,12,24)]
    table = pd.DataFrame(dict(dt1=dt,region1=region,city1=city,dt_gap=dt-region,
            dt_missing=dt.isna().astype(float),region_missing=region.isna().astype(float),
            city3=c3,city6=c6,city12=c12,city24=c24,
            region3=region.rolling(3,min_periods=1).mean(),dt3=dt.rolling(3,min_periods=1).mean(),
            pm_trend=city-c6,pm_range=regional.max(axis=1)-regional.min(axis=1),
            pm_variation=city.rolling(6,min_periods=2).std(),east_west=s.east-s.west,
            north_south=s.north-dt,station_count=s.count(axis=1)),index=times)
    for key in ["temp","rh","wind","dew","pressure","rain"]:
        table[key]=w[key]
    angle = np.deg2rad(w.direction*10.)
    table["wind_e"],table["wind_n"]=w.wind*np.sin(angle),w.wind*np.cos(angle)
    table["temp6"]=w.temp.rolling(6,min_periods=3).mean()
    table["temp_change"]=w.temp-w.temp.shift(6)
    table["rh6"]=w.rh.rolling(6,min_periods=3).mean()
    table["wind6"]=w.wind.rolling(6,min_periods=3).mean()
    table["pressure_change"]=w.pressure-w.pressure.shift(6)
    table["rain6"]=w.rain.rolling(6,min_periods=3).sum()
    table["dew_depression"]=w.temp-w.dew
    table["humid_pm"]=(w.rh-60.)*city/100.
    table["calm_pm"]=city/(1+w.wind.clip(lower=0)/10.)
    return table


@lru_cache(maxsize=1)
def geometry():
    geom,_,kind = roads()
    return shapely.STRtree(geom[np.isin(kind,["Major Arterial","Minor Arterial"])]),footprint_classifier()


def make_features(rows,env=None):
    rows=rows.reset_index(drop=True)
    t=pd.to_datetime(rows.time)
    hour=(t.dt.hour+t.dt.minute/60+t.dt.second/3600)*2*np.pi/24
    indoor=rows.setting.eq("Indoor").to_numpy(dtype=float)
    outdoor=rows.setting.eq("Outdoor").to_numpy(dtype=float)
    x,y=xy(rows.lon,rows.lat)
    tree,footprint=geometry()
    indices,dist=tree.query_nearest(shapely.points(x,y),return_distance=True,all_matches=False)
    if not np.array_equal(indices[0],np.arange(len(x))):
        raise ValueError("Missing mapped coordinates")
    fp=footprint(rows.lon,rows.lat)
    spatial={"x":x/500.,"y":y/500.,"road":np.exp(-dist/75.),
             "in_footprint":(fp=="Inside outline").astype(float),"near_edge":(fp=="Near edge").astype(float)}
    feats=dict(sin1=np.sin(hour),cos1=np.cos(hour),sin2=np.sin(2*hour),cos2=np.cos(2*hour),
               weekend=(t.dt.dayofweek>=5).astype(float),indoor=indoor,outdoor=outdoor,**spatial)
    distance=(x[:,None]-CENTRES[:,0])**2+(y[:,None]-CENTRES[:,1])**2
    for scale in (140,300,600):
        values=np.exp(-distance/(2*scale**2))
        feats.update({f"rb{scale}_{i}":values[:,i] for i in range(values.shape[1])})
    base=pd.DataFrame(feats)
    if env is None:
        env=environmental_table()
    # Airport records are fixed-standard-time converted to UTC. Public PM tables are Toronto civil time.
    # All predictors through this instant are strictly earlier than the target clock hour.
    prev=t.dt.floor("h").dt.tz_localize("America/Toronto",ambiguous="NaT",nonexistent="NaT").dt.tz_convert("UTC")-pd.Timedelta(hours=1)
    joined=env.reindex(pd.DatetimeIndex(prev)).reset_index(drop=True)
    f=pd.concat([base,joined],axis=1)
    f["out_bg"]=outdoor*f.city1
    f["in_bg"]=indoor*f.city1
    f["out_trend"]=outdoor*f.pm_trend
    f["out_road"]=outdoor*f.road
    f["in_footprint_known"]=indoor*f.in_footprint
    return f


def columns(profile,scale=0):
    sets={
        "minimal":CLOCK+["dt1","region1","city3","dt_missing","out_bg","in_bg"],
        "spatial":CLOCK+MAP+PM+INTER,
        "history":CLOCK+MAP+PM+LAGS+INTER,
        "weather":CLOCK+MAP+PM+LAGS+WEATHER+WEATHER_LAGS+INTER,
        "temp":CLOCK+MAP+PM+["city3","city6","city24","pm_trend","temp","rh","wind","temp_change",
                            "dew_depression","humid_pm","calm_pm"]+INTER,
        "nearest":["x","y","sin1","cos1","indoor","outdoor","city3","city12"],
    }
    selected=list(sets[profile])
    if scale:
        selected.extend(f"rb{scale}_{i}" for i in range(len(CENTRES)))
    return selected


def anchors(f,name):
    if name=="absolute":
        return np.zeros(len(f))
    if name=="downtown":
        a=f.dt1.fillna(f.region1)
    elif name=="smoothed":
        a=(.5*f.city1+.3*f.city3+.2*f.city12).fillna(f.city1).fillna(f.city3)
    elif name=="setting":
        slow=(.3*f.city3+.7*f.city12).fillna(f.city3)
        a=f.city1.where(f.indoor<.5,slow).fillna(f.city1)
    else:
        a=f.city1
    return a.fillna(f.city24).fillna(5.).to_numpy(dtype=float)

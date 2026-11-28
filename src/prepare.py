"""Join known recordings, retain missing values and define the campus study footprint."""
import gzip
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from scipy.spatial import ConvexHull
from shapely.geometry import shape

from model import ROOT, REF, RES, WORK, add_station, read_station, save_json, xy

UPSTREAM = "34e94bccb4e63eb50567c7e613aaac7b532b0e11"
TRAIN_HASH = "dac49968d0b7fc6540d8f6a919adb27dfe78b541197bb1a6343f3a5de68cfe27"
PERSONAL_HASH = "0ac1dd1d4f1523c846e8365da5b58278dcd4649867e1ee3862fd37c16a844c15"
NAME = "PM25_kevinyamada_20261005_20261010.csv"


def sources():
    import io
    upstream = ROOT/"data/source"
    if not (upstream/".git").exists():
        subprocess.run(["git","clone","--no-checkout","https://github.com/yovnajunglee/AirBeam-Fall2026.git",str(upstream)],check=True)
    raw = subprocess.check_output(["git","-C",str(upstream),"show",f"{UPSTREAM}:data/train.csv"])
    if hashlib.sha256(raw).hexdigest() != TRAIN_HASH:
        raise ValueError("Training data failed the pinned SHA-256 check.")
    private, bundle = ROOT/"data/private"/NAME, ROOT/"data/personal.csv.gz"
    personal = private.read_bytes() if private.is_file() else gzip.decompress(bundle.read_bytes())
    if hashlib.sha256(personal).hexdigest() != PERSONAL_HASH:
        raise ValueError("Unexpected personal export. Verify its identity before changing the pin.")
    if not bundle.exists():
        bundle.write_bytes(gzip.compress(personal,mtime=0))
    return pd.read_csv(io.BytesIO(raw)), pd.read_csv(io.BytesIO(personal),dtype={"session_id":str})


def layer(name):
    with gzip.open(REF/f"{name}.geojson.gz","rt",encoding="utf-8") as f:
        return json.load(f)["features"]


def footprint_classifier():
    poly = [shapely.transform(shape(item["geometry"]),xy,interleaved=False) for item in layer("buildings") if item["geometry"]]
    union = shapely.union_all([shapely.make_valid(g) for g in poly])
    shapely.prepare(union)
    edges = shapely.STRtree(shapely.get_parts(union.boundary))
    def classify(lon, lat):
        x,y = xy(lon,lat)
        pts = shapely.points(x,y)
        _,dist = edges.query_nearest(pts,all_matches=False,return_distance=True)
        if len(dist) != len(x):
            raise ValueError("Incomplete footprint distances")
        inside = shapely.contains_xy(union,x,y)
        return np.where(dist<10,"Near edge",np.where(inside,"Inside outline","Outside outline"))
    return classify


def field_notes(p):
    p["setting"] = "Unknown"
    p["indoor_setting"] = "Unrecorded"
    p["activity_note"] = ""
    p["sampling_purpose"] = "Usual walk to class or a meeting (participant report)"
    path = ROOT/"data/private/field_notes.csv"
    if not path.exists():
        return p
    notes = pd.read_csv(path,dtype=str).fillna("")
    used = np.zeros(len(p),bool)
    for r in notes.itertuples(index=False):
        start,end = pd.Timestamp(r.start_local),pd.Timestamp(r.end_local)
        if end < start or r.setting not in ("Indoor","Outdoor","Unknown"):
            raise ValueError(f"Invalid field note for {r.session_id}")
        mask = (p.session_id==r.session_id)&p.time.between(start,end)
        if not mask.any() or (used & mask.to_numpy()).any():
            raise ValueError(f"Missing or overlapping field-note interval in {r.session_id}")
        used |= mask.to_numpy()
        p.loc[mask,["setting","indoor_setting","activity_note","sampling_purpose"]] = [
            r.setting,r.indoor_setting or "Unrecorded",r.activity_note,r.sampling_purpose or "Usual walk to class or a meeting (participant report)"]
    return p


def bins(d, personal=False):
    d = d.copy()
    x,y = xy(d.lon,d.lat)
    d["gx"],d["gy"] = np.floor(x/50).astype(int),np.floor(y/50).astype(int)
    d["minute"] = d.time.dt.floor("min")
    keys = (["session_id"] if personal else []) + ["minute","gx","gy","setting"]
    g = d.groupby(keys,as_index=False).agg(pm=("pm","mean"),lon=("lon","mean"),lat=("lat","mean"),n=("pm","size"),
                                           sumsq=("pm",lambda v:np.square(v).sum()))
    g = g.rename(columns={"minute":"time"})
    g["date"] = g.time.dt.strftime("%Y-%m-%d")
    return add_station(g,read_station())


def prepare():
    WORK.mkdir(parents=True,exist_ok=True)
    RES.mkdir(parents=True,exist_ok=True)
    a,p = sources()
    audit = {"class_rows":len(a),"class_dates":int(a.date.nunique()),"class_missing":a[["pm1","pm2_5","pm10","temperature_f","humidity_pct","indoor","lon","lat","timestamp"]].isna().sum().astype(int).to_dict(),
             "class_indoor":int(a.indoor.eq(1).sum()),"class_outdoor":int(a.indoor.eq(0).sum()),
             "source_commit":UPSTREAM,"class_sha256":TRAIN_HASH,"personal_sha256":PERSONAL_HASH}
    a = a.rename(columns={"pm2_5":"pm"})
    a["source_time"] = pd.to_datetime(a.timestamp)
    p = p.rename(columns={"latitude":"lat","longitude":"lon","pm25":"pm","time":"original_utc"})
    utc = pd.to_datetime(p.original_utc,utc=True)
    p["time"] = utc.dt.tz_convert("America/Toronto").dt.tz_localize(None)
    p["source_time"] = utc.dt.tz_localize(None)
    p = field_notes(p)
    for d in [a,p]:
        if d[["lat","lon","pm"]].isna().any().any() or (d.pm<0).any():
            raise ValueError("Missing coordinates or invalid PM2.5 in the supplied snapshot")
        d["lat_key"],d["lon_key"] = d.lat.round(6),d.lon.round(6)
    keys=["source_time","lat_key","lon_key","pm"]
    if a.duplicated(keys).any() or p.duplicated(keys).any():
        raise ValueError("Ambiguous recording identity")
    idx = pd.MultiIndex.from_frame(a[keys]).get_indexer(pd.MultiIndex.from_frame(p[keys]))
    matched = idx>=0
    a["time"]=a.source_time
    a["setting"]=a.indoor.map({0:"Outdoor",1:"Indoor"}).fillna("Unknown")
    a["known_utc"]=False
    a.loc[idx[matched],"time"]=p.loc[matched,"time"].to_numpy()
    a.loc[idx[matched],"known_utc"]=True
    class_setting = a.loc[idx[matched],"setting"].to_numpy()
    # The participant confirmed all his on-campus sampling was outdoors.
    # Exact class matches identify the course's included campus observations.
    # Unmatched off-footprint portions have no verified setting.
    p["setting_source"] = np.where(p.setting.ne("Unknown"),"Timed field note","Unrecorded")
    on_campus = matched & p.setting.eq("Unknown").to_numpy()
    p.loc[on_campus,"setting"] = "Outdoor"
    p.loc[on_campus,"setting_source"] = "Participant report + exact campus-class match"
    p.loc[p.setting.eq("Outdoor"),"indoor_setting"] = "Not applicable (outdoors)"
    fallback = p.loc[matched,"setting"].eq("Unknown").to_numpy()
    p.loc[p.index[matched],"setting"] = np.where(fallback,class_setting,p.loc[matched,"setting"])
    a.loc[idx[matched],"setting"] = p.loc[matched,"setting"].to_numpy()
    p["class_match"] = matched
    p["known_utc"] = True
    hull = ConvexHull(np.column_stack(xy(a.lon,a.lat)))
    hxy = np.column_stack(xy(a.lon,a.lat))[hull.vertices]
    in_hull = shapely.intersects_xy(shapely.Polygon(hxy).buffer(.01),*xy(p.lon,p.lat))
    extra = ~matched & in_hull
    cols = ["time","lon","lat","pm","setting","known_utc"]
    campus = pd.concat([a[cols],p.loc[extra,cols]],ignore_index=True)
    audit.update(personal_rows=len(p),matched=int(matched.sum()),matched_with_class_label=int((class_setting!="Unknown").sum()),
                 added=int(extra.sum()),outside=int((~matched & ~in_hull).sum()),campus_rows=len(campus),
                 exact_class_duplicate=int(a.duplicated(["source_time","lat","lon","pm"]).sum()),
                 known_personal=int((p.setting!="Unknown").sum()))
    p = add_station(p,read_station()).sort_values(["time","session_id"])
    p["date"] = p.time.dt.strftime("%Y-%m-%d")
    cbin = bins(campus)
    pbin = bins(p,True)
    proxy=footprint_classifier()
    p["footprint_proxy"]=proxy(p.lon,p.lat)
    cbin["footprint_proxy"]=proxy(cbin.lon,cbin.lat)
    labelled=cbin[cbin.setting!="Unknown"]
    proxy_stats=pd.crosstab(labelled.setting,labelled.footprint_proxy).reindex(
        index=["Indoor","Outdoor"],columns=["Inside outline","Near edge","Outside outline"],fill_value=0)
    proxy_stats.to_csv(RES/"footprint_check.csv")
    audit.update(campus_bins=len(cbin),personal_bins=len(pbin),extent=[float(x) for x in [campus.lon.min(),campus.lat.min(),campus.lon.max(),campus.lat.max()]])
    save_json(RES/"data_audit.json",audit)
    p[["session_id","original_title","original_utc","time","lon","lat","pm","setting","setting_source","indoor_setting","activity_note","sampling_purpose","footprint_proxy","class_match","same_hour","background","next_hour"]].to_csv(
        RES/"personal_observations.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    cbin.to_pickle(WORK/"campus_bins.pkl");pbin.to_pickle(WORK/"personal_bins.pkl")
    campus.to_pickle(WORK/"campus_raw.pkl")
    p.to_pickle(WORK/"personal.pkl")
    print(json.dumps(audit),flush=True)
    return p,cbin,pbin

if __name__=="__main__":
    prepare()

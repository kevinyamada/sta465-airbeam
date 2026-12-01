"""Audit clock evidence and test historical intersection counts at their recorded peak hours."""
import io,json,re,subprocess
import numpy as np
import pandas as pd
from study import HERE,ROOT,BASE,DEV,BLOCKS,load_rows,xy,cdist,features,fit,predict_pair,Ridge,requests
from pathlib import Path

def run():
    source=ROOT.parent/"sta465-airbeam/data/source"
    revision="34e94bccb4e63eb50567c7e613aaac7b532b0e11"
    raw=pd.read_csv(io.BytesIO(subprocess.check_output(["git","-C",str(source),"show",revision+":data/train.csv"])),dtype=str)
    dates=pd.to_datetime(raw.date,errors="coerce").dt.strftime("%Y-%m-%d")
    ts=raw.loc[dates.isin(DEV),"timestamp"].dropna()
    audit={"development_timestamps":len(ts),"explicit_offset_or_Z":int(ts.str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$",case=False).sum()),
           "course_file_fields":list(raw.columns)}
    print(audit,flush=True)
    cache=HERE/"dated_peaks.csv"
    if not cache.exists():
        request=requests.get(BASE+"package_show",params={"id":"traffic-volumes-at-intersections-for-all-modes"},timeout=30)
        request.raise_for_status()
        url=next(i["url"] for i in request.json()["result"]["resources"] if i["id"]=="b7ff9375-e215-408f-80a5-ec9e55246e19")
        cols=["centreline_id","latitude","longitude","count_date","am_peak_start","pm_peak_start","am_peak_vehicle","pm_peak_vehicle"]
        t=pd.read_csv(url,usecols=cols,low_memory=False)
        t=t[t.latitude.between(43.647,43.680)&t.longitude.between(-79.417,-79.376)].dropna().copy()
        t=t[t.count_date.astype(str).between("2020-01-01","2026-11-08")].sort_values("count_date")
        t.to_csv(cache,index=False)
    t=pd.read_csv(cache)
    d=load_rows(DEV)
    audit["same_day_counts_in_map_window"]=int(t.count_date.isin(DEV).sum())
    audit["days_with_same_day_counts"]=sorted(t.loc[t.count_date.isin(DEV),"count_date"].unique().tolist())
    # Same-hour count windows are not known until their end. Use only completed windows for a coverage check.
    m=[]
    for day,g in d[d.setting=="Outdoor"].groupby("date"):
        for _,s in t[t.count_date==day].iterrows():
            x,y=xy(g.lon,g.lat);sx,sy=xy(s.longitude,s.latitude)
            near=np.hypot(x-sx,y-sy)<=150
            for k in ("am","pm"):
                end=pd.Timestamp(s[k+"_peak_start"])+pd.Timedelta(hours=1)
                eligible=near & g.time.between(end,end+pd.Timedelta(hours=1))
                m.extend(g.index[eligible])
    audit["outdoor_cells_near_recent_completed_count"]=len(set(m))
    (HERE/"timing_audit.json").write_text(json.dumps(audit,indent=2))
    t=t[t.count_date<min(DEV)].drop_duplicates("centreline_id",keep="last").copy()
    def minutes(s):
        p=pd.to_datetime(s)
        return (p.dt.hour+p.dt.minute/60+.5).to_numpy()
    v=np.column_stack(xy(t.longitude,t.latitude))
    pts=np.column_stack(xy(d.lon,d.lat))
    h=(d.time.dt.hour+d.time.dt.minute/60).to_numpy()
    feat=[]
    for ix in np.array_split(np.arange(len(d)),60):
        kernel=np.exp(-cdist(pts[ix],v)/80.)
        dynamic=0
        for k in ("am","pm"):
            bump=np.exp(-.5*((h[ix,None]-minutes(t[k+"_peak_start"]))/1.25)**2)
            dynamic+=np.sum(kernel*bump*t[k+"_peak_vehicle"].to_numpy()/1000,axis=1)
        feat.extend(np.log1p(dynamic))
    z=np.array(feat)*d.setting.eq("Outdoor").to_numpy()
    rows=[]
    for scheme,groups in [("day",[[s] for s in DEV]),("block",BLOCKS)]:
        for group in groups:
            train=~d.date.isin(group);test=~train&d.setting.isin(["Indoor","Outdoor"])
            if not test.any(): continue
            ms={k:fit(d[train],spec) for k,spec in [("primary","station_spatial"),("fallback","spatial")]}
            base,_=predict_pair(ms,d[test]);cand=base.copy()
            for k,spec,mask in [("primary","station_spatial",d.background.notna()),("fallback","spatial",d.background.isna())]:
                take=test&mask&d.setting.eq("Outdoor")
                if not take.any():continue
                X=np.column_stack([features(d,spec,ms[k]["background_fill"]),z,z*d.time.dt.dayofweek.lt(5)])
                mdl=Ridge(alpha=15,solver="cholesky").fit(X[train],d.pm[train])
                cand[take[test]]=np.maximum(0,mdl.predict(X[take]))
            f=d[test].assign(b=base,c=cand)
            for date,p in f.groupby("date"):
                for subset,part in [("all labelled",p),("outdoor",p[p.setting=="Outdoor"])]:
                    if len(part): rows.append(dict(scheme=scheme,date=date,subset=subset,baseline=np.sqrt(np.mean((part.b-part.pm)**2)),candidate=np.sqrt(np.mean((part.c-part.pm)**2))))
    results=pd.DataFrame(rows);results.to_csv(HERE/"peak_hours_scores.csv",index=False)
    print(audit,results.groupby(["scheme","subset"])[["baseline","candidate"]].mean(),flush=True)

if __name__=="__main__":run()

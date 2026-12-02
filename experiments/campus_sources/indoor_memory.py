"""Test indoor-only, decaying outdoor pollution memory with blocked validation."""
import numpy as np
import pandas as pd
from study import HERE,DEV,BLOCKS,load_rows,fit,predict_pair,features,Ridge
from model import read_station
from predictors import utc_hours


def memory(rows):
    station=utc_hours(read_station()).sort_index()
    station=station.loc[:pd.Timestamp(max(DEV),tz="America/Toronto")+pd.Timedelta(days=1)]
    station=station.asfreq("h")
    # Fixed two-hour half-life; restrict to 12 prior hours and require six usable values.
    lags=pd.concat([station.shift(k) for k in range(12)],axis=1)
    weights=np.exp2(-np.arange(12)/2)
    smoothed=(lags.fillna(0)@weights)/(lags.notna().astype(float)@weights).replace(0,np.nan)
    gap=(smoothed-station).where(lags.count(axis=1)>=6)
    when=rows.time.dt.tz_localize("America/Toronto",ambiguous="NaT",nonexistent="NaT").dt.tz_convert("UTC").dt.floor("h")-pd.Timedelta(hours=1)
    return when.map(gap)


def run():
    d=load_rows(DEV)
    gap=memory(d)
    inside=d.setting.eq("Indoor")
    active=inside & gap.notna() & d.background.notna()
    # A slow indoor response might differ after outdoor PM rises versus falls.
    v=gap.fillna(0).to_numpy()/5
    extra=np.column_stack([np.maximum(v,0),np.minimum(v,0)])*inside.to_numpy()[:,None]
    records=[]
    for split,groups in [("day",[[day] for day in DEV]),("block",BLOCKS)]:
        for group in groups:
            train=~d.date.isin(group)
            test=~train & d.setting.isin(["Indoor","Outdoor"])
            if not test.any():continue
            models={k:fit(d[train],s) for k,s in [("primary","station_spatial"),("fallback","spatial")]}
            base,_=predict_pair(models,d[test])
            pred=base.copy()
            take=test & active
            if take.any():
                X=np.column_stack([features(d,"station_spatial",models["primary"]["background_fill"]),extra])
                m=Ridge(alpha=15,solver="cholesky").fit(X[train],d.pm[train])
                pred[take[test].to_numpy()]=np.maximum(0,m.predict(X[take]))
            q=d[test].assign(original=base,candidate=pred,active=active[test])
            for day,g in q.groupby("date"):
                for setting,p in [("labelled",g),("indoor",g[g.setting=="Indoor"])]:
                    if len(p):
                        records.append(dict(split=split,date=day,subset=setting,n=len(p),active=int(p.active.sum()),
                            baseline=np.sqrt(np.mean((p.pm-p.original)**2)),candidate=np.sqrt(np.mean((p.pm-p.candidate)**2))))
    scores=pd.DataFrame(records)
    assert abs(scores.query("split=='day' and subset=='labelled'").baseline.mean()-3.23177194577)<1e-7
    scores.to_csv(HERE/"indoor_memory_scores.csv",index=False)
    print(scores.groupby(["split","subset"]).agg(baseline=("baseline","mean"),candidate=("candidate","mean"),n=("n","sum"),active=("active","sum")))
if __name__=="__main__":run()

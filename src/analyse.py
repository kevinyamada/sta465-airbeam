"""Validate by whole days, whole sessions and geographically separated areas."""
import json
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from model import ROOT, RES, WORK, MODELS, SPECS, fit, predict, save_json, xy, add_station, read_station

NAMES = tuple(SPECS)
BASE = {"station_context":"clock_setting","station_spatial":"spatial"}


def all_predictions(train, test, penalty=15.):
    pred={}
    for spec in NAMES:
        pred[spec]=predict(fit(train,spec,penalty),test)
        if spec in BASE:
            missing=test.background.isna().to_numpy()
            pred[spec][missing]=pred[BASE[spec]][missing]
    return pred


def evaluate(train, test, task, fold, penalty=15.):
    out=test[["time","date","gx","gy","lon","lat","setting","pm","n","sumsq","background"]].copy()
    for spec, values in all_predictions(train,test,penalty).items():
        out[spec]=values
    out["task"],out["fold"]=task,str(fold)
    return out


def cv_group(d, key, task, penalty=15.):
    return pd.concat([evaluate(d[d[key]!=g],d[d[key]==g],task,g,penalty)
                      for g in sorted(d[key].unique())],ignore_index=True)


def scores(group):
    rows=[]
    for (task,fold),f in group.groupby(["task","fold"]):
        for subset,t in [("all",f),("labelled",f[f.setting!="Unknown"]),
                         ("indoor",f[f.setting=="Indoor"]),("outdoor",f[f.setting=="Outdoor"])]:
            if t.empty: continue
            for spec in NAMES:
                pred=t[spec].to_numpy()
                diff=pred-t.pm.to_numpy()
                raw_mse=(t.sumsq-2*pred*t.n*t.pm+t.n*pred**2).sum()/t.n.sum()
                rows.append(dict(task=task,fold=fold,subset=subset,model=spec,bins=len(t),
                    readings=int(t.n.sum()),mae=np.mean(np.abs(diff)),rmse=np.sqrt(np.mean(diff**2)),
                    bias=np.mean(diff),reading_rmse=np.sqrt(max(0,raw_mse))))
    return pd.DataFrame(rows)


def choose(s, target):
    criteria=s[(s.subset==target)&s.model.isin(["spatial","station_spatial"])].groupby("model").rmse.mean()
    return str(criteria.idxmin())


def by_day_holdout(dev, test):
    return pd.concat([evaluate(dev,t,"campus_later_days",g) for g,t in test.groupby("date")],ignore_index=True)


def spatial_checks(dev):
    # Predict each third of the east-west study span, omitting a 150 m strip beyond its border.
    x=xy(dev.lon,dev.lat)[0]
    cut=np.quantile(x,[1/3,2/3])
    labels=np.digitize(x,cut)
    frames=[]
    for i in range(3):
        mask=labels==i
        left,right = ([-np.inf,*cut][i],[*cut,np.inf][i])
        train=(x<left-150)|(x>right+150)
        frames.append(evaluate(dev.loc[train],dev.loc[mask],"campus_areas",["west","central","east"][i]))
    return pd.concat(frames,ignore_index=True)


def variogram(held, chosen):
    # Pair average residuals in occupied 50 m cells within the same local date, hour and setting.
    d=held.copy();d["residual"]=d.pm-d[chosen];d["hour"]=d.time.dt.floor("h")
    d=d.groupby(["hour","setting","gx","gy"],as_index=False).agg(residual=("residual","mean"))
    totals=np.zeros(6); counts=np.zeros(6,dtype=int)
    edges=np.array([0,100,200,350,500,750,1000])
    for _,g in d.groupby(["hour","setting"]):
        if len(g)<2:continue
        pts=g[["gx","gy"]].to_numpy()*50
        pairs=cKDTree(pts).query_pairs(edges[-1],output_type="ndarray")
        if not len(pairs):continue
        a,b=pairs.T
        dist=np.linalg.norm(pts[a]-pts[b],axis=1)
        idx=np.searchsorted(edges[1:],dist,side="left")
        sem=.5*(g.residual.to_numpy()[a]-g.residual.to_numpy()[b])**2
        totals+=np.bincount(idx,weights=sem,minlength=6);counts+=np.bincount(idx,minlength=6)
    return pd.DataFrame(dict(from_m=edges[:-1],to_m=edges[1:],pairs=counts,
                        semivariance=np.divide(totals,counts,out=np.full(6,np.nan),where=counts>0)))


def summarize_personal(p):
    records=[]
    for i,(sid,g) in enumerate(p.groupby("session_id",sort=False),start=1):
        t=g.time
        peak=g.loc[g.pm.idxmax()]
        minutes=g.set_index("time").pm.resample("min").mean().dropna()
        paired=g[g.same_hour.notna()]
        records.append(dict(session=f"S{i}",session_id=sid,title=g.original_title.iloc[0],
                   date=t.min().strftime("%Y-%m-%d"),start=t.min().strftime("%H:%M:%S"),end=t.max().strftime("%H:%M:%S"),
                   n=len(g),elapsed_min=(t.max()-t.min()).total_seconds()/60,mean=g.pm.mean(),median=g.pm.median(),
                   p95=g.pm.quantile(.95),peak=peak.pm,peak_time=peak.time.strftime("%H:%M:%S"),
                   max_minute=minutes.max(),max_minute_time=minutes.idxmax().strftime("%H:%M"),
                   outdoor=int(g.setting.eq("Outdoor").sum()),unknown=int(g.setting.eq("Unknown").sum()),
                   station=paired.same_hour.mean(),gap=(paired.pm-paired.same_hour).mean(),paired=len(paired)))
    sessions=pd.DataFrame(records)
    sessions.to_csv(RES/"sessions.csv",index=False)
    d=p.groupby("date").agg(n=("pm","size"),session_count=("session_id","nunique"),mean=("pm","mean"),
                               median=("pm","median"),p95=("pm",lambda v:v.quantile(.95)),station=("same_hour","mean"))
    d["gap"]=d["mean"]-d.station;d.to_csv(RES/"personal_days.csv")
    matched=p[p.same_hour.notna()]
    counts={k:int(v) for k,v in p.setting.value_counts().items()}
    summ={"mean":float(p.pm.mean()),"median":float(p.pm.median()),"p95":float(p.pm.quantile(.95)),
          "station":float(matched.same_hour.mean()),"gap":float((matched.pm-matched.same_hour).mean()),
          "paired":len(matched),"hours":int(p.time.dt.floor("h").nunique()),
          "next_gap":float((p.pm-p.next_hour).mean()),"prior_gap":float((p.pm-p.background).mean()),
          "equal_session_gap":float(sessions.gap.mean()),"session_minutes":float(sessions.elapsed_min.sum()),"setting":counts,
          "above_station_pct":float(100*(matched.pm>matched.same_hour).mean()),
          "equal_station_pct":float(100*(matched.pm==matched.same_hour).mean())}
    save_json(RES/"personal_summary.json",summ)
    return sessions


def run():
    p=pd.read_pickle(WORK/"personal.pkl"); c=pd.read_pickle(WORK/"campus_bins.pkl"); b=pd.read_pickle(WORK/"personal_bins.pkl")
    summarize_personal(p)
    days=sorted(c.date.unique()); hold=days[-7:]
    dev=c[~c.date.isin(hold)]; later=c[c.date.isin(hold)]
    development=cv_group(dev,"date","campus_development")
    campus_choice=choose(scores(development),"labelled")
    personal_session=cv_group(b,"session_id","personal_sessions",5.)
    # The three-day check evaluates portability; session CV chooses the personal model.
    personal_choice=choose(scores(personal_session),"all")
    held=by_day_holdout(dev,later)
    blocks=spatial_checks(dev)
    pday=cv_group(b,"date","personal_days",5.)
    all_pred=pd.concat([development,held,blocks,personal_session,pday],ignore_index=True)
    sc=scores(all_pred)
    # Score an alternate reading of the timestamps for classmates only, without model reselection.
    raw=pd.read_pickle(WORK/"campus_raw.pkl")
    other=~raw.known_utc
    raw.loc[other,"time"]=raw.loc[other,"time"].dt.tz_localize("UTC").dt.tz_convert("America/Toronto").dt.tz_localize(None).to_numpy()
    from prepare import bins
    alt=bins(raw)
    alt_sc=scores(by_day_holdout(alt[alt.date.isin(days[:-7])],alt[alt.date.isin(hold)]))
    alt_sc["task"]="campus_UTC_sensitivity"
    sc=pd.concat([sc,alt_sc],ignore_index=True)
    sc.to_csv(RES/"validation_folds.csv",index=False)
    macro=sc.groupby(["task","subset","model"],as_index=False).agg(folds=("fold","nunique"),bins=("bins","sum"),
                   readings=("readings","sum"),rmse=("rmse","mean"),mae=("mae","mean"),bias=("bias","mean"),reading_rmse=("reading_rmse","mean"))
    macro.to_csv(RES/"validation_summary.csv",index=False)
    held[["time","gx","gy","setting","n","pm",*NAMES]].to_csv(RES/"campus_heldout_predictions.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    variogram(held,campus_choice).to_csv(RES/"residual_variogram.csv",index=False)
    for name,df,choice,pen in [("campus",c,campus_choice,15.),("personal",b,personal_choice,5.)]:
        save_json(MODELS/f"{name}.json",dict(version=1,units="ug/m3",clock="America/Toronto",primary=fit(df,choice,pen),
            fallback=fit(df,"spatial",pen),dates=sorted(df.date.unique()),training_bins=len(df),
            extent=[float(df.lon.min()),float(df.lat.min()),float(df.lon.max()),float(df.lat.max())]))
    save_json(RES/"model_selection.json",dict(campus=campus_choice,personal=personal_choice,
         development_days=days[:-7],test_days=hold,development_bins=len(dev),test_bins=len(later),
         test_labelled_bins=int((later.setting!="Unknown").sum()),
         station_training_bins=int(c.background.notna().sum())))
    print("Selected",campus_choice,personal_choice,flush=True)
    print(macro[(macro.task.isin(["campus_later_days","personal_days"]))&(macro.subset=="all")][["task","model","rmse","mae"]].to_string(index=False))


if __name__=="__main__":
    run()

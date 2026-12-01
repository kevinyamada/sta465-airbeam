"""Evaluate the frozen recipe once and fit its deployable version on the released class data."""
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd

from predictors import HERE, ROOT, environmental_table, make_features
from extensions import CampusModel, Spec
from integrity import fingerprint as digest
from search import DEV, TEST, INPUTS, daily_metrics, load_rows, write_json
from model import add_station, read_station
from predict import parse_rows, score as write_predictions

LOCK=HERE/"locked_model.json"
BUNDLE=HERE/"campus_search.joblib"


def read_lock():
    info=json.loads(LOCK.read_text())
    for name,expected in info["code_sha256"].items():
        if digest(HERE/name)!=expected:
            raise ValueError(f"Frozen source changed: {name}")
    if info["development_dates"]!=DEV or info["excluded_later_dates"]!=TEST or set(DEV)&set(TEST):
        raise ValueError("Unexpected evaluation split")
    return info


def fit_locked(rows,features,info,comparators=False):
    specs={n:Spec(**v) for n,v in info["members"].items()}
    original=Spec("original")
    specs[original.name]=original
    if comparators:
        regional=Spec("routed")
        specs[regional.name]=regional
    return {n:CampusModel(s).fit(rows,features) for n,s in specs.items()}


def forecast(estimators,recipe,rows,features):
    predictions={n:model.predict(rows,features) for n,model in estimators.items()}
    p=np.empty(len(rows))
    labels=rows.setting.to_numpy()
    for setting,weights in recipe["weights"].items():
        take=labels==setting
        if take.any():
            if abs(sum(weights.values())-1)>1e-6:
                raise ValueError("Blending weights do not sum to one")
            p[take]=sum(predictions[n][take]*weight for n,weight in weights.items())
    history=features.city1.notna()|features.city24.notna()
    p[~history]=predictions[Spec("original").name][~history]
    if not np.isfinite(p).all() or (p<0).any():
        raise ValueError("Invalid forecast")
    return p,predictions,history.to_numpy()


def test():
    info=read_lock()
    existing=HERE/"holdout.json"
    if existing.exists():
        previous=json.loads(existing.read_text())
        if previous["locked_sha256"]!=digest(LOCK):
            raise ValueError("This comparison belongs to a different frozen recipe")
        print("Verified existing locked evaluation",previous["summary"]["labelled"],flush=True)
        return
    train,check=load_rows(DEV),load_rows(TEST)
    env=environmental_table()
    fit=fit_locked(train,make_features(train[INPUTS],env),info,comparators=True)
    values,all_pred,_=forecast(fit,info,check,make_features(check[INPUTS],env))
    checked=check.assign(original=all_pred[Spec("original").name],previous_outdoor=all_pred[Spec("routed").name],
                         searched=values)
    cols=["original","previous_outdoor","searched"]
    records=[]
    summary={}
    for subset,s in (("labelled",checked[checked.setting!="Unknown"]),("outdoor",checked[checked.setting=="Outdoor"]),
                     ("indoor",checked[checked.setting=="Indoor"]),("all",checked)):
        summary[subset]={}
        for day,part in s.groupby("date"):
            for name in cols:
                p=part[name].to_numpy()
                stats=daily_metrics(part,p)
                raw=((part.sumsq-2*p*part.n*part.pm+part.n*p**2).sum()/part.n.sum())
                records.append(dict(subset=subset,day=day,model=name,cells=len(part),readings=int(part.n.sum()),
                                    rmse=stats["rmse"],mae=stats["mae"],reading_rmse=float(np.sqrt(max(raw,0)))))
        for name in cols:
            m=daily_metrics(s,s[name].to_numpy())
            raw=((s.sumsq-2*s[name]*s.n*s.pm+s.n*s[name]**2).sum()/s.n.sum())
            summary[subset][name]={**m,"pooled_reading_rmse":float(np.sqrt(max(0,raw)))}
    daily=pd.DataFrame(records)
    known=daily[daily.subset=="labelled"].pivot(index="day",columns="model",values="rmse")
    reference=pd.read_csv(ROOT/"results/validation_folds.csv")
    ref=reference.query("task=='campus_later_days' and model=='station_spatial' and subset=='labelled'").set_index("fold")
    if set(ref.index)!=set(known.index) or not np.allclose(known.original,ref.loc[known.index,"rmse"],atol=1e-7,rtol=0):
        raise ValueError("Historical daily baseline failed to reproduce")
    paired={}
    for name in ["original","previous_outdoor"]:
        difference=(known.searched-known[name]).to_numpy()
        rng=np.random.default_rng(465)
        boot=rng.choice(difference,(30000,len(difference)),replace=True).mean(axis=1)
        paired[name]=dict(change=float(difference.mean()),interval=np.quantile(boot,[.025,.975]).tolist(),
                          days_better=int((difference < -1e-9).sum()),days_tied=int((abs(difference)<=1e-9).sum()),
                          days=len(difference))
    daily.to_csv(HERE/"holdout_by_day.csv",index=False)
    result=dict(locked_sha256=digest(LOCK),selected_on=DEV,assessed_on=TEST,labelled_cells=int((check.setting!="Unknown").sum()),
                labelled_readings=int(check.loc[check.setting!="Unknown","n"].sum()),summary=summary,paired=paired)
    write_json(existing,result)
    print(json.dumps({"labelled":summary["labelled"],"paired":paired},indent=2),flush=True)


def refit():
    info=read_lock()
    rows=load_rows(DEV+TEST)
    fit=fit_locked(rows,make_features(rows[INPUTS]),info)
    tmp=BUNDLE.with_suffix(".tmp")
    joblib.dump({"locked_sha256":digest(LOCK),"estimators":fit},tmp,compress=3)
    tmp.replace(BUNDLE)
    write_json(HERE/"fit_manifest.json",dict(locked_sha256=digest(LOCK),bundle_sha256=digest(BUNDLE),
               training_cells=len(rows),training_dates=sorted(rows.date.unique()),members=len(info["members"])))
    print(f"Fitted {len(info['members'])} selected member(s) on {len(rows)} cells; {BUNDLE.stat().st_size:,} bytes",flush=True)


def load_model():
    info=read_lock()
    manifest=json.loads((HERE/"fit_manifest.json").read_text())
    if digest(BUNDLE)!=manifest["bundle_sha256"] or digest(LOCK)!=manifest["locked_sha256"]:
        raise ValueError("Packaged model or recipe checksum mismatch")
    model=joblib.load(BUNDLE)
    if model["locked_sha256"]!=manifest["locked_sha256"]:
        raise ValueError("Serialized model and recipe differ")
    return info,model["estimators"]


def input_data(rows,refresh):
    from candidate import history,fetch_period
    from weather_source import CACHE,fetch
    from sources import fetch_hours
    dt=read_station()
    region=history()
    wx=pd.read_csv(CACHE,index_col="hour_utc",parse_dates=True)
    if refresh:
        start=(rows.time.min()-pd.Timedelta(days=2)).date()
        end=rows.time.max().date()
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/"downtown.csv"
            fetch_hours(start,end,path)
            dt=read_station(path).combine_first(dt)
        region=fetch_period(start,end).combine_first(region)
        wx=fetch(start,end).combine_first(wx)
    stations=pd.concat([dt.rename("downtown"),region.rename(columns={33003:"east",34021:"north",35125:"west"})],axis=1)
    return dt,stations,wx


def score_file(src,dest,timezone="America/Toronto",column=None,refresh=False):
    info,models=load_model()
    def predict_rows(_,rows):
        dt,stations,weather=input_data(rows,refresh)
        rows=add_station(rows,dt)
        f=make_features(rows[INPUTS],environmental_table(stations,weather))
        p,_,used=forecast(models,info,rows,f)
        return p,used
    return write_predictions(src,dest,timezone=timezone,column=column,prediction_fn=predict_rows)


def verify():
    info,models=load_model()
    raw=pd.DataFrame({"id":["001","002","003","004","005","006"],
        "timestamp":["2026-10-07 12:05"]*3+["2010-01-01 12:00","2026-10-07 12:05","2026-10-07T16:05:00Z"],
        "latitude":["43.661"]*6,"longitude":["-79.395"]*6,"setting":["Outdoor","Indoor","Unknown","Outdoor","Outdoor","Outdoor"],
        "pm25":[""]*6})
    d=parse_rows(raw)
    dt,stations,wx=input_data(d,False)
    d=add_station(d,dt)
    f=make_features(d[INPUTS],environmental_table(stations,wx))
    expected,all_pred,used=forecast(models,info,d,f)
    if used[3] or expected[3]!=all_pred[Spec("original").name][3]:
        raise ValueError("Missing-station fallback failed")
    np.testing.assert_allclose(expected[[0,4,5]],expected[0],atol=1e-9)
    changed=stations.copy();changed.loc[changed.index>=pd.Timestamp("2026-10-07 12:00")]=200.
    weather=wx.copy();weather.loc[weather.index>=pd.Timestamp("2026-10-07 16:00",tz="UTC")]=50.
    shifted=make_features(d[INPUTS],environmental_table(changed,weather))
    np.testing.assert_allclose(shifted,f,rtol=0,atol=1e-10,equal_nan=True)
    with TemporaryDirectory() as folder:
        inp,out=Path(folder)/"targets.csv",Path(folder)/"predictions.csv"
        raw.to_csv(inp,index=False)
        score_file(inp,out)
        actual=pd.read_csv(out,dtype=str,keep_default_na=False)
        if list(actual)!=list(raw) or not actual.drop(columns="pm25").equals(raw.drop(columns="pm25")):
            raise ValueError("Input identity or row order changed")
        np.testing.assert_allclose(actual.pm25.astype(float),expected,rtol=0,atol=5.1e-7)
    print("Verified weights, checksums, row order, duplicate and UTC timestamps, missing-data fallback and strictly prior hours.",flush=True)


if __name__=="__main__":
    if sys.argv[1]=="score":
        import argparse
        ap=argparse.ArgumentParser(description="Predict from dates, coordinates and indoor/outdoor status.")
        ap.add_argument("command");ap.add_argument("input",type=Path);ap.add_argument("output",type=Path)
        ap.add_argument("--timezone",default="America/Toronto");ap.add_argument("--column")
        ap.add_argument("--refresh",action="store_true")
        args=ap.parse_args()
        score_file(args.input,args.output,args.timezone,args.column,args.refresh)
    else:
        {"test":test,"refit":refit,"verify":verify}[sys.argv[1]]()

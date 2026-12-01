"""Controlled development-only weather tests with the same rows, learners and tuning."""
from concurrent.futures import ThreadPoolExecutor
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from predictors import HERE, WEATHER, WEATHER_LAGS, anchors, columns, make_features
from estimators import sample_weights, tree_estimator
from search import BLOCKS, DEV, INPUTS, daily_metrics, load_rows, split_masks

SETS={"station_history":[], "temperature":["temp"], "temperature_history":["temp","temp6","temp_change"],
      "humidity":["rh","rh6","dew","dew_depression","humid_pm"],
      "wind":["wind","wind_e","wind_n","wind6","calm_pm"],"rain_pressure":["rain","rain6","pressure","pressure_change"],
      "all_weather":WEATHER+WEATHER_LAGS}
LEARNERS={"ridge":("balanced","smoothed",False),"extra":("dates","setting",True),"lightgbm":("known","city",False)}


def compare(item,rows,features,folds):
    name,group=item
    scheme,anchor_name,log=LEARNERS[name]
    cols=columns("history")+SETS[group]
    values=features[cols].to_numpy()
    background=anchors(features,anchor_name)
    truth=rows.pm.to_numpy()
    y=np.log1p(truth)-np.log1p(background) if log else truth-background
    pred=np.full(len(rows),np.nan)
    for train,test in folds:
        train_id=np.flatnonzero(train)
        weights=sample_weights(rows.loc[train],scheme)
        kept=weights>0
        train_id,weights=train_id[kept],weights[kept]
        median=pd.DataFrame(values[train_id]).median().fillna(0).to_numpy()
        X=np.where(np.isfinite(values),values,median)
        scaler=StandardScaler().fit(X[train_id],sample_weight=weights)
        X=np.clip(scaler.transform(X),-12,12)
        m=Ridge(alpha=260,solver="cholesky") if name=="ridge" else tree_estimator(name,0 if name=="extra" else 1)
        m.fit(X[train_id],y[train_id],sample_weight=weights)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore",message="X does not have valid feature names")
            q=m.predict(X[test])
        p=np.expm1(np.minimum(np.log1p(background[test])+q,8)) if log else background[test]+q
        pred[test]=np.maximum(p,0)
    out=[]
    for setting in ("labelled","Indoor","Outdoor"):
        mask=rows.setting.isin(["Indoor","Outdoor"]) if setting=="labelled" else rows.setting.eq(setting)
        metrics=daily_metrics(rows[mask],pred[mask])
        out.append(dict(learner=name,weather_group=group,subset=setting,**metrics))
    return out


def run():
    rows=load_rows(DEV)
    features=make_features(rows[INPUTS])
    folds=split_masks(rows,BLOCKS)
    combinations=[(n,s) for n in LEARNERS for s in SETS]
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs=[pool.submit(compare,combo,rows,features,folds) for combo in combinations]
        data=pd.DataFrame([r for job in jobs for r in job.result()])
    base=data[data.weather_group=="station_history"][["learner","subset","rmse"]].rename(columns={"rmse":"reference"})
    data=data.merge(base,on=["learner","subset"],validate="many_to_one")
    data["change"]=data.rmse-data.reference
    data.to_csv(HERE/"weather_ablation.csv",index=False)
    print(data.query("subset=='labelled'").pivot(index="weather_group",columns="learner",values="change").round(4).to_string(),flush=True)


if __name__=="__main__":
    run()

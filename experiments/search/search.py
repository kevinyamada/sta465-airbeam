"""Screen on contiguous blocks, check finalists by date and freeze an ensemble before testing."""
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from predictors import HERE, ROOT, make_features
from extensions import CampusModel, catalog

PLAN=json.loads((ROOT/"results/model_selection.json").read_text())
DEV=PLAN["development_days"]
TEST=PLAN["test_days"]
BLOCKS=[list(x) for x in np.array_split(DEV,7)]
INPUTS=["time","lon","lat","setting"]
CACHE=ROOT/"data/work/model_search"
SEED=465


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path,value):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    tmp.replace(path)


def load_rows(days):
    raw=pd.read_pickle(ROOT/"data/work/campus_bins.pkl")
    selected=raw.loc[raw.date.isin(days)].sort_values(["time","gx","gy","setting"]).reset_index(drop=True)
    if set(selected.date)!=set(days):
        raise ValueError("Missing requested sampling dates")
    return selected


def daily_metrics(rows,pred):
    truth=rows.pm.to_numpy()
    err=pred-truth
    raw=pd.DataFrame({"day":rows.date.to_numpy(),"sq":err**2,"abs":abs(err)})
    by=raw.groupby("day").agg(mse=("sq","mean"),mae=("abs","mean"))
    return dict(rmse=float(np.sqrt(by.mse).mean()),mae=float(by.mae.mean()),pooled_rmse=float(np.sqrt(np.mean(err**2))))


def split_masks(rows,groups):
    day=rows.date.to_numpy()
    known=rows.setting.isin(["Indoor","Outdoor"]).to_numpy()
    return [(~np.isin(day,g),np.isin(day,g)&known) for g in groups if np.any(np.isin(day,g)&known)]


def cache_key(phase):
    hashes=[digest(HERE/f) for f in ("predictors.py","estimators.py","extensions.py","search.py","weather_hours.csv")]
    return hashlib.sha256((phase+"|".join(hashes)+"|"+str(DEV)).encode()).hexdigest()[:16]


def path_for(phase):
    path=CACHE/cache_key(phase)
    path.mkdir(parents=True,exist_ok=True)
    return path


def fit_oof(spec,rows,features,folds,store):
    index=rows.setting.isin(["Indoor","Outdoor"]).to_numpy()
    path=store/(spec.name+".npy")
    if path.exists():
        p=np.load(path,allow_pickle=False)
        if p.shape==(index.sum(),) and np.isfinite(p).all():
            return p
    values=np.full(len(rows),np.nan)
    for train,test in folds:
        est=CampusModel(spec).fit(rows.loc[train],features.loc[train])
        values[test]=est.predict(rows.loc[test],features.loc[test])
    p=values[index]
    if not np.isfinite(p).all() or (p<0).any():
        raise ValueError(f"Invalid predictions for {spec.name}")
    tmp=path.with_suffix(".tmp")
    with tmp.open("wb") as file:
        np.save(file,p,allow_pickle=False)
    tmp.replace(path)
    return p


def finalists():
    ranked=pd.read_csv(HERE/"screen_scores.csv").sort_values(["rmse","name"])
    family=ranked.groupby("family",sort=False).head(2)
    weather=ranked.groupby("profile",sort=False).head(1)
    return list(dict.fromkeys([*ranked.head(12).name,*family.name,*weather.name]))


def run(phase):
    all_specs=catalog()
    specs=all_specs if phase=="screen" else {k:all_specs[k] for k in finalists()}
    rows=load_rows(DEV)
    if set(rows.date)&set(TEST) or len(rows)!=PLAN["development_bins"]:
        raise ValueError("Incorrect development split")
    features=make_features(rows[INPUTS])
    labelled=rows[rows.setting.isin(["Indoor","Outdoor"])]
    folds=split_masks(rows,BLOCKS if phase=="screen" else [[d] for d in DEV])
    cache=path_for(phase)
    print(f"{phase}: {len(specs)} configurations, {len(folds)} folds, {len(labelled)} labelled cells",flush=True)
    started=time.monotonic()
    records=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs={pool.submit(fit_oof,s,rows,features,folds,cache):s for s in specs.values()}
        for n,job in enumerate(as_completed(jobs),1):
            s=jobs[job]
            try:
                p=job.result()
            except Exception as exc:
                raise RuntimeError("Model failed: "+s.name) from exc
            records.append(dict(name=s.name,**asdict(s),**daily_metrics(labelled,p)))
            if n%12==0 or n==len(jobs):
                print(f"{n}/{len(jobs)} complete, {round(time.monotonic()-started)} seconds",flush=True)
    table=pd.DataFrame(records).sort_values(["rmse","name"])
    table.to_csv(HERE/(phase+"_scores.csv"),index=False)
    print(table[["name","rmse","mae"]].head(8).to_string(index=False),flush=True)


if __name__=="__main__":
    phase=sys.argv[1]
    if phase in ("screen","finalists"):
        run(phase)
    elif phase=="lock":
        from ensembles import lock
        lock()
    else:
        raise SystemExit("Use screen, finalists or lock")

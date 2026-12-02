"""Test fixed, fold-local downweighting of repeated visits in the same sampling hour."""
import numpy as np
import pandas as pd
from study import HERE,DEV,BLOCKS,load_rows,fit,predict_pair,features,Ridge


def weights(train):
    hourly=train.assign(hour=train.time.dt.floor("h"))
    visits=hourly.groupby(["hour","gx","gy","setting"]).pm.transform("size")
    raw=1/np.sqrt(visits)
    # Preserve each date and setting's total influence and the original ridge penalty.
    return raw/raw.groupby([train.date,train.setting]).transform("mean")


def run():
    d=load_rows(DEV)
    records=[]
    for split,groups in [("day",[[day] for day in DEV]),("block",BLOCKS)]:
        for group in groups:
            train=d[~d.date.isin(group)]
            test=d[d.date.isin(group)&d.setting.isin(["Indoor","Outdoor"])].copy()
            if test.empty: continue
            w=weights(train)
            assert np.isclose(w.sum(),len(train)) and w.min()>0
            models={k:fit(train,s) for k,s in [("primary","station_spatial"),("fallback","spatial")]}
            base,_=predict_pair(models,test)
            candidate=np.full(len(test),np.nan)
            for k,mask in [("primary",test.background.notna()),("fallback",test.background.isna())]:
                if mask.any():
                    m=models[k]
                    X=features(train,m["spec"],m["background_fill"])
                    model=Ridge(alpha=15,solver="cholesky").fit(X,train.pm,sample_weight=w)
                    candidate[mask]=np.maximum(0,model.predict(features(test[mask],m["spec"],m["background_fill"])))
            assert np.isfinite(candidate).all()
            test=test.assign(base=base,candidate=candidate)
            for day,g in test.groupby("date"):
                for label,p in [("labelled",g),("indoor",g[g.setting=="Indoor"]),("outdoor",g[g.setting=="Outdoor"])]:
                    if len(p):
                        records.append(dict(split=split,date=day,subset=label,n=len(p),
                            baseline=np.sqrt(np.mean((p.pm-p.base)**2)),candidate=np.sqrt(np.mean((p.pm-p.candidate)**2))))
    data=pd.DataFrame(records)
    assert abs(data.query("split=='day' and subset=='labelled'").baseline.mean()-3.23177194577)<1e-7
    data.to_csv(HERE/"dwell_scores.csv",index=False)
    print(data.assign(improved=data.candidate<data.baseline).groupby(["split","subset"]).agg(
        baseline=("baseline","mean"),candidate=("candidate","mean"),improved=("improved","sum"),days=("date","size")))
if __name__=="__main__":run()

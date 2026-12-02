"""Expanding-window test of the fixed outdoor-only dwell-weighting rule."""
import numpy as np
import pandas as pd
from dwell_weight import weights
from study import DEV,HERE,load_rows,fit,predict_pair,features,Ridge

def run():
    dates=sorted(DEV)
    d=load_rows(dates)
    scores=[]
    for day in dates[7:]:
        train=d[d.date<day]
        test=d[(d.date==day)&d.setting.isin(["Indoor","Outdoor"])].copy()
        if test.empty: continue
        assert train.date.max()<day
        w=weights(train)
        models={k:fit(train,s) for k,s in [("primary","station_spatial"),("fallback","spatial")]}
        base,_=predict_pair(models,test)
        cand=base.copy()
        for k,available in [("primary",test.background.notna()),("fallback",test.background.isna())]:
            mask=test.setting.eq("Outdoor")&available
            if not mask.any():continue
            m=models[k]
            def matrix(rows):return features(rows,m["spec"],m["background_fill"])
            model=Ridge(alpha=15,solver="cholesky").fit(matrix(train),train.pm,sample_weight=w)
            cand[mask]=np.maximum(0,model.predict(matrix(test[mask])))
        assert np.isfinite(cand).all() and np.array_equal(cand[test.setting=="Indoor"],base[test.setting=="Indoor"])
        test=test.assign(b=base,c=cand)
        for subset,g in [("labelled",test),("outdoor",test[test.setting=="Outdoor"])]:
            if len(g):
                scores.append(dict(day=day,last_train=train.date.max(),train_days=train.date.nunique(),subset=subset,n=len(g),
                    baseline=np.sqrt(np.mean((g.b-g.pm)**2)),candidate=np.sqrt(np.mean((g.c-g.pm)**2))))
    table=pd.DataFrame(scores)
    table.to_csv(HERE/"forward_dwell_scores.csv",index=False)
    print(table.assign(improved=table.candidate<table.baseline).groupby("subset").agg(
        baseline=("baseline","mean"),candidate=("candidate","mean"),improved=("improved","sum"),days=("day","size"),cells=("n","sum")))
if __name__=="__main__":run()

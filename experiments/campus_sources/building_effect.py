"""Test whether indoor cells share a repeatable building-specific background offset."""
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import shape
from study import HERE,DEV,BLOCKS,load_rows,fit,predict_pair,features,Ridge,xy
from prepare import layer


def buildings(d):
    geoms=[shapely.make_valid(shapely.transform(shape(f["geometry"]),xy,interleaved=False))
           for f in layer("buildings") if f["geometry"]]
    tree=shapely.STRtree(geoms)
    points=shapely.points(*xy(d.lon,d.lat))
    ix,dist=tree.query_nearest(points,all_matches=True,return_distance=True)
    # Retain only unambiguous matches within 15 metres, allowing for GPS drift.
    unique=np.bincount(ix[0],minlength=len(d))==1
    use=(dist<=15)&unique[ix[0]]&(d.setting.to_numpy()[ix[0]]=="Indoor")
    ids=np.full(len(d),-1)
    ids[ix[0,use]]=ix[1,use]
    return ids


def run():
    d=load_rows(DEV)
    ids=buildings(d)
    records=[]
    for split,groups in [("single_day",[[s] for s in DEV]),("three_dates",BLOCKS)]:
        for grp in groups:
            train=~d.date.isin(grp)
            test=~train&d.setting.isin(["Indoor","Outdoor"])
            if not test.any(): continue
            models={k:fit(d[train],s) for k,s in [("primary","station_spatial"),("fallback","spatial")]}
            base,_=predict_pair(models,d[test])
            candidate=base.copy()
            # Building effects require training coverage on two distinct dates.
            seen=pd.DataFrame({"building":ids[train],"date":d.date[train]}).groupby("building").date.nunique()
            supported=seen[(seen.index>=0)&(seen>=2)].index.to_numpy()
            active=np.isin(ids,supported)
            for key,spec,available in [("primary","station_spatial",d.background.notna()),("fallback","spatial",d.background.isna())]:
                take=test&available&active
                if not take.any(): continue
                X=features(d,spec,models[key]["background_fill"])
                design=np.column_stack([X,ids[:,None]==supported])
                m=Ridge(alpha=15,solver="cholesky").fit(design[train],d.pm[train])
                candidate[take[test].to_numpy()]=np.maximum(0,m.predict(design[take]))
            q=d[test].assign(original=base,building=candidate,matched=active[test])
            for day,g in q.groupby("date"):
                for setting,v in [("labelled",g),("indoor",g[g.setting=="Indoor"])]:
                    if len(v):
                        records.append(dict(split=split,date=day,subset=setting,n=len(v),matched=int(v.matched.sum()),
                            baseline=np.sqrt(np.mean((v.pm-v.original)**2)),candidate=np.sqrt(np.mean((v.pm-v.building)**2))))
    s=pd.DataFrame(records)
    assert abs(s.query("split=='single_day' and subset=='labelled'").baseline.mean()-3.23177194577)<1e-7
    s.to_csv(HERE/"building_scores.csv",index=False)
    print(s.groupby(["split","subset"]).agg(baseline=("baseline","mean"),candidate=("candidate","mean"),cells=("n","sum"),matched=("matched","sum")))
if __name__=="__main__":run()

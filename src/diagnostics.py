"""Session evidence from named City centrelines and paired validation uncertainty."""
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import shape
from model import WORK,RES,xy,save_json
from prepare import layer


def roads():
    items=layer("roads")
    geom=[];name=[];kind=[]
    for f in items:
        p=f["properties"]
        g=shapely.transform(shape(f["geometry"]),xy,interleaved=False)
        geom.append(g)
        name.append(str(p.get("LINEAR_4",p.get("LINEAR_NAME_FULL",""))))
        kind.append(str(p.get("FEATURE36",p.get("FEATURE_CODE_DESC",""))))
    return np.asarray(geom,dtype=object),np.array(name),np.array(kind)


def run():
    p=pd.read_pickle(WORK/"personal.pkl");b=pd.read_pickle(WORK/"personal_bins.pkl")
    g,n,k=roads()
    main=np.isin(k,["Major Arterial","Minor Arterial"])
    tree=shapely.STRtree(g[main]);arterial=n[main]
    def nearest(d):
        pts=shapely.points(*xy(d.lon,d.lat))
        indices,ds=tree.query_nearest(pts,return_distance=True,all_matches=False)
        if not np.array_equal(indices[0],np.arange(len(d))):raise ValueError("Missing road queries")
        return arterial[indices[1]],ds
    p["road"],p["dist_m"]=nearest(p)
    b["road"],b["dist_m"]=nearest(b)
    records=[]
    for sid,h in p.groupby("session_id",sort=False):
        z=b[b.session_id==sid]
        near=z.loc[z.dist_m<=25,"pm"]; far=z.loc[z.dist_m>=75,"pm"]
        pk=h.loc[h.pm.idxmax()]
        window=h[(h.time-pk.time).abs()<=pd.Timedelta(seconds=30)]
        records.append(dict(session_id=sid,nearest_peak_arterial=pk.road,peak_distance_m=pk.dist_m,peak_setting=pk.setting,
             around_peak_n=len(window),around_peak_mean=window.pm.mean(),above20=int((h.pm>20).sum()),
             near_bins=len(near),far_bins=len(far),near_mean=near.mean(),far_mean=far.mean(),near_minus_far=near.mean()-far.mean()))
    pd.DataFrame(records).to_csv(RES/"route_evidence.csv",index=False)
    sc=pd.read_csv(RES/"validation_folds.csv")
    s=sc[(sc.task=="campus_later_days")&(sc.subset=="labelled")].pivot(index="fold",columns="model",values="rmse")
    stats={}
    rng=np.random.default_rng(465)
    for compare in ["mean","station_context","spatial"]:
        diff=(s.station_spatial-s[compare]).to_numpy()
        boot=rng.choice(diff,(20000,len(diff)),replace=True).mean(axis=1)
        stats[compare]=dict(mean=float(diff.mean()),lo=float(np.quantile(boot,.025)),hi=float(np.quantile(boot,.975)),
                            days_better=int((diff<0).sum()),days=len(diff))
    save_json(RES/"paired_day_differences.json",stats)
    raw=pd.read_pickle(WORK/"campus_raw.pkl")
    raw.groupby("setting").pm.agg(["size","mean","median","max"]).to_csv(RES/"campus_by_setting.csv")
    raw.groupby(raw.time.dt.strftime("%Y-%m-%d")).pm.agg(["size","mean","median","max"]).to_csv(RES/"campus_by_day.csv")
    print(pd.DataFrame(records)[["nearest_peak_arterial","peak_distance_m","peak_setting","above20","near_bins","far_bins","near_minus_far"]].round(2).to_string(index=False))
    print(stats)
if __name__=="__main__":run()

"""Test dated restaurant and traffic proxies against the original campus model."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import requests
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist
from sklearn.linear_model import Ridge
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/"experiments/search"))
from search import DEV,BLOCKS,load_rows,daily_metrics
from predictors import environmental_table
from model import xy,fit,predict_pair,features
from diagnostics import roads
BASE="https://ckan0.cf.opendata.inter.prod-toronto.ca/api/3/action/"
SOURCES={"food":("dinesafe","75dbb3ff-8281-4f03-9de2-bd1214761302","b7bc9da4-5beb-4df8-bc3d-f634bc64782f","inspectionDate"),
         "traffic":("traffic-volumes-at-intersections-for-all-modes","1364bffa-29a3-4c39-af8a-925d8ca7bf1f","b7ff9375-e215-408f-80a5-ec9e55246e19","count_date")}


def source(kind):
    cache=HERE/(kind+".csv")
    if cache.exists(): return pd.read_csv(cache)
    slug,resource,bulk,date=SOURCES[kind]
    cols= ["estId","estName","latitude","longitude",date] if kind=="food" else ["centreline_id","count_id","latitude","longitude",date,"am_peak_vehicle","pm_peak_vehicle","total_heavy_pct"]
    select=", ".join('"'+c+'"' for c in cols)
    query=f"""SELECT {select} FROM "{resource}" WHERE CAST("latitude" AS FLOAT) BETWEEN 43.647 AND 43.680 AND CAST("longitude" AS FLOAT) BETWEEN -79.417 AND -79.376 AND "{date}" < '2026-09-28' LIMIT 30000"""
    try:
        resp=requests.get(BASE+"datastore_search_sql",params={"sql":query},timeout=30)
        resp.raise_for_status()
        rows=resp.json()["result"]["records"]
        if len(rows)>=30000 or not rows: raise ValueError("Incomplete query")
        df=pd.DataFrame(rows)
    except (requests.RequestException,KeyError,ValueError):
        r=requests.get(BASE+"package_show",params={"id":slug},timeout=25);r.raise_for_status()
        url=next(x["url"] for x in r.json()["result"]["resources"] if x["id"]==bulk)
        df=pd.read_csv(url,usecols=cols,low_memory=False)
    for k in ["latitude","longitude"]: df[k]=pd.to_numeric(df[k],errors="coerce")
    df=df[df.latitude.between(43.647,43.680)&df.longitude.between(-79.417,-79.376)].copy()
    df[date]=pd.to_datetime(df[date],errors="coerce")
    df=df[df[date].between("2020-01-01","2026-09-27")].sort_values(date)
    if kind=="food":
        # Conservative name-based proxy. Current mobile addresses cannot establish historical stops.
        names=df.estName.fillna("")
        use=names.str.contains(r"restaurant|pizza|shawarma|grill|burger|sushi|noodle|ramen|bistro|kitchen|burrito|pasta|barbecue|fried chicken",case=False)
        df=df[use&~names.str.contains("truck|catering|vending",case=False)].drop_duplicates("estId",keep="last")
        df=df[["longitude","latitude",date]].drop_duplicates(["longitude","latitude"])
    else:
        for k in ["am_peak_vehicle","pm_peak_vehicle","total_heavy_pct"]: df[k]=pd.to_numeric(df[k],errors="coerce")
        df=df.dropna().drop_duplicates("centreline_id",keep="last")
        df=df[["longitude","latitude",date,"am_peak_vehicle","pm_peak_vehicle","total_heavy_pct"]]
    if df.empty: raise ValueError(kind+" is empty")
    df.to_csv(cache,index=False)
    return df


def local_features(d,sites,kind):
    target=np.column_stack(xy(d.lon,d.lat))
    sources=np.column_stack(xy(sites.longitude,sites.latitude))
    t=d.time
    h=t.dt.hour.to_numpy()+t.dt.minute.to_numpy()/60
    wind_index=t.dt.floor("h").dt.tz_localize("America/Toronto",ambiguous="NaT").dt.tz_convert("UTC")-pd.Timedelta(hours=1)
    env=environmental_table().reindex(wind_index)
    we,wn=env.wind_e.to_numpy(),env.wind_n.to_numpy()
    speed=np.hypot(we,wn)
    am=np.exp(-.5*((h-8)/1.5)**2); pm=np.exp(-.5*((h-17)/1.8)**2)
    meal=np.exp(-.5*((h-12.5)/1.4)**2)+np.exp(-.5*((h-18.5)/1.7)**2)
    result=[]
    for i in range(0,len(d),256):
        sl=slice(i,i+256);p=target[sl]
        dist=cdist(p,sources)
        dx=sources[None,:,0]-p[:,None,0];dy=sources[None,:,1]-p[:,None,1]
        align=(we[sl,None]*dx+wn[sl,None]*dy)/np.maximum(speed[sl,None]*dist,1)
        up=np.nan_to_num(np.maximum(align,0))
        kernel=np.exp(-dist/80)
        if kind=="food":
            count=kernel.sum(axis=1)
            result.append(np.column_stack([np.exp(-dist.min(axis=1)/50),np.log1p(count),np.log1p(count)*meal[sl],np.log1p((kernel*up).sum(axis=1))*meal[sl]]))
        else:
            a=sites.am_peak_vehicle.to_numpy()/1000;b=sites.pm_peak_vehicle.to_numpy()/1000
            volume=(a+b)/2
            weekday=(t.dt.dayofweek.to_numpy()[sl]<5)
            peak=(am[sl]*(kernel@a)+pm[sl]*(kernel@b))*weekday
            result.append(np.column_stack([np.log1p(kernel@volume),np.log1p(peak),np.log1p(kernel@(volume*sites.total_heavy_pct)),np.log1p((kernel*up)@volume)]))
    return np.vstack(result)


def vending_corridor(d):
    import shapely
    geom,names,_=roads()
    match=pd.Series(names).str.match(r"^(?:St[.]?|Saint) George (?:St(?:reet)?)[.]?$",case=False).to_numpy()
    xmin,ymin=xy(-79.406,43.659); xmax,ymax=xy(-79.387,43.6655)
    corridor=shapely.intersection(shapely.union_all(geom[match]),shapely.box(xmin,ymin,xmax,ymax))
    if corridor.is_empty: raise ValueError("Missing St George Street centreline: "+str(np.unique(names[pd.Series(names).str.contains("George",case=False).to_numpy()])[:30]))
    points=shapely.points(*xy(d.lon,d.lat))
    near=np.exp(-shapely.distance(points,corridor)/60.)
    lunch=np.exp(-.5*((d.time.dt.hour.to_numpy()+d.time.dt.minute.to_numpy()/60-12.5)/1.5)**2)
    return np.column_stack((near,near*lunch,near*lunch*(d.time.dt.dayofweek.to_numpy()<5))),corridor


def run():
    d=load_rows(DEV)
    food,traffic=source("food"),source("traffic")
    print("Sites",len(food),len(traffic),flush=True)
    a,b=local_features(d,food,"food"),local_features(d,traffic,"traffic")
    truck,corridor=vending_corridor(d)
    records=[]
    for scheme,groups in [("whole day",[[x] for x in DEV]),("three-date blocks",BLOCKS)]:
        for group in groups:
            train=~d.date.isin(group)
            test=~train & d.setting.isin(["Indoor","Outdoor"])
            if not test.any(): continue
            models={k:fit(d[train],s) for k,s in [("primary","station_spatial"),("fallback","spatial")]}
            original,_=predict_pair(models,d[test])
            for name,z in [("Original",None),("Restaurants",a),("Traffic",b),("Restaurants + traffic",np.column_stack((a,b))),("Truck corridor",truck),("All sources",np.column_stack((a,b,truck)))]:
                pred=original.copy()
                if z is not None:
                    outdoor=d.setting.eq("Outdoor").to_numpy()
                    for key,spec,covered in [("primary","station_spatial",d.background.notna()),("fallback","spatial",d.background.isna())]:
                        take=test & covered & outdoor
                        if not take.any(): continue
                        fill=models[key]["background_fill"]
                        X=features(d,spec,fill)
                        extra=z*outdoor[:,None]
                        XX=np.column_stack((X,extra))
                        m=Ridge(alpha=15,solver="cholesky").fit(XX[train],d.pm[train])
                        pred[take[test].to_numpy()]=np.maximum(0,m.predict(XX[take]))
                df=d[test].assign(pred=pred)
                for day,g in df.groupby("date"):
                    for label,q in [("both settings",g),("outdoor",g[g.setting=="Outdoor"])]:
                        if len(q): records.append(dict(split=scheme,model=name,subset=label,day=day,rmse=daily_metrics(q,q.pred.to_numpy())["rmse"]))
    scores=pd.DataFrame(records)
    scores.to_csv(HERE/"daily.csv",index=False)
    table=scores.groupby(["split","subset","model"]).rmse.mean().unstack()
    print(table.round(4).to_string(),flush=True)
    baseline=table.loc[("whole day","both settings"),"Original"]
    assert abs(baseline-3.23177194577)<1e-6
    fig,ax=plt.subplots(figsize=(7,6))
    geom,_,_=roads()
    for g in geom:
        for line in getattr(g,"geoms",[g]):
            if line.geom_type=="LineString": ax.plot(*line.xy,lw=.45,color="#c2c9ca",zorder=0)
    ox,oy=xy(d.loc[d.setting=="Outdoor","lon"],d.loc[d.setting=="Outdoor","lat"])
    ax.scatter(ox,oy,s=3,alpha=.18,color="#52786a",label="Outdoor sampling cells")
    ax.scatter(*xy(food.longitude,food.latitude),s=12,c="#bb530c",label="Restaurant proxy")
    ax.scatter(*xy(traffic.longitude,traffic.latitude),s=18,marker="x",c="#185183",label="Traffic count site")
    ax.set(xlim=(-1100,1150),ylim=(-1050,1000),aspect="equal",xlabel="Metres east of campus reference",ylabel="Metres north",title="Potential PM2.5 sources near St. George")
    from shapely import get_parts
    for j,line in enumerate(get_parts(corridor)):
        if line.geom_type=="LineString": ax.plot(*line.xy,color="#892e78",lw=2,label="Potential truck corridor" if j==0 else None)
    ax.legend(fontsize=8,loc="lower left",framealpha=1)
    fig.tight_layout();fig.savefig(HERE/"campus.png",dpi=160);plt.close(fig)

if __name__=="__main__": run()

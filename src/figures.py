"""Publication figures. Coordinates are plotted in local metres with north up."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import shapely
from scipy.spatial import cKDTree
from model import ROOT,WORK,RES,MODELS,add_station,read_station,predict_pair,xy,lonlat
from diagnostics import roads

FIG=ROOT/"report/figures"
INK="#182c3b"; TEAL="#087f7a"; GOLD="#b85b23"; GRAY="#59707b"; PALE="#d8e1e3"
CM=colors.LinearSegmentedColormap.from_list("pm",plt.cm.magma(np.linspace(.2,.78,120)))
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"text.color":INK,"axes.labelcolor":INK,
                     "xtick.color":GRAY,"ytick.color":GRAY,"axes.edgecolor":PALE,"axes.spines.top":False,
                     "axes.spines.right":False,"savefig.facecolor":"white","svg.fonttype":"none"})
XMAX=(-880,990);YMAX=(-800,710)


def finish(fig,name):
    FIG.mkdir(parents=True,exist_ok=True)
    fig.savefig(FIG/(name+".png"),dpi=185,bbox_inches="tight",pad_inches=.08)
    plt.close(fig)


def plot_roads(ax, paths, xmin=XMAX, ymin=YMAX):
    ax.add_collection(LineCollection(paths,colors="#c4cfd2",linewidths=.43,zorder=0))
    ax.set_xlim(xmin);ax.set_ylim(ymin);ax.set_aspect("equal");ax.set_facecolor("#f5f8f7")
    ax.set_xticks([]);ax.set_yticks([])
    for sp in ax.spines.values():sp.set_visible(False)


def scale(ax,length=250):
    x,y=ax.get_xlim(),ax.get_ylim();ax.plot([x[0]+45,x[0]+45+length],[y[0]+65]*2,c=INK,lw=1.2)
    ax.text(x[0]+45,y[0]+85,f"{length} m",fontsize=6)


def paired(s):
    fig,ax=plt.subplots(figsize=(8,2.2),layout="constrained")
    i=np.arange(len(s))
    ax.vlines(i,np.minimum(s["mean"],s.station),np.maximum(s["mean"],s.station),color="#9daeb6",lw=2.2)
    ax.scatter(i,s["mean"],c=TEAL,s=35,label="AirBeam session mean",zorder=3)
    ax.scatter(i,s.station,c=GOLD,marker="D",s=27,label="Downtown station, matched clock hours",zorder=3)
    ax.set_xticks(i,s.session);ax.set_ylabel("PM2.5 (µg/m³)");ax.set_ylim(0,11.5);ax.grid(axis="y",alpha=.22)
    ax.legend(loc="upper left",ncol=2,frameon=False,fontsize=8)
    finish(fig,"session_comparison")


def routes(p,s,paths):
    fig,axs=plt.subplots(3,3,figsize=(8.0,6.65),layout="constrained")
    norm=colors.Normalize(0,15,clip=True)
    for ax,r in zip(axs.flat,s.itertuples()):
        g=p[p.session_id==str(r.session_id)].sort_values("time")
        plot_roads(ax,paths)
        m=g.set_index("time").resample("10s").agg({"pm":"mean","lon":"mean","lat":"mean"}).dropna()
        ax.scatter(*xy(m.lon,m.lat),c=m.pm,cmap=CM,norm=norm,s=8,edgecolors="none",zorder=2)
        ax.scatter(*xy(g.lon.iloc[0],g.lat.iloc[0]),s=21,facecolors="none",edgecolors="#173e53",linewidths=1.2,zorder=4)
        ax.scatter(*xy(g.lon.iloc[-1],g.lat.iloc[-1]),s=18,marker="x",c="#173e53",lw=1,zorder=4)
        if r.session in ("S1","S7"):
            peak=g.loc[g.pm.idxmax()]
            ax.annotate("Peak",xy(peak.lon,peak.lat),xytext=(-24,-22),textcoords="offset points",
                        fontsize=7,color=INK,ha="center",arrowprops=dict(arrowstyle="->",lw=.8,color=INK),
                        bbox=dict(facecolor="white",alpha=.95,edgecolor="none",pad=1))
        if r.session in ("S8","S9"):
            stop=g.iloc[-1] if r.session=="S8" else g.iloc[0]
            ax.annotate("Robarts stop",xy(stop.lon,stop.lat),xytext=(-10,-12),textcoords="offset points",
                        fontsize=6,color=INK,ha="center",arrowprops=dict(arrowstyle="-",lw=.55,color=INK),
                        bbox=dict(facecolor="white",alpha=.85,edgecolor="none",pad=.5))
        ax.set_title(f"{r.session}  ·  Oct {int(r.date[-2:])}, {r.start[:5]}",loc="left",fontweight="bold",fontsize=8,pad=2)
    axs[0,0].annotate("N",xy=(.93,.94),xytext=(.93,.70),xycoords="axes fraction",ha="center",
                       va="center",fontsize=7,arrowprops=dict(arrowstyle="-|>",color=INK,lw=.8))
    scale(axs[0,0])
    cb=fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=CM),ax=axs,location="bottom",shrink=.62,aspect=50,pad=.025)
    cb.set_ticks([0,5,10,15],labels=["0","5","10","15+"]);cb.set_label("10-second mean PM2.5 (µg/m³)")
    finish(fig,"nine_routes")


def traces(p,s):
    fig,axs=plt.subplots(3,3,figsize=(8,4.65),sharex=True,sharey=True,layout="constrained")
    for ax,r in zip(axs.flat,s.itertuples()):
        g=p[p.session_id==str(r.session_id)].set_index("time").sort_index()
        t=g.resample("min").agg(pm=("pm","mean"),station=("same_hour","first")).dropna()
        xs=(t.index-t.index[0]).total_seconds()/60
        ax.plot(xs,t.pm,color=TEAL,lw=1.55)
        ax.step(xs,t.station,where="post",ls=(0,(3,2)),color=GOLD,lw=1.35)
        ax.set_title(f"{r.session}  ·  {r.start[:5]}",loc="left",fontsize=8,fontweight="bold",pad=2)
        ax.grid(axis="y",alpha=.22);ax.set_ylim(0,18);ax.set_xlim(0,38);ax.set_xticks([0,10,20,30]);ax.set_yticks([0,5,10,15])
    fig.supxlabel("Minutes from first recording minute",fontsize=8);fig.supylabel("PM2.5 (µg/m³)",fontsize=8)
    fig.legend(handles=[Line2D([0],[0],color=TEAL,label="AirBeam minute mean"),Line2D([0],[0],color=GOLD,ls="--",label="Station hour")],
               loc="outside upper right",ncol=2,frameon=False,fontsize=8)
    finish(fig,"nine_traces")


def campus_maps(c,paths):
    fig,axs=plt.subplots(1,3,figsize=(8.6,2.85),layout="constrained")
    for ax in axs:plot_roads(ax,paths)
    h=c.groupby(["gx","gy"],as_index=False).agg(pm=("pm","mean"),n=("n","sum"))
    z=axs[0].scatter(h.gx*50+25,h.gy*50+25,c=np.log10(h.n),cmap="cividis",s=8,marker="s",vmin=0,vmax=4)
    axs[0].set_title("A   Observed coverage",loc="left",fontsize=8,fontweight="bold")
    cb=fig.colorbar(z,ax=axs[0],location="bottom",pad=.06,shrink=.9,aspect=23)
    cb.set_ticks([0,1,2,3,4],labels=["1","10","100","1k","10k"]);cb.set_label("Readings per 50 m cell",fontsize=7)
    model=json.loads((MODELS/"campus.json").read_text());series=read_station()
    x,y=np.meshgrid(np.arange(-850,981,25),np.arange(-775,701,25));xx,yy=x.ravel(),y.ravel()
    dist=cKDTree(np.column_stack(xy(c.lon,c.lat))).query(np.c_[xx,yy])[0]
    from scipy.spatial import Delaunay
    support=(dist<=150)&(Delaunay(np.column_stack((h.gx*50+25,h.gy*50+25))).find_simplex(np.c_[xx,yy])>=0)
    lon,lat=lonlat(xx,yy)
    planes=[]
    for setting in ["Outdoor","Indoor"]:
        d=pd.DataFrame(dict(lon=lon,lat=lat,time=pd.Timestamp("2026-11-11 12:00"),setting=setting))
        val=predict_pair(model,add_station(d,series))[0];val[~support]=np.nan;planes.append(val.reshape(x.shape))
    lo,hi=np.floor(np.nanmin(planes)),np.ceil(np.nanmax(planes))
    norm=colors.Normalize(lo,max(hi,lo+1))
    for ax,plane,title in zip(axs[1:],planes,["B   Predicted outdoors","C   Predicted indoors"]):
        ax.pcolormesh(x,y,plane,cmap=CM,norm=norm,shading="nearest",zorder=1,alpha=.88)
        ax.set_title(title,loc="left",fontsize=8,fontweight="bold")
    cb=fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=CM),ax=list(axs[1:]),location="bottom",shrink=.7,aspect=38,pad=.06)
    cb.set_label("Predicted PM2.5 (µg/m³)",fontsize=7)
    scale(axs[0])
    finish(fig,"campus_maps")


def held_errors():
    d=pd.read_csv(RES/"validation_folds.csv")
    d=d[(d.task=="campus_later_days")&(d.subset=="labelled")]
    fig,(ax,var)=plt.subplots(1,2,figsize=(8.4,2.65),layout="constrained",width_ratios=[1.45,1])
    dates=sorted(d.fold.unique())
    i=np.arange(len(dates))
    for spec,color,marker,label,off in [("mean","#768b99","s","Mean",-.19),
            ("station_context",GOLD,"D","Station + time + setting",0),
            ("station_spatial",TEAL,"o","Add location",.19)]:
        vals=d[d.model==spec].set_index("fold").loc[dates,"rmse"]
        ax.scatter(i+off,vals,color=color,marker=marker,s=29,label=label,zorder=3)
    ax.set_title("A   Error by date",loc="left",fontweight="bold",fontsize=9,pad=8)
    ax.set_xticks(i,[str(int(v[-2:])) for v in dates])
    ax.set_ylim(bottom=0)
    ax.set_xlabel("November 2026")
    ax.set_ylabel("RMSE (µg/m³)")
    ax.grid(axis="y",alpha=.22)
    ax.legend(loc="lower left",fontsize=7.4,frameon=False,handletextpad=.35)
    v=pd.read_csv(RES/"residual_variogram.csv")
    mid=(v.from_m+v.to_m)/2
    var.hlines(v.semivariance,v.from_m,v.to_m,color="#84b4b0",lw=2)
    var.scatter(mid,v.semivariance,color=TEAL,s=28,zorder=3)
    var.set_title("B   Residual semivariance",loc="left",fontweight="bold",fontsize=9,pad=8)
    var.set(xlim=(0,1000),ylim=(0,12),xticks=[0,250,500,750,1000],yticks=[0,3,6,9,12])
    var.set_xlabel("Distance between cells (m)")
    var.set_ylabel("Semivariance (µg/m³)²")
    var.grid(axis="y",alpha=.22)
    finish(fig,"held_days")


def run():
    p=pd.read_pickle(WORK/"personal.pkl");c=pd.read_pickle(WORK/"campus_bins.pkl")
    s=pd.read_csv(RES/"sessions.csv",dtype={"session_id":str})
    geom,_,kind=roads()
    paths=[np.asarray(line.coords)[:,:2] for g in geom[np.isin(kind,["Local","Major Arterial","Minor Arterial","Collector"])]
           for line in shapely.get_parts(g) if line.geom_type=="LineString"]
    paired(s);routes(p,s,paths);traces(p,s);campus_maps(c,paths);held_errors()
    print("Rendered five figures",flush=True)


if __name__=="__main__":run()

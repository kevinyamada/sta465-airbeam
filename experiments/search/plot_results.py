"""Plot the later-day comparison and development-only weather tests."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent


def run():
    dates=pd.read_csv(HERE/"holdout_by_day.csv").query("subset=='labelled'").pivot(index="day",columns="model",values="rmse")
    wx=pd.read_csv(HERE/"weather_ablation.csv").query("subset=='labelled'").pivot(index="weather_group",columns="learner",values="change")
    order=["temperature","temperature_history","humidity","wind","rain_pressure","all_weather"]
    values=wx.loc[order,["ridge","extra","lightgbm"]].to_numpy()
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.labelcolor":"#2C3942","text.color":"#172D38","xtick.color":"#42545B","ytick.color":"#31464E"})
    fig,(left,right)=plt.subplots(1,2,figsize=(11.5,5.4),gridspec_kw={"width_ratios":[1.15,1]})
    fig.subplots_adjust(left=.10,right=.98,top=.78,bottom=.19,wspace=.60)
    fig.suptitle("Campus PM2.5 prediction",x=.045,y=.97,ha="left",weight="bold",fontsize=19)
    left.set_title("Seven later sampling dates",loc="left",weight="bold",fontsize=12,pad=12)
    pos=np.arange(len(dates))
    for y,(a,b) in enumerate(zip(dates.original,dates.searched)):
        left.plot([a,b],[y,y],c="#A6AFB1",lw=2,zorder=1)
    left.scatter(dates.original,pos,s=47,c="#184E69",zorder=3,label="Original model")
    left.scatter(dates.searched,pos,s=52,c="#CE6835",marker="D",zorder=3,label="Ensemble")
    left.set_yticks(pos,[pd.Timestamp(d).strftime("%b %d") for d in dates.index])
    left.set_ylim(len(dates)-.55,-.55);left.set_xlim(1.35,4.95)
    left.set_xlabel("Daily RMSE (µg/m³), lower is better",labelpad=9)
    left.grid(axis="x",color="#E6EBED");left.set_axisbelow(True);left.spines[["left","bottom"]].set_color("#B9C3C6")
    left.tick_params(axis="y",length=0,pad=8)
    left.legend(loc="upper left",bbox_to_anchor=(-.03,-.20),frameon=False,ncol=2,fontsize=9,columnspacing=1.)
    right.set_title("Weather tests on development dates",loc="left",weight="bold",fontsize=12,pad=12)
    right.imshow(values,aspect="auto",cmap="RdBu_r",norm=TwoSlopeNorm(vmin=-.23,vcenter=0,vmax=.23))
    right.set_yticks(range(6),["Temperature","Temp. + 6 h history","Humidity","Wind","Rain + pressure","All weather"])
    right.set_xticks(range(3),["Ridge","Extra Trees","LightGBM"])
    right.tick_params(length=0,pad=6)
    for i in range(6):
        for j in range(3):
            right.text(j,i,f"{values[i,j]:+.2f}",ha="center",va="center",weight="bold",
                       color=("white" if abs(values[i,j])>.115 else "#192B36"),fontsize=10)
    for spine in right.spines.values():
        spine.set_visible(False)
    right.set_xlabel("Change in RMSE (µg/m³)\nNegative values favour adding the weather feature.",labelpad=10,fontsize=9)
    fig.savefig(HERE/"validation.png",dpi=170,facecolor="white")
    plt.close(fig)
    print("Wrote validation.png",flush=True)


if __name__=="__main__":
    run()

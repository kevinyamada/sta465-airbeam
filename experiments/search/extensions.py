"""Additive splines and regression with a past-day spatial residual smoother."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import SplineTransformer, StandardScaler

from estimators import CampusModel as BaseModel, Spec, catalog as base_catalog, sample_weights
from predictors import anchors, columns


def catalog():
    specs=base_catalog()
    for profile in ["spatial","history","temp","weather"]:
        for anchor,scheme,pen,log in [("absolute","balanced",150,False),("smoothed","balanced",350,False),
                                      ("setting","dates",800,False),("smoothed","dates",300,True)]:
            s=Spec("spline",profile,anchor,scheme,pen,0,log)
            specs[s.name]=s
    for profile in ["minimal","spatial","temp"]:
        for p in (2,6,14):
            for anchor in ("city","smoothed"):
                s=Spec("past_spatial",profile,anchor,"balanced",p)
                specs[s.name]=s
    return specs


class CampusModel(BaseModel):
    def fit(self,rows,features):
        s=self.spec
        if s.family=="spline":
            self.cols=columns(s.profile)
            self.fill=features[self.cols].median().fillna(0).to_numpy()
            values=features[self.cols].to_numpy()
            values=np.where(np.isfinite(values),values,self.fill)
            w=sample_weights(rows,s.weight)
            self.std=StandardScaler().fit(values,sample_weight=w)
            x=np.clip(self.std.transform(values),-8,8)
            self.smooth=[i for i in range(x.shape[1]) if len(np.unique(x[:,i]))>6 and x[:,i].std()>.01]
            self.spline=SplineTransformer(n_knots=5,degree=3,include_bias=False,extrapolation="constant").fit(x[:,self.smooth])
            y=rows.pm.to_numpy()
            anchor=anchors(features,s.anchor)
            y=np.log1p(y)-np.log1p(anchor) if s.log else y-anchor
            self.est=Ridge(alpha=s.param,solver="cholesky").fit(self.spline_features(x,features),y,sample_weight=w)
        elif s.family=="past_spatial":
            self.base=BaseModel(Spec("ridge",s.profile,s.anchor,"balanced",300,300)).fit(rows,features)
            residual=rows.pm.to_numpy()-self.base.predict(rows,features)
            g=pd.DataFrame(dict(day=rows.time.to_numpy().astype("datetime64[D]").astype(int),setting=rows.setting.to_numpy(),
                 bx=np.floor(features.x.to_numpy()*5),by=np.floor(features.y.to_numpy()*5),slot=rows.time.dt.hour.to_numpy()//4,
                 x=features.x.to_numpy(),y=features.y.to_numpy(),effect=np.clip(residual,-20,20)))
            g=g.groupby(["day","setting","bx","by","slot"],as_index=False)[["x","y","effect"]].mean()
            # Equal total prior mass per day and setting prevents high-frequency walks from dominating.
            self.days=g.day.to_numpy();self.group=g.setting.to_numpy()
            self.px=g.x.to_numpy();self.py=g.y.to_numpy();self.phase=(g.slot.to_numpy()*4+2)*np.pi/12
            self.mass=1/g.groupby(["day","setting"]).effect.transform("size").to_numpy()
            self.effect=g.effect.to_numpy()
        else:
            return super().fit(rows,features)
        return self

    def spline_features(self,x,f):
        z=self.spline.transform(x[:,self.smooth])
        return np.column_stack((x,z*4,z*2*f.indoor.to_numpy()[:,None],z*2*f.outdoor.to_numpy()[:,None]))

    def predict(self,rows,features):
        s=self.spec
        if s.family=="spline":
            values=features[self.cols].to_numpy()
            x=np.clip(self.std.transform(np.where(np.isfinite(values),values,self.fill)),-8,8)
            effect=self.est.predict(self.spline_features(x,features))
            anchor=anchors(features,s.anchor)
            result=np.expm1(np.minimum(np.log1p(anchor)+effect,8)) if s.log else anchor+effect
        elif s.family=="past_spatial":
            result=self.base.predict(rows,features)
            days=rows.time.to_numpy().astype("datetime64[D]").astype(int)
            hour=(rows.time.dt.hour.to_numpy()+rows.time.dt.minute.to_numpy()/60)*np.pi/12
            x,y=features.x.to_numpy(),features.y.to_numpy()
            label=rows.setting.to_numpy()
            bandwidth={2:.55,6:1.,14:1.7}[s.param]
            for start in range(0,len(rows),128):
                ix=slice(start,start+128)
                age=days[ix,None]-self.days
                earlier=age>=1
                spatial=(x[ix,None]-self.px)**2+(y[ix,None]-self.py)**2
                hourly=.65+.35*np.cos(hour[ix,None]-self.phase)
                match=np.where(label[ix,None]==self.group,1.,np.where(self.group=="Unknown",.20,.06))
                w=earlier*np.exp(-np.maximum(age,0)/s.param-spatial/(2*bandwidth**2))*hourly*match*self.mass
                result[ix]+=(w@self.effect)/(.5+w.sum(axis=1))
        else:
            return super().predict(rows,features)
        return np.maximum(result,0)

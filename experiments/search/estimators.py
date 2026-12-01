"""Candidate models and the search grid. Each fit sees only its training dates."""
from dataclasses import asdict, dataclass
import warnings

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.kernel_approximation import RBFSampler
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from predictors import anchors, columns
from candidate import apply_arm, fit_arm
from model import fit, predict_pair


@dataclass(frozen=True)
class Spec:
    family: str
    profile: str = "spatial"
    anchor: str = "absolute"
    weight: str = "cells"
    param: int = 0
    scale: int = 0
    log: bool = False

    @property
    def name(self):
        return "_".join(map(str,(self.family,self.profile,self.anchor,self.weight,self.param,self.scale,int(self.log))))


def catalog():
    specs = [Spec("original"),Spec("routed")]
    for a in ["downtown","city","smoothed","setting"]:
        specs.append(Spec("background","minimal",a))
    for profile in ["minimal","spatial","history","temp","weather"]:
        for scale in ([0] if profile=="minimal" else [0,300]):
            for a,w,p,log in [
                ("absolute","cells",30,False),("absolute","dates",160,False),("absolute","balanced",650,False),
                ("city","balanced",60,False),("smoothed","balanced",260,False),("setting","dates",900,False),
                ("setting","known",450,False),("setting","balanced",200,True),("smoothed","dates",900,True)]:
                specs.append(Spec("ridge",profile,a,w,p,scale,log))
        for scale in [0,140,600]:
            specs.append(Spec("huber",profile,"smoothed","dates",240,scale))
    for family in ["fourier","neighbors"]:
        for profile in (["spatial","temp","history"] if family=="fourier" else ["nearest","spatial","temp"]):
            for a in ["absolute","smoothed","setting"]:
                for p in ([40,250] if family=="fourier" else [32,160]):
                    specs.append(Spec(family,profile,a,"balanced",p))
    for family in ["forest","extra","hist","lightgbm","xgboost","catboost"]:
        for profile in ["spatial","history","temp","weather"]:
            for a,w,p,log in [("absolute","cells",0,False),("smoothed","balanced",1,False),
                              ("setting","dates",0,True),("city","known",1,False)]:
                specs.append(Spec(family,profile,a,w,p,0,log))
    if len(set(s.name for s in specs))!=len(specs):
        raise ValueError("Duplicate model configuration")
    return {s.name:s for s in specs}


def sample_weights(rows, scheme):
    if scheme=="cells":
        return np.ones(len(rows))
    known=rows.setting.isin(["Indoor","Outdoor"]).to_numpy()
    counts=rows.groupby("date").date.transform("size").to_numpy(dtype=float)
    if scheme=="balanced":
        weight=np.where(known,1.,.35)/np.sqrt(counts)
    else:
        multiplier=.18 if scheme=="dates" else 0.
        weight=np.where(known,1.,multiplier)
        total=pd.Series(weight).groupby(rows.date.to_numpy()).transform("sum").to_numpy()
        weight=weight/np.maximum(total,1)
    return weight/max(weight.mean(),1e-12)


def tree_estimator(family,p):
    if family in ("forest","extra"):
        cls=RandomForestRegressor if family=="forest" else ExtraTreesRegressor
        return cls(n_estimators=48,min_samples_leaf=[16,60][p],max_depth=[9,6][p],
                   max_features=.75,bootstrap=True,max_samples=.65,random_state=465,n_jobs=1)
    if family=="hist":
        return HistGradientBoostingRegressor(max_iter=[80,120][p],max_leaf_nodes=[7,15][p],
            learning_rate=[.05,.035][p],min_samples_leaf=45,l2_regularization=10,early_stopping=False,random_state=465)
    if family=="lightgbm":
        from lightgbm import LGBMRegressor
        return LGBMRegressor(n_estimators=[75,130][p],num_leaves=[7,15][p],learning_rate=.045,
            min_child_samples=55,reg_lambda=15,verbosity=-1,n_jobs=1,random_state=465,force_col_wise=True)
    if family=="xgboost":
        from xgboost import XGBRegressor
        return XGBRegressor(n_estimators=[75,125][p],max_depth=[2,4][p],learning_rate=.05,min_child_weight=30,
            reg_lambda=18,subsample=.85,colsample_bytree=.8,tree_method="hist",n_jobs=1,random_state=465)
    from catboost import CatBoostRegressor
    return CatBoostRegressor(iterations=[90,140][p],depth=[3,5][p],learning_rate=.04,l2_leaf_reg=15,
        thread_count=1,random_seed=465,verbose=False,allow_writing_files=False)


class CampusModel:
    def __init__(self,spec):
        self.spec=spec

    def fit(self,rows,features):
        s=self.spec
        if s.family in ("original","routed"):
            self.base=dict(primary=fit(rows,"station_spatial"),fallback=fit(rows,"spatial"))
            if s.family=="routed":
                self.regional=fit_arm(rows.assign(regional=features.region1.to_numpy()),"regional","station_spatial")
            return self
        if s.family=="background":
            return self
        w=sample_weights(rows,s.weight)
        keep=w>0
        f=features.loc[keep]
        w=w[keep]
        self.cols=columns(s.profile,s.scale)
        data=f[self.cols]
        self.fill=data.median().fillna(0).to_numpy()
        X=np.where(data.notna(),data,self.fill).astype(float)
        self.std=StandardScaler().fit(X,sample_weight=w)
        X=np.clip(self.std.transform(X),-12,12)
        y=rows.pm.to_numpy()[keep]
        anchor=anchors(f,s.anchor)
        target=np.log1p(y)-np.log1p(anchor) if s.log else y-anchor
        if s.family=="neighbors":
            self.index=cKDTree(X)
            self.responses=target
            self.weights=w
        elif s.family in ("ridge","huber","fourier"):
            if s.family=="fourier":
                self.kernel=RBFSampler(gamma=.8/max(1,X.shape[1]),n_components=112,random_state=465).fit(X)
                X=np.column_stack((X,8*self.kernel.transform(X)))
            self.est=Ridge(alpha=s.param,solver="cholesky").fit(X,target,sample_weight=w)
            if s.family=="huber":
                for _ in range(3):
                    resid=np.abs(target-self.est.predict(X))
                    self.est.fit(X,target,sample_weight=w*np.minimum(1,3/np.maximum(resid,1e-8)))
        else:
            self.est=tree_estimator(s.family,s.param)
            self.est.fit(X,target,sample_weight=w)
        return self

    def predict(self,rows,features):
        s=self.spec
        if s.family in ("original","routed"):
            result,_=predict_pair(self.base,rows)
            if s.family=="routed":
                use=rows.setting.eq("Outdoor").to_numpy() & features.region1.notna().to_numpy()
                if use.any():
                    regional=rows.assign(regional=features.region1.to_numpy())
                    result[use]=apply_arm(self.regional,regional.loc[use])
            return result
        anchor=anchors(features,s.anchor)
        if s.family=="background":
            return anchor
        data=features[self.cols]
        X=np.where(data.notna(),data,self.fill).astype(float)
        X=np.clip(self.std.transform(X),-12,12)
        if s.family=="neighbors":
            dist,ix=self.index.query(X,k=min(s.param,len(self.responses)),workers=1)
            weight=self.weights[ix]/(.3+dist)**2
            effect=np.sum(weight*self.responses[ix],axis=1)/np.maximum(weight.sum(axis=1),1e-10)
            if s.anchor!="absolute":
                effect*=.8
        else:
            if s.family=="fourier":
                X=np.column_stack((X,8*self.kernel.transform(X)))
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore",message="X does not have valid feature names")
                effect=self.est.predict(X)
        result=np.expm1(np.minimum(np.log1p(anchor)+effect,8)) if s.log else anchor+effect
        return np.maximum(result,0)

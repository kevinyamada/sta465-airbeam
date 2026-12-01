"""Fit candidate blending recipes solely to out-of-fold development predictions."""
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from extensions import catalog
from integrity import fingerprint as digest
from search import BLOCKS, DEV, HERE, TEST, daily_metrics, finalists, load_rows, path_for, write_json


@dataclass(frozen=True)
class Recipe:
    method: str
    n: int=1
    diverse: bool=False
    penalty: float=0.
    split: float=0.
    protect: float=0.


def recipes():
    result=[Recipe("original"),Recipe("routed"),Recipe("best")]
    for n in (2,4,8):
        for diverse in (False,True):
            result.append(Recipe("mean",n,diverse))
            for penalty in (.1,1.):
                for split in (0.,.5,1.):
                    result.append(Recipe("stack",n,diverse,penalty,split))
        for protect in (.25,.5,.75):
            result.append(Recipe("mean",n,True,protect=protect))
    return result


def group_moments(pred,y,group,mask):
    resid=pred-y[:,None]
    return np.stack([resid[ix].T@resid[ix]/ix.sum() for key in np.unique(group[mask])
                     if (ix:=(group==key)&mask).any()])


def optimize(G,strength):
    k=G.shape[-1]
    init=np.full(k,1/k)
    if k==1:
        return init
    def loss(w):
        Gw=np.einsum("dij,j->di",G,w)
        norms=np.sqrt(np.maximum(Gw@w,1e-12))
        penalty=strength*np.sum((w-init)**2)
        gradient=(Gw/norms[:,None]).mean(axis=0)+2*strength*(w-init)
        return norms.mean()+penalty,gradient
    opt=minimize(loss,init,jac=True,method="SLSQP",bounds=[(0,1)]*k,
                 constraints=[dict(type="eq",fun=lambda v:v.sum()-1,jac=lambda v:np.ones(k))],
                 options=dict(maxiter=100,ftol=1e-10))
    if not opt.success:
        raise ValueError("Convex blend did not converge: "+opt.message)
    w=np.maximum(opt.x,0.)
    return w/w.sum()


def weights(recipe,moments,names,specs):
    def get_one(label):
        return next(i for i,name in enumerate(names) if specs[name].family==label)
    def fit_for(G):
        w=np.zeros(len(names))
        if recipe.method in ("original","routed"):
            w[get_one(recipe.method)]=1
            return w
        ranking=np.argsort(np.sqrt(np.maximum(0,np.diagonal(G,axis1=1,axis2=2))).mean(axis=0),kind="stable")
        indices=[]
        used=set()
        for j in ranking:
            family=specs[names[j]].family
            if recipe.diverse and family in used:
                continue
            indices.append(j);used.add(family)
            if len(indices)==recipe.n:
                break
        if recipe.method in ("best","mean"):
            w[indices]=1/len(indices)
        else:
            w[indices]=optimize(G[:,indices][:,:,indices],recipe.penalty)
        if recipe.protect:
            w*=1-recipe.protect
            w[get_one("routed")]+=recipe.protect
        return w
    common=fit_for(moments["all"])
    result={"Unknown":common}
    for setting in ("Indoor","Outdoor"):
        result[setting]=(1-recipe.split)*common+recipe.split*fit_for(moments[setting]) if recipe.split else common
    return result


def apply_matrix(pred,settings,w):
    output=np.empty(len(pred))
    for setting in ("Indoor","Outdoor","Unknown"):
        subset=settings==setting
        if subset.any():
            output[subset]=pred[subset]@w[setting]
    return output


def sparse(w,names):
    return {setting:{names[i]:float(v/row[row>1e-8].sum()) for i,v in enumerate(row) if v>1e-8}
            for setting,row in w.items()}


def lock():
    if (HERE/"holdout.json").exists():
        raise ValueError("The later-date comparison already exists for this frozen search")
    names=finalists()
    specs=catalog()
    rows=load_rows(DEV)
    r=rows[rows.setting.isin(["Indoor","Outdoor"])].reset_index(drop=True)
    phases=["screen","finalists"]
    pred=np.vstack([np.column_stack([np.load(path_for(phase)/(n+".npy"),allow_pickle=False) for n in names])
                    for phase in phases])
    dates=np.tile(r.date.to_numpy(),2)
    setting=np.tile(r.setting.to_numpy(),2)
    y=np.tile(r.pm.to_numpy(),2)
    group=np.concatenate([phase+"_"+r.date.to_numpy(dtype=str) for phase in phases])
    def moments(ix):
        return {k:group_moments(pred,y,group,ix&(np.ones(len(ix),bool) if k=="all" else setting==k))
                for k in ("all","Indoor","Outdoor")}
    folds=[]
    for block in BLOCKS:
        check=np.isin(dates,block)
        if check.any():
            folds.append((check,moments(~check)))
    all_moments=moments(np.ones(len(y),bool))
    schema=recipes()
    records=[]
    for i,recipe in enumerate(schema):
        held=np.full(len(y),np.nan)
        for check,train_moments in folds:
            fitted=weights(recipe,train_moments,names,specs)
            held[check]=apply_matrix(pred[check],setting[check],fitted)
        if not np.isfinite(held).all():
            raise ValueError("Missing meta-validation predictions")
        a=daily_metrics(r,held[:len(r)])
        b=daily_metrics(r,held[len(r):])
        records.append(dict(recipe=i,**asdict(recipe),blocked_rmse=a["rmse"],one_day_rmse=b["rmse"],
                            selection_rmse=(a["rmse"]+b["rmse"])/2))
    ranked=pd.DataFrame(records).sort_values(["selection_rmse","recipe"])
    ranked.to_csv(HERE/"ensemble_scores.csv",index=False)
    row=ranked.iloc[0]
    winner=schema[int(row.recipe)]
    w=sparse(weights(winner,all_moments,names,specs),names)
    members=sorted({n for group_weights in w.values() for n in group_weights})
    locked={"criterion":"mean of blocked and leave-one-day-out macro daily RMSE; blend rules cross-fitted by date block",
            "recipe":asdict(winner),"recipe_index":int(row.recipe),"selection_rmse":float(row.selection_rmse),
            "weights":w,"members":{n:asdict(specs[n]) for n in members},"development_dates":DEV,
            "excluded_later_dates":TEST,"number_screened":len(specs),"number_finalists":len(names),
            "number_blending_recipes":len(schema),"code_sha256":{f:digest(HERE/f) for f in
              ["predictors.py","estimators.py","extensions.py","search.py","ensembles.py","finish.py","weather_source.py","integrity.py","weather_hours.csv"]}}
    target=HERE/"locked_model.json"
    if target.exists():
        import json
        previous=json.loads(target.read_text())
        if locked!=previous:
            raise ValueError("Existing frozen recipe differs")
    write_json(target,locked)
    print(ranked.head(8).to_string(index=False),flush=True)
    print("Frozen",target.name,digest(target),"with",len(members),"members",flush=True)

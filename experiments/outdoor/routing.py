"""Evaluate a setting-specific use of independent stations with nested whole-day validation."""
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from compare import HERE, ROOT, RNG_SEED, add_predictors, extended_predict
from model import fit, predict, save_json


def score_pair(training, evaluation):
    spatial = predict(fit(training,"spatial"),evaluation)
    baseline = spatial.copy()
    covered = evaluation.background.notna().to_numpy()
    if covered.any():
        baseline[covered] = predict(fit(training,"station_spatial"),evaluation.loc[covered])
    outdoor = evaluation.setting.eq("Outdoor").to_numpy()
    routed = baseline.copy()
    if outdoor.any():
        regional = extended_predict(training,evaluation.loc[outdoor],"regional",spatial[outdoor])
        routed[outdoor] = regional
    return evaluation[["date","setting","pm"]].assign(downtown=baseline,outdoor_regional=routed)


def rmse(frame, name):
    return float(np.sqrt(np.mean(np.square(frame[name]-frame.pm))))


def run():
    plan = json.loads((ROOT/"results/model_selection.json").read_text())
    dates = plan["development_days"]
    raw = pd.read_pickle(ROOT/"data/work/campus_bins.pkl")
    d = add_predictors(raw.loc[raw.date.isin(dates)])
    del raw
    labelled = d[d.setting.isin(["Outdoor","Indoor"])]
    days = sorted(labelled.date.unique())
    if max(days) >= min(plan["test_days"]) or len(days)!=19:
        raise ValueError("Unexpected development scoring dates")
    inner = {day:[] for day in days}
    # One fit serves both hold-two-days-out directions. The outer date can enter neither
    # the inner fit nor its selection score. Other development dates supply training.
    for a,b in combinations(days,2):
        h = [a,b]
        predictions = score_pair(d[~d.date.isin(h)],labelled[labelled.date.isin(h)])
        for outer,inner_day in ((a,b),(b,a)):
            test = predictions[predictions.date==inner_day]
            inner[outer].append(rmse(test,"outdoor_regional")-rmse(test,"downtown"))
    results = []
    for day in days:
        if len(inner[day])!=len(days)-1:
            raise ValueError("Missing inner fold")
        difference = float(np.mean(inner[day]))
        arm = "outdoor_regional" if difference < 0 else "downtown"
        test = score_pair(d[d.date!=day],labelled[labelled.date==day])
        for subset,part in (("labelled",test),("outdoor",test[test.setting=="Outdoor"]),
                            ("indoor",test[test.setting=="Indoor"])):
            if part.empty:
                continue
            results.append(dict(day=day,subset=subset,chosen_from_other_days=arm,
                         inner_change_in_rmse=difference,cells=len(part),
                         downtown=rmse(part,"downtown"),outdoor_regional=rmse(part,"outdoor_regional"),
                         nested=rmse(part,arm),
                         downtown_mae=float(np.mean(np.abs(part.downtown-part.pm))),
                         nested_mae=float(np.mean(np.abs(part[arm]-part.pm)))))
    folds = pd.DataFrame(results)
    check = pd.read_csv(HERE/"fold_scores.csv").query("arm=='downtown'")
    reproduced = folds.merge(check,on=["day","subset"],how="outer",validate="one_to_one",indicator=True)
    if not reproduced._merge.eq("both").all() or not np.allclose(reproduced.downtown,reproduced.rmse,atol=1e-8,rtol=0):
        raise ValueError("Station baseline did not reproduce")
    folds.to_csv(HERE/"routing_folds.csv",index=False)
    summary = {}
    for name,f in folds.groupby("subset"):
        diff = (f.nested-f.downtown).to_numpy()
        rng = np.random.default_rng(RNG_SEED)
        boot = rng.choice(diff,size=(20000,len(diff)),replace=True).mean(axis=1)
        summary[name] = {"days":len(f),"cells":int(f.cells.sum()),
            "downtown_rmse":float(f.downtown.mean()),"fixed_routing_rmse":float(f.outdoor_regional.mean()),
            "nested_rmse":float(f.nested.mean()),"nested_minus_downtown":float(diff.mean()),
            "paired_interval_95":np.quantile(boot,[.025,.975]).tolist(),
            "days_improved":int((diff < -1e-10).sum()),"days_tied":int((np.abs(diff)<=1e-10).sum()),
            "outer_folds_selecting_regional_for_outdoor":int((f.chosen_from_other_days=="outdoor_regional").sum()),
            "downtown_mae":float(f.downtown_mae.mean()),"nested_mae":float(f.nested_mae.mean())}
    save_json(HERE/"routing_summary.json",summary)
    print(json.dumps(summary,indent=2),flush=True)


if __name__=="__main__":
    run()

"""Compare public background measurements on the original whole-day development folds."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from sklearn.linear_model import Ridge

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from diagnostics import roads
from model import features, fit, predict, read_station, save_json, xy
from inputs import STATIONS, REFERENCE

WEATHER = {"temp_c":10., "rh_pct":20., "wind_kmh":10.}
ARMS = ("downtown", "regional", "regional_weather", "downtown_roads")
RNG_SEED = 465


def regional_hours():
    return pd.concat({i:read_station(REFERENCE/f"pm25_{i}.csv") for i in STATIONS},axis=1)


def add_regional(d, hours):
    previous = d.time.dt.floor("h") - pd.Timedelta(hours=1)
    median = hours.median(axis=1).where(hours.count(axis=1) >= 2)
    return d.assign(regional=previous.map(median))


def add_predictors(frame):
    d = add_regional(frame,regional_hours())
    previous = d.time.dt.floor("h") - pd.Timedelta(hours=1)
    weather = pd.read_csv(REFERENCE/"weather.csv")
    weather.index = pd.to_datetime(weather.hour_utc,utc=True)
    if not weather.index.is_unique:
        raise ValueError("Weather timestamps must be unique")
    utc = previous.dt.tz_localize("America/Toronto",ambiguous="NaT",nonexistent="NaT").dt.tz_convert("UTC")
    for name in WEATHER:
        d[name] = utc.map(weather[name])
    geom,_,kind = roads()
    arterial = shapely.STRtree(geom[np.isin(kind,["Major Arterial","Minor Arterial"])])
    points = shapely.points(*xy(d.lon,d.lat))
    ids,dist = arterial.query_nearest(points,return_distance=True,all_matches=False)
    if not np.array_equal(ids[0], np.arange(len(d))):
        raise ValueError("Unable to match every cell to a public arterial centreline")
    d["road_proximity"] = np.exp(-dist/75.)
    return d


def prepare_arm(d, arm):
    p = d.copy()
    if arm in ("regional", "regional_weather"):
        p["downtown_missing"] = p.background.isna().astype(float)
        p["background"] = p.background.fillna(p.regional)
    return p


def design(d, spec, centre, weather_centres, arm):
    parts = [features(d,spec,centre)]
    outdoor = d.setting.eq("Outdoor").to_numpy()
    if arm in ("regional","regional_weather"):
        # Difference between the regional median and local station, scaled in units of 5 ug/m3.
        contrast = ((d.regional - d.background)/5.).fillna(0).to_numpy()
        parts.extend([contrast,contrast*outdoor,d.downtown_missing,d.regional.isna().astype(float)])
    if arm == "regional_weather":
        for name,scale in WEATHER.items():
            scaled = (d[name] - weather_centres[name])/scale
            parts.extend([scaled.fillna(0),scaled.isna().astype(float)])
    if arm == "downtown_roads":
        parts.extend([d.road_proximity,d.road_proximity*outdoor])
    return np.column_stack(parts)


def fit_arm(train,arm,spec):
    train = prepare_arm(train,arm)
    centre = train.background.median()
    centre = float(centre) if pd.notna(centre) else 0.
    wc = train[list(WEATHER)].median().fillna(0).to_dict() if arm=="regional_weather" else {}
    est = Ridge(alpha=15.,solver="cholesky")
    est.fit(design(train,spec,centre,wc,arm),train.pm)
    return dict(arm=arm,spec=spec,centre=centre,weather_centres=wc,
                intercept=float(est.intercept_),weights=est.coef_.tolist())


def apply_arm(model,test):
    test = prepare_arm(test,model["arm"])
    x = design(test,model["spec"],model["centre"],model["weather_centres"],model["arm"])
    return np.maximum(0,x@np.asarray(model["weights"])+model["intercept"])


def extended_predict(train,test,arm,spatial):
    values = spatial.copy()
    has_bg = prepare_arm(test,arm).background.notna().to_numpy()
    if has_bg.any():
        values[has_bg] = apply_arm(fit_arm(train,arm,"station_spatial"),test.loc[has_bg])
    if arm=="downtown_roads" and (~has_bg).any():
        values[~has_bg] = apply_arm(fit_arm(train,arm,"spatial"),test.loc[~has_bg])
    return values


def summarize(fold):
    summaries = []
    for subset, part in fold.groupby("subset"):
        rmse = part.pivot(index="day",columns="arm",values="rmse")
        for arm in ARMS:
            diff = (rmse[arm]-rmse["downtown"]).to_numpy()
            rng = np.random.default_rng(RNG_SEED)
            boot = rng.choice(diff,size=(20000,len(diff)),replace=True).mean(axis=1)
            group = part[part.arm==arm]
            summaries.append(dict(subset=subset,arm=arm,days=len(diff),cells=int(group.cells.sum()),
                 rmse=float(rmse[arm].mean()),mae=float(group.mae.mean()),
                 change_in_rmse=float(diff.mean()),lower_95=float(np.quantile(boot,.025)),
                 upper_95=float(np.quantile(boot,.975)),days_with_lower_rmse=int((diff < -1e-10).sum())))
    return pd.DataFrame(summaries)


def run():
    plan = json.loads((ROOT/"results/model_selection.json").read_text())
    dates,reserved = plan["development_days"],plan["test_days"]
    if len(dates)!=21 or max(dates)>=min(reserved):
        raise ValueError("Unexpected split")
    original = pd.read_pickle(ROOT/"data/work/campus_bins.pkl")
    dev = add_predictors(original.loc[original.date.isin(dates)])
    del original
    if set(dev.date)!=set(dates) or len(dev)!=plan["development_bins"]:
        raise ValueError("Development data do not match the registered split")
    rows = []
    for day in dates:
        train = dev[dev.date!=day]
        test = dev[(dev.date==day)&dev.setting.isin(["Indoor","Outdoor"])].copy()
        if test.empty:
            continue
        baseline = predict(fit(train,"spatial"),test)
        downtown = baseline.copy()
        present = test.background.notna().to_numpy()
        if present.any():
            downtown[present] = predict(fit(train,"station_spatial"),test.loc[present])
        test["downtown"] = downtown
        for arm in ARMS[1:]:
            test[arm] = extended_predict(train,test,arm,baseline)
        for subset,data in (("labelled",test),("outdoor",test[test.setting=="Outdoor"]),
                            ("indoor",test[test.setting=="Indoor"])):
            if data.empty:
                continue
            for arm in ARMS:
                err = (data[arm]-data.pm).to_numpy()
                if not np.isfinite(err).all():
                    raise ValueError("Non-finite prediction")
                rows.append(dict(day=day,arm=arm,subset=subset,cells=len(err),
                                 rmse=float(np.sqrt(np.mean(err**2))),mae=float(np.abs(err).mean())))
    folds = pd.DataFrame(rows)
    benchmark = pd.read_csv(ROOT/"results/validation_folds.csv")
    original_scores = benchmark[(benchmark.task=="campus_development")&(benchmark.model=="station_spatial")
                                &benchmark.subset.isin(folds.subset.unique())]
    check = folds[folds.arm=="downtown"].merge(original_scores,left_on=["day","subset"],
               right_on=["fold","subset"],how="outer",validate="one_to_one",indicator=True,suffixes=("","_original"))
    if (not check._merge.eq("both").all() or not check.cells.eq(check.bins).all() or
            not np.allclose(check[["rmse","mae"]],check[["rmse_original","mae_original"]],atol=1e-8,rtol=0)):
        raise ValueError("Original held-day scores were not reproduced")
    summary = summarize(folds)
    folds.to_csv(HERE/"fold_scores.csv",index=False)
    summary.to_csv(HERE/"validation.csv",index=False)
    labelled = dev[dev.setting.isin(["Indoor","Outdoor"])]
    save_json(HERE/"coverage.json",{
        "development_days": dates, "scored_development_days": int(labelled.date.nunique()),
        "scored_cells":len(labelled), "training_and_scoring_pool":len(dev),
        "model_comparison_last_date":max(dates),"held_out_dates_excluded":reserved,
        "coverage_labelled_cells":{k:int(labelled[k].notna().sum()) for k in ["background","regional",*WEATHER]},
        "weather_complete_cells":int(labelled[list(WEATHER)].notna().all(axis=1).sum()),
        "reproduced_original_fold_scores":True,"paired_day_bootstrap_seed":RNG_SEED})
    print(summary.round(4).to_string(index=False),flush=True)


if __name__=="__main__":
    run()

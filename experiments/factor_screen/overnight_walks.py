"""One forward-only screen of the December walk models. Run in the VS Code terminal."""
from datetime import datetime, timezone
import json
import os
import traceback

import numpy as np
import pandas as pd
from sklearn.ensemble import (ExtraTreesRegressor, HistGradientBoostingRegressor,
                              RandomForestRegressor, ExtraTreesClassifier)
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import Ridge, LogisticRegression, HuberRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler

from discovery_audit import DISCOVERY, HERE
from build_walks import get_release
from candidate import history as regional_history
from model import read_station, xy
from predictors import (CLOCK, MAP, PM, INTER, LAGS, WEATHER, WEATHER_LAGS,
                        make_features, environmental_table)
from strict_data import INPUTS, ROOT, cells, load_official, station_inputs
from strict_forward import forecast
from study import local_features, vending_corridor
from factors import building_fraction
import public_gases

OUT = HERE / "overnight_dec11"
DAY = DISCOVERY[7:]
SCREEN = DAY[:4]
LATER = DAY[4:]
SEED = 465
LOG = []
FAILURES = []
COVERAGE = []
BASE = "released_local"
SEASONS = ["weeks", "solar", "heat", "heat_24h", "after_dark", "daylight"]
CHEM = ["no2", "ozone", "oxidants", "fresh", "road_no2"]
NEAR = ["cover80", "shelter", "food_near", "food_count", "meal", "meal_wind",
        "vehicle", "rush", "heavy", "road_wind", "corridor", "lunch", "weekday_lunch"]
PHYS = ["moisture", "moisture_pm", "lake", "wind_road", "warming", "rain12", "dry_hours",
        "station_age", "region_step", "transport", "heat_pm", "humid_buildings"]
CORE = CLOCK + ["x", "y", "dt1", "region1", "city1", "out_bg", "in_bg", "dt_missing"]
REGION = list(dict.fromkeys(CLOCK + MAP + PM + LAGS + INTER))
MET = REGION + WEATHER + WEATHER_LAGS
ALL = MET + SEASONS + CHEM + NEAR + PHYS
PROFILES = dict(core=CORE, regional=REGION, met=MET, season=REGION+SEASONS,
                temp=REGION+["temp", "temp_change", "dew_depression", "rh", "wind", "rh6"],
                gases=REGION+CHEM, streets=REGION+NEAR, physics=MET+PHYS, full=ALL,
                spatial=REGION+[f"rb300_{i}" for i in range(49)])
PROFILES["resilient"] = CLOCK + MAP + ["region1", "region3", "east_west", "temp",
                                       "wind", "rh", "cover80", "rush", "heat", "solar"]
CANDIDATES = {}
for profile in PROFILES:
    for kind in ("ridge", "boost", "extra"):
        for response in ("level", "delta"):
            CANDIDATES[f"{kind}_{profile}_{response}"] = (kind, profile, response, "cells")
for profile in ("core", "met", "full"):
    for kind in ("forest", "kernel", "knn", "huber", "absolute", "poisson"):
        CANDIDATES[f"{kind}_{profile}"] = (kind, profile, "level", "cells")
    for kind in ("ridge", "extra", "boost"):
        for scheme in ("hour", "date", "labelled", "split"):
            CANDIDATES[f"{kind}_{profile}_{scheme}"] = (kind, profile, "level", scheme)
        CANDIDATES[f"{kind}_{profile}_log"] = (kind, profile, "log", "cells")
FIXED = ["ridge_regional_delta", "extra_met_level", "boost_core_level", "ridge_full_hour"]


def save(name, value):
    dest = OUT / name
    temp = dest.with_suffix(dest.suffix + ".tmp")
    if isinstance(value, pd.DataFrame):
        value.to_csv(temp, index=False)
    else:
        temp.write_text(json.dumps(value, indent=2, default=str, allow_nan=False)+"\n", encoding="utf-8")
    temp.replace(dest)


def status(stage, **info):
    item = dict(stage=stage, utc=datetime.now(timezone.utc).isoformat(), **info)
    print(json.dumps(item, default=str), flush=True)
    save("status.json", item)


def environment():
    base = environmental_table()
    gases = pd.read_csv(public_gases.CACHE, parse_dates=["hour_utc"]).set_index("hour_utc")
    if gases.index.max() < base.index.max():
        try:
            extra = public_gases.download("2026-11-09", "2026-11-27")
            save("public_gases_extension.csv", extra.reset_index())
            gases = pd.concat([gases, extra]).sort_index()
        except Exception as exc:
            FAILURES.append(dict(step="gas archive", reason=str(exc)[:220]))
    # Public history is aligned in UTC. Every aggregate ends with the last completed hour.
    region = regional_history().rename(columns={33003:"east", 34021:"north", 35125:"west"})
    without = environmental_table(stations=region.assign(downtown=np.nan))
    def extend(frame):
        z = frame.copy()
        z["heat_24h"] = (18-z.temp.rolling(24, min_periods=12).mean()).clip(lower=0)
        z["rain12"] = z.rain.rolling(12, min_periods=6).sum()
        z["dry_hours"] = z.rain.eq(0).rolling(12, min_periods=6).sum()
        z["region_step"] = z.region1-z.region1.shift(1)
        z["warming"] = z.temp-z.temp.rolling(8, min_periods=4).min()
        return z
    primary = extend(base).join(gases, validate="one_to_one")
    outage = extend(without).assign(no2=np.nan, ozone=np.nan)
    return primary, outage


def predictors(rows, env, static=None):
    r = rows[INPUTS].reset_index(drop=True)
    t = r.time
    prev = t.dt.tz_localize("America/Toronto").dt.tz_convert("UTC").dt.floor("h")-pd.Timedelta(hours=1)
    assert (prev + pd.Timedelta(hours=1) <= t.dt.tz_localize("America/Toronto").dt.tz_convert("UTC")).all()
    if static is None:
        f = make_features(r, env).copy()
        f = f.drop(columns=[c for c in f if c.startswith(("rb140_", "rb600_"))])
        x, y = xy(r.lon, r.lat)
        f["cover80"] = building_fraction(r, x, y)
        for kind, names, date_col in [("food", NEAR[2:6], "inspectionDate"),
                                       ("traffic", NEAR[6:10], "count_date")]:
            sites = pd.read_csv(HERE.parent/"campus_sources"/(kind+".csv"))
            sites = sites.loc[pd.to_datetime(sites[date_col]) < pd.Timestamp("2026-09-28")]
            f[names] = local_features(r, sites, kind)
        f[NEAR[10:]] = vending_corridor(r)[0]
    else:
        f = static.copy()
        f[env.columns] = env.reindex(pd.DatetimeIndex(prev)).to_numpy()
    f = f.copy()
    hr = t.dt.hour + t.dt.minute/60 + t.dt.second/3600
    # Approximate solar elevation from latitude, day of year and UTC solar noon.
    angle = 2*np.pi*(t.dt.dayofyear-81)/365.25
    decl = np.radians(23.44)*np.sin(angle)
    lat = np.radians(r.lat)
    utc = t.dt.tz_localize("America/Toronto").dt.tz_convert("UTC")
    hour_angle = np.radians((utc.dt.hour+utc.dt.minute/60-12)*15+r.lon)
    solar = np.sin(lat)*np.sin(decl)+np.cos(lat)*np.cos(decl)*np.cos(hour_angle)
    f["solar"] = solar.clip(lower=0)
    f["daylight"] = 24*np.arccos(np.clip(-np.tan(lat)*np.tan(decl),-1,1))/np.pi
    f["after_dark"] = (solar < 0).astype(float)
    f["weeks"] = (t.dt.dayofyear-271)/7
    f["heat"] = (18-f.temp).clip(lower=0)
    f["heat_pm"] = f.heat*f.city1
    f["moisture"] = (f.rh-75).clip(lower=0)
    f["moisture_pm"] = f.moisture*f.city1
    f["lake"] = (-f.wind_n).clip(lower=0)
    f["wind_road"] = f.road/(1+f.wind/10)
    f["shelter"] = f.cover80/(1+f.wind/10)
    f["humid_buildings"] = f.cover80*f.rh
    f["station_age"] = hr % 1
    f["transport"] = f.wind_e*f.east_west
    f["oxidants"] = f.no2+f.ozone
    f["fresh"] = f.no2/f.oxidants.where(f.oxidants > 0)
    f["road_no2"] = f.road*f.no2
    return setting_features(f, r.setting)


def setting_features(f, setting):
    f = f.copy()
    for label in ("Indoor","Outdoor"):
        f[label.lower()] = np.asarray(setting == label, dtype=float)
    f["out_bg"] = f.outdoor*f.city1
    f["in_bg"] = f.indoor*f.city1
    f["out_trend"] = f.outdoor*f.pm_trend
    f["out_road"] = f.outdoor*f.road
    f["in_footprint_known"] = f.indoor*f.in_footprint
    return f.replace([np.inf,-np.inf],np.nan)

def estimator(kind):
    if kind == "ridge":
        return Ridge(alpha=80, solver="cholesky")
    if kind == "forest":
        return RandomForestRegressor(n_estimators=160, max_features=.65, min_samples_leaf=14,
                                     n_jobs=2, random_state=SEED)
    if kind == "extra":
        return ExtraTreesRegressor(n_estimators=144, max_features=.8, min_samples_leaf=8,
                                   n_jobs=2, random_state=SEED)
    if kind == "knn":
        return KNeighborsRegressor(n_neighbors=45, weights="distance", n_jobs=2)
    if kind == "huber":
        return HuberRegressor(epsilon=1.5, max_iter=450, alpha=3)
    if kind == "kernel":
        from sklearn.pipeline import make_pipeline
        return make_pipeline(Nystroem(kernel="rbf", gamma=.018, n_components=256, random_state=SEED),
                             Ridge(alpha=4, solver="cholesky"))
    loss = {"absolute":"absolute_error", "poisson":"poisson", "boost":"squared_error"}[kind]
    return HistGradientBoostingRegressor(loss=loss, max_iter=125, max_leaf_nodes=12, learning_rate=.045,
                                         min_samples_leaf=24, l2_regularization=6,
                                         early_stopping=False, random_state=SEED)


def scale(train, test):
    fill = train.median().fillna(0.)
    scaled = StandardScaler()
    x = scaled.fit_transform(train.fillna(fill))
    xt = scaled.transform(test.fillna(fill))
    return np.clip(x, -6, 6), np.clip(xt, -6, 6)


def anchor(f):
    return f.city1.fillna(f.region1).fillna(f.city3).fillna(f.city24).fillna(5).to_numpy()


def fit_one(spec, train, features, query):
    kind, profile, response, scheme = spec
    cols = PROFILES[profile]
    target = train.pm.to_numpy()
    if response == "delta":
        target = target - anchor(features)
    if response == "log":
        target = np.log1p(target)
    known = train.setting.ne("Unknown").to_numpy()
    groups = [(np.ones(len(train), bool), np.ones(len(query), bool))]
    if scheme == "labelled":
        groups = [(known, groups[0][1])]
    if scheme == "split":
        groups = []
        for label in ("Indoor","Outdoor"):
            mask = train.setting.eq(label).to_numpy()
            groups.append((mask if mask.sum() >= 80 else known, query[label.lower()].eq(1).to_numpy()))
    output = np.full(len(query), np.nan)
    for use, take in groups:
        if not take.any():
            continue
        x, xt = scale(features.loc[use, cols], query.loc[take, cols])
        learner = estimator(kind)
        args = {}
        if scheme in ("hour","date"):
            keys = train.loc[use,"time"].dt.floor("h" if scheme == "hour" else "D")
            weights = 1/keys.map(keys.value_counts()).to_numpy()
            args["sample_weight"] = weights/weights.mean()
        learner.fit(x, target[use], **args)
        output[take] = learner.predict(xt)
    if response == "delta":
        output += anchor(query)
    if response == "log":
        output = np.expm1(output)
    assert np.isfinite(output).all()
    return np.maximum(output, 0)


def indoor_probabilities(train, features, targets):
    # Infer a missing label from one target's allowable fields. No track or walk identifier.
    cols = ["x","y","in_footprint","near_edge","cover80","road","sin1","cos1","weekend"]
    keep = train.setting.ne("Unknown").to_numpy()
    x, xt = scale(features.loc[keep,cols], targets[cols])
    y = train.setting[keep].eq("Indoor").astype(int).to_numpy()
    prior = np.full(len(xt), y.mean() if len(y) else .5)
    if len(np.unique(y)) < 2:
        return dict(prior=prior, logistic=prior, trees=prior)
    logistic = LogisticRegression(max_iter=500, C=.25).fit(x, y).predict_proba(xt)[:,1]
    forest = ExtraTreesClassifier(n_estimators=160, min_samples_leaf=15, n_jobs=2,
                                  random_state=SEED).fit(x, y).predict_proba(xt)[:,1]
    return dict(prior=prior, logistic=logistic, trees=forest)


def all_settings(inputs):
    return pd.concat([inputs.assign(setting=s) for s in ("Outdoor","Indoor","Unknown")], ignore_index=True)


def two_settings(f):
    return pd.concat([setting_features(f, np.repeat(s,len(f))) for s in ("Outdoor","Indoor")],
                     ignore_index=True)


def summarize_errors(test, yhat, label, mode, regime, day):
    errors = np.asarray(yhat) - test.pm.to_numpy()
    assert len(errors) == len(test) and np.isfinite(errors).all()
    for name, mask in [("all", np.ones(len(test),bool)), ("Outdoor",test.setting.eq("Outdoor")),
                       ("Indoor",test.setting.eq("Indoor"))]:
        e = errors[mask]
        if len(e):
            LOG.append(dict(regime=regime, day=day, mode=mode, group=name, method=label,
                            n=len(e), sse=e@e, rmse=np.sqrt(np.mean(e**2)), mae=np.mean(abs(e)), bias=e.mean()))


def baseline(train, inputs, station, outage=False):
    given = station.iloc[:0] if outage else station
    pred = forecast(train, all_settings(inputs), given, methods=("local", "neighbour_average"),
                    history_station=station)
    return {name: pred[name].to_numpy().reshape(3,-1) for name in pred}


def split_fit(train, feats, target_f, names, stage):
    query = two_settings(target_f)
    result = {}
    for num, name in enumerate(sorted(names)):
        if num % 15 == 0:
            status("fitting", fold=stage, trial=num+1, total=len(names))
        try:
            result[name] = fit_one(CANDIDATES[name],train,feats,query).reshape(2,-1)
        except Exception as err:
            FAILURES.append(dict(step=stage, method=name, reason=repr(err)[:240]))
            save("failures.json", FAILURES)
    if all(name in result for name in FIXED):
        result["median_four"] = np.median([result[name] for name in FIXED],axis=0)
    return result


def evaluate(day, test, raw_train, train, features, target_f, names, regime, station):
    assert raw_train.time.max() < pd.Timestamp(day)
    assert not set(raw_train.session.dropna()).intersection(test.session.dropna())
    assert not raw_train.index.intersection(test.index).size
    assert train.n.sum() == len(raw_train) and len(train) == len(features)
    targets = test[INPUTS].assign(setting="Unknown")
    state = baseline(raw_train, targets, station, regime=="outage")
    local = state["local"]
    probabilities = indoor_probabilities(train, features, target_f)
    mixtures = {"half": np.full(len(test), .5), **probabilities}
    # The response and real settings are used only for scoring or choosing the supplied-label branch.
    predictions = split_fit(train, features, target_f, names, regime+" "+day)
    models = {BASE:local[:2], "nearby":state["neighbour_average"][:2], **predictions}
    known = test.setting.eq("Indoor").to_numpy()
    supplied = lambda ab: np.where(known, ab[1], ab[0])
    summarize_errors(test, local[2], BASE, "hidden", regime, day)
    for key, prob in mixtures.items():
        estimate = local[0]*(1-prob)+local[1]*prob
        summarize_errors(test, estimate, "local_"+key, "hidden", regime, day)
    for name, pair in models.items():
        summarize_errors(test, supplied(pair), name, "provided", regime, day)
        if name == BASE:
            continue
        summarize_errors(test, supplied((pair+local[:2])/2), "blend_"+name, "provided", regime, day)
        for key in ("trees","logistic"):
            p = probabilities[key]
            est = pair[0]*(1-p)+pair[1]*p
            summarize_errors(test, est, name+"_"+key, "hidden", regime, day)
    if regime == "ordinary":
        expected = pd.read_csv(ROOT/"results/walk_validation.csv")
        for mode in ("provided","hidden"):
            check = expected.loc[expected.day.eq(day) & expected.settings.eq(mode),"rmse"].item()
            reference = next(r for r in reversed(LOG) if r["day"]==day and r["mode"]==mode
                             and r["regime"]==regime and r["method"]==BASE and r["group"]=="all")
            np.testing.assert_allclose(reference["rmse"],check,rtol=0,atol=1e-8)
    return len(predictions)


def ranking(frame, days, regime):
    # Sum disjoint geographic partitions within a date before giving the date one vote.
    mask = frame.day.isin(days) & frame.regime.eq(regime) & frame.group.eq("all")
    daily = frame[mask].groupby(["mode","method","day"])[["sse","n"]].sum().reset_index()
    daily["rmse"] = np.sqrt(daily.sse/daily.n)
    records = []
    for (mode, name), part in daily.groupby(["mode","method"]):
        ref = daily[daily["mode"].eq(mode) & daily.method.eq(BASE)].set_index("day")
        part = part.set_index("day")
        if set(part.index) != set(days) or not part.n.equals(ref.n):
            continue
        delta = part.rmse - ref.rmse
        records.append(dict(mode=mode, method=name, regime=regime, dates=len(days),
                            daily=part.rmse.mean(), pooled=np.sqrt(part.sse.sum()/part.n.sum()),
                            daily_delta=delta.mean(), pooled_delta=np.sqrt(part.sse.sum()/part.n.sum())
                            - np.sqrt(ref.sse.sum()/ref.n.sum()), wins=int((delta < 0).sum()),
                            worst_drop_one=((delta.sum()-delta)/(len(days)-1)).max()))
    return pd.DataFrame(records).sort_values(["mode","daily","method"])


def shortlist(frame):
    rank = ranking(frame, SCREEN, "ordinary")
    save("screen.csv", rank)
    picks = {}
    for mode in ("provided", "hidden"):
        pool = rank[rank["mode"].eq(mode) & rank.method.ne(BASE)]
        stable = pool[(pool.daily_delta<0) & (pool.pooled_delta<0) & (pool.worst_drop_one<0)]
        picks[mode] = dict(stable=stable.method.head(2).tolist(), exploratory=[])
        if stable.empty:
            picks[mode]["exploratory"] = pool.method.head(1).tolist()
    save("locked_shortlist.json", picks)
    return picks


def needed(picks):
    names = set(FIXED)
    for choices in picks.values():
        for name in choices["stable"] + choices["exploratory"]:
            if name.startswith("blend_"):
                name = name[6:]
            if name.endswith(("_trees","_logistic")) and name not in CANDIDATES:
                name = name.rsplit("_",1)[0]
            if name in CANDIDATES:
                names.add(name)
    return names

def audit(raw, targets, station, env):
    status("eda")
    training = cells(raw,station)
    labelled = raw.loc[raw.date.isin(DAY) & raw.setting.ne("Unknown")].copy()
    daily = raw.groupby(["date","setting"]).pm.agg(["size","mean","median","std","max"]).reset_index()
    save("discovery.csv",daily)
    f = predictors(training[INPUTS], env)
    q = predictors(labelled[INPUTS].assign(setting="Unknown"), env)
    actual = predictors(targets[INPUTS], env)
    sources = []
    for col in ALL:
        a, b = f[col], actual[col]
        sources.append(dict(feature=col, train_fraction=a.notna().mean(), target_fraction=b.notna().mean(),
                            train_min=a.min(), train_max=a.max(), target_min=b.min(), target_max=b.max(),
                            outside_fraction=((b < a.min()) | (b > a.max())).mean()))
    save("covariate_support.csv",pd.DataFrame(sources))
    # EDA uses only early screen errors. The three later discovery dates stay out of ranking.
    errors = []
    for day in SCREEN:
        rows = labelled.loc[labelled.date.eq(day)]
        past = raw.loc[raw.date.lt(day)]
        base = baseline(past,rows[INPUTS],station)["local"]
        err = np.where(rows.setting.eq("Indoor"),base[1],base[0])-rows.pm.to_numpy()
        errors.append(pd.DataFrame(dict(day=day, hour=rows.time.dt.hour, setting=rows.setting,
                                        error=err, square=err**2, absolute=np.abs(err))))
    group = pd.concat(errors).groupby(["day","hour","setting"])
    audit_table = group.agg(readings=("error","size"),bias=("error","mean"),mae=("absolute","mean"),
                            mse=("square","mean")).reset_index()
    audit_table["rmse"] = np.sqrt(audit_table.pop("mse"))
    save("hour_errors.csv",audit_table)
    assert f.index.equals(training.index)
    q.index = labelled.index
    return training, labelled, f, q


def run():
    status("checking inputs")
    _, targets = get_release()
    dates = set(targets.time.dt.strftime("%Y-%m-%d"))
    assert len(targets)==15937 and len(dates)==10
    eligible = sorted(set(DISCOVERY)-dates)
    assert len(eligible)==13 and max(eligible)=="2026-10-12"
    assert not set(DAY).intersection(dates)
    raw = load_official(eligible)
    assert set(raw.date)==set(eligible) and not set(raw.date).intersection(dates)
    station = read_station()
    env, missing = environment()
    training, labelled, features, q = audit(raw, targets, station, env)
    no_dt = predictors(labelled[INPUTS].assign(setting="Unknown"), missing, q.reset_index(drop=True))
    no_dt.index = labelled.index
    assert no_dt.dt1.isna().all() and no_dt.no2.isna().all()
    np.testing.assert_allclose(no_dt.city1,no_dt.region1,equal_nan=True)
    np.testing.assert_allclose(q.dt1,station_inputs(labelled[INPUTS],station).background,equal_nan=True)
    save("plan.json", dict(profiles=PROFILES, recipes=CANDIDATES, screen=SCREEN, later=LATER,
                           eligible=eligible, instructor_dates=sorted(dates), excluded="all November responses"))
    picks = None
    for day in DAY:
        if day == LATER[0]:
            picks = shortlist(pd.DataFrame(LOG))
            print("Shortlist frozen before later forecasts",picks,flush=True)
        stages = ["ordinary"] if day in SCREEN else ["ordinary","gap","outage","area"]
        for stage in stages:
            cutoff = pd.Timestamp(day)-pd.Timedelta(days=2 if stage=="gap" else 0)
            test = labelled.loc[labelled.date.eq(day)]
            raw_mask = raw.time < cutoff
            cell_mask = training.time < cutoff
            groups = [(0,test)]
            if stage == "area":
                # Fixed east-west strips. Also remove 100 m on each side of each held-out strip.
                test_x = xy(test.lon,test.lat)[0]
                groups = list(test.groupby(np.floor(test_x/400).astype(int)))
            for zone, rows in groups:
                history = raw.loc[raw_mask]
                past = training.loc[cell_mask]
                train_f = features.loc[cell_mask]
                if stage == "area":
                    west, east = zone*400-100, (zone+1)*400+100
                    x = xy(history.lon,history.lat)[0]
                    history = history.loc[(x<west)|(x>=east)]
                    # Both boundaries align with the fixed 50 m grid, so no retained cell straddles them.
                    keep = (past.gx*50<west) | (past.gx*50>=east)
                    past, train_f = past.loc[keep], train_f.loc[keep]
                    assert past.n.sum()==len(history)
                assert not past.empty and past.time.max() < cutoff
                target_f = (no_dt if stage=="outage" else q).loc[rows.index].reset_index(drop=True)
                names = set(CANDIDATES) if picks is None else needed(picks)
                count = evaluate(day, rows, history, past, train_f, target_f, names, stage, station)
                COVERAGE.append(dict(day=day,regime=stage,strip=zone,train_last=past.time.max(),
                                     test_first=rows.time.min(),train_cells=len(past),readings=len(rows),
                                     models=count))
                save("folds.csv",pd.DataFrame(COVERAGE))
                save("errors.csv",pd.DataFrame(LOG))
                save("failures.json",FAILURES)
            print("Finished",day,stage,flush=True)
    metrics = pd.DataFrame(LOG)
    result = pd.concat([ranking(metrics,LATER,stage) for stage in ("ordinary","gap","outage","area")])
    save("later.csv",result)
    decisions = []
    for mode, names in picks.items():
        for name in names["stable"]+names["exploratory"]:
            sub = result.loc[result["mode"].eq(mode) & result.method.eq(name)]
            accepted = (name in names["stable"] and len(sub)==4 and sub.daily_delta.lt(0).all()
                        and sub.pooled_delta.lt(0).all() and sub.loc[sub.regime.eq("ordinary"),"worst_drop_one"].lt(0).all())
            decisions.append(dict(mode=mode,method=name,passed=bool(accepted),regimes=len(sub)))
    save("decision.json",decisions)
    status("complete", configurations=len(CANDIDATES), decisions=decisions, failures=len(FAILURES))


if __name__ == "__main__":
    if os.environ.get("TERM_PROGRAM") != "vscode":
        raise SystemExit("Use the Windows VS Code integrated terminal")
    OUT.mkdir(exist_ok=True)
    try:
        run()
    except Exception:
        status("failed", detail=traceback.format_exc()[-1800:])
        raise

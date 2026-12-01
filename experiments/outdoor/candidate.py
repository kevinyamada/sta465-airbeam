"""Optional campus scorer using regional background only for rows marked Outdoor."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from compare import HERE, ROOT, add_regional, apply_arm, fit_arm, regional_hours
from inputs import END, REFERENCE, STATIONS
from model import add_station, predict_pair, read_station, save_json
from predict import parse_rows, score
from sources import fetch_hours

AFTER = REFERENCE/"regional_after_development.csv"
FITTED = HERE/"regional_fit.json"
BASELINE = ROOT/"models/campus.json"


def fetch_period(start,end):
    with TemporaryDirectory() as tmp:
        def download(item):
            number, name = item
            path = Path(tmp)/f"{number}.csv"
            fetch_hours(start,end,path,station_id=number,station_name=name)
            return number,read_station(path)
        with ThreadPoolExecutor(max_workers=3) as pool:
            return pd.concat(dict(pool.map(download,STATIONS.items())),axis=1).sort_index()


def history():
    later = pd.read_csv(AFTER,index_col="hour_local",parse_dates=True)
    later.columns = later.columns.astype(int)
    full = pd.concat([regional_hours(),later]).sort_index()
    if not full.index.is_unique or set(full.columns)!=set(STATIONS) or (full<0).any().any():
        raise ValueError("Invalid regional reference cache")
    return full


def train():
    if not AFTER.exists():
        later = fetch_period(END+pd.Timedelta(days=1),date(2026,11,27))
        tmp = AFTER.with_suffix(".tmp")
        later.to_csv(tmp,index_label="hour_local")
        tmp.replace(AFTER)
    raw = pd.read_pickle(ROOT/"data/work/campus_bins.pkl")
    d = add_regional(raw, history())
    expected_dates = json.loads(BASELINE.read_text())["dates"]
    if sorted(d.date.unique())!=expected_dates:
        raise ValueError("Fit dates differ from the existing submitted model")
    bundle = dict(version=1,eligible_setting="Outdoor",background="previous Toronto clock hour",
                  minimum_regional_stations=2,penalty=15,dates=expected_dates,training_cells=len(d),
                  region_available_cells=int(d.regional.notna().sum()),model=fit_arm(d,"regional","station_spatial"))
    save_json(FITTED,bundle)
    print(f"Fit on {len(d)} class and personal cells across {len(expected_dates)} dates.",flush=True)


def routed_predictions(campus, fit, d, hours):
    values, used = predict_pair(campus,d)
    aug = add_regional(d,hours)
    region = aug.setting.eq("Outdoor") & aug.regional.notna()
    if region.any():
        values[region] = apply_arm(fit["model"],aug.loc[region])
    return values, used | region.to_numpy()


def score_file(input_path,output_path,timezone="America/Toronto",refresh=False,column=None):
    fit = json.loads(FITTED.read_text())
    hours = history()
    def routed(campus,d):
        h = hours
        if refresh:
            start = (d.time.min()-pd.Timedelta(days=1)).date()
            end = d.time.max().date()
            h = fetch_period(start,end).combine_first(h)
        return routed_predictions(campus,fit,d,h)
    return score(input_path,output_path,model="campus",timezone=timezone,refresh=refresh,
                 column=column,prediction_fn=routed)


def verify():
    campus,fit = json.loads(BASELINE.read_text()),json.loads(FITTED.read_text())
    hours = history()
    raw = pd.DataFrame({
        "id":["001","002","003","004","005"],
        "timestamp":["2026-10-07 12:05"]*3+["2010-01-01 12:00","2026-10-06 15:05"],
        "latitude":["43.661"]*5,"longitude":["-79.395"]*5,
        "setting":["Outdoor","Indoor","Unknown","Outdoor","Outdoor"],"pm25":[""]*5})
    d = add_station(parse_rows(raw),read_station())
    base,base_uses = predict_pair(campus,d)
    regional = add_regional(d,hours)
    if not regional.loc[[0,4],"regional"].notna().all():
        raise ValueError("Synthetic test dates need public regional observations")
    expected = base.copy()
    expected[[0,4]] = apply_arm(fit["model"],regional.loc[[0,4]])
    with TemporaryDirectory() as tmp:
        inp,out = Path(tmp)/"input.csv",Path(tmp)/"output.csv"
        raw.to_csv(inp,index=False)
        score_file(inp,out)
        checked = pd.read_csv(out,dtype=str,keep_default_na=False)
        if list(checked)!=list(raw) or not checked.drop(columns="pm25").equals(raw.drop(columns="pm25")):
            raise ValueError("Target columns, identifiers or order changed")
        np.testing.assert_allclose(checked.pm25.astype(float),expected,rtol=0,atol=5.1e-7)
        original = score(inp,Path(tmp)/"original.csv")
        np.testing.assert_allclose(original.pm25.astype(float),base,rtol=0,atol=5.1e-7)
    # Fewer than two stations must use the original model, including its spatial fallback.
    depleted = hours.copy()
    depleted.loc[:,list(STATIONS)[1:]] = np.nan
    vals,uses = routed_predictions(campus,fit,d,depleted)
    np.testing.assert_allclose(vals,base,rtol=0,atol=1e-10)
    np.testing.assert_array_equal(uses,base_uses)
    d2 = d.copy()
    d2.loc[0,"background"] = np.nan
    vals,uses = routed_predictions(campus,fit,d2,hours)
    assert uses[0] and np.isfinite(vals[0])
    print("Passed checks for outdoor, indoor, unknown, incomplete station coverage, identifiers and row order.",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest="action",required=True)
    commands.add_parser("fit")
    commands.add_parser("verify")
    scorer=commands.add_parser("score")
    scorer.add_argument("input",type=Path)
    scorer.add_argument("output",type=Path)
    scorer.add_argument("--timezone",default="America/Toronto")
    scorer.add_argument("--refresh-station",action="store_true")
    scorer.add_argument("--column")
    args=parser.parse_args()
    if args.action=="fit":
        train()
    elif args.action=="verify":
        verify()
    else:
        score_file(args.input,args.output,args.timezone,args.refresh_station,args.column)

"""Rebuild the official-target fits without using any instructor-date AirBeam responses."""
import gzip
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import requests
from sklearn.linear_model import Ridge

from discovery_audit import DISCOVERY, DEV, HERE
from model import RES, read_station, save_json
from predict_walks import MODEL, PREDICTION, predict_walks, score, targets
from screen import local_training_cells
from setting_pooling import design
from strict_data import INPUTS, ROOT, cells, load_official, station_inputs
from strict_forward import forecast

REV = "e9c93a302c3824e2689cfe09589c63bcbbe64bdd"
BLOB = "d92894375e92845ba2480773139e867c4bcb1a88"
SOURCE = ROOT / "data/private" / f"official_{REV[:7]}.csv"
DEST = ROOT / "submission" / "predictions.csv"


def get_release():
    if SOURCE.exists():
        data = SOURCE.read_bytes()
    else:
        response = requests.get(f"https://raw.githubusercontent.com/yovnajunglee/AirBeam-Fall2026/{REV}/data/test.csv",
                                timeout=45)
        response.raise_for_status()
        data = response.content
    if hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest() != BLOB:
        raise ValueError("Unexpected target revision")
    if not SOURCE.exists():
        SOURCE.parent.mkdir(exist_ok=True, parents=True)
        SOURCE.write_bytes(data)
    return targets(SOURCE)


def portable_fit(history, station):
    train = cells(history, station)
    fit = {"training_dates": sorted(history.date.unique().tolist()), "sites": {}}
    fill = float(train.background.median()) if train.background.notna().any() else 0.
    for spec in ("station_spatial", "spatial"):
        x = design(train, spec, fill, False)
        reg = Ridge(alpha=15, solver="cholesky").fit(x, train.pm)
        fit[spec] = dict(spec=spec, background_fill=fill, intercept=float(reg.intercept_),
                         weights=reg.coef_.tolist())
    for (setting, _), group in local_training_cells(train).groupby(["setting", "date"]):
        fit["sites"].setdefault(setting, []).append(group[["lon", "lat", "residual"]].to_numpy().tolist())
    return fit


def validate_discovery(history, station):
    records = []
    for day in DISCOVERY[7:]:
        past = history.loc[history.date < day]
        test = history.loc[history.date.eq(day) & history.setting.isin(["Indoor", "Outdoor"])]
        assert past.time.max() < pd.Timestamp(day) <= test.time.min()
        assert not set(past.session.dropna()).intersection(test.session.dropna())
        for status in ("provided", "hidden"):
            inputs = test[INPUTS].copy()
            if status == "hidden":
                inputs["setting"] = "Unknown"
            pred = forecast(past, inputs, station, methods=("local",)).local
            err = pred - test.pm
            records.append(dict(day=day, settings=status, training_dates=past.date.nunique(),
                                readings=len(test), rmse=np.sqrt((err**2).mean()), mae=err.abs().mean(),
                                bias=err.mean(), sse=(err**2).sum()))
    frame = pd.DataFrame(records)
    frame.to_csv(RES / "walk_validation.csv", index=False)
    print(frame.groupby("settings")[["rmse", "mae", "bias"]].mean())


def run():
    raw, inputs = get_release()
    days = inputs.time.dt.strftime("%Y-%m-%d")
    assert len(inputs) == 15937 and days.nunique() == 10 and days.eq(raw.date).all()
    assert inputs.setting.eq("Unknown").all()
    station = read_station()
    plan = json.loads((RES / "model_selection.json").read_text())
    eligible = sorted(set(DEV).difference(days))
    assert not set(eligible).intersection(plan["test_days"])
    history = load_official(eligible)
    assert set(history.date).isdisjoint(days)
    print("Eligible", eligible, "Excluded overlap", sorted(set(DEV).intersection(days)), flush=True)
    print("ID count", raw.iloc[:, 0].nunique(), "total", len(raw), "GPS/time repeats",
          inputs.duplicated(["time","lon","lat"]).sum(), flush=True)
    bundle = {"dates": {}, "fits": {}}
    checks = []
    scenarios = pd.DataFrame(index=raw.index, columns=["Unknown", "Outdoor", "Indoor"], dtype=float)
    for day, block in inputs.groupby(days):
        past = history.loc[history.date < day]
        assert past.time.max() < pd.Timestamp(day) <= block.time.min()
        name = past.date.max()
        if name not in bundle["fits"]:
            bundle["fits"][name] = portable_fit(past, station)
        bundle["dates"][day] = name
        joined = station_inputs(block[INPUTS], station)
        for hour, part in block.groupby(block.time.dt.floor("h")):
            early = station_inputs(part[INPUTS], station.loc[station.index < hour])
            pd.testing.assert_series_equal(early.background, joined.loc[part.index, "background"])
        checks.append(dict(date=day, rows=len(block), prior_station=int(joined.background.notna().sum()),
                           train_dates=past.date.nunique(), train_rows=len(past), last_train=past.time.max(),
                           first_target=block.time.min(), shared_dates=0))
        for setting in scenarios:
            query = block[INPUTS].assign(setting=setting)
            scenarios.loc[block.index, setting] = forecast(past, query, station, methods=("local",)).local
        print(day, checks[-1], flush=True)
    assert np.isfinite(scenarios).all().all() and scenarios.min().min() >= 0
    largest = 0.
    for setting in scenarios:
        query = inputs.assign(setting=setting).sample(frac=1, random_state=465)
        replay = predict_walks(query, bundle, station).reindex(inputs.index)
        largest = max(largest, float((replay - scenarios[setting]).abs().max()))
        np.testing.assert_allclose(replay, scenarios[setting], rtol=0, atol=1e-9)
    print("Maximum portable replay error", largest, flush=True)
    MODEL.write_bytes(gzip.compress(json.dumps(bundle, allow_nan=False).encode(), mtime=0))
    score(SOURCE, DEST)
    result = pd.read_csv(DEST, dtype=str, keep_default_na=False)
    assert result.columns[:-1].tolist() == pd.read_csv(SOURCE,nrows=0).columns.tolist()
    pd.testing.assert_frame_equal(result.iloc[:, :-1], pd.read_csv(SOURCE, dtype=str, keep_default_na=False))
    np.testing.assert_allclose(result[PREDICTION].astype(float), scenarios.Unknown, rtol=0, atol=5.01e-7)
    with TemporaryDirectory() as tmp:
        source, out = Path(tmp)/"settings.csv", Path(tmp)/"pred.csv"
        varied = raw.assign(indoor=np.arange(len(raw)) % 2, pm2_5="IGNORED").sample(frac=1, random_state=6)
        varied.to_csv(source, index=False)
        score(source, out)
        check = pd.read_csv(out)
        assert "pm2_5" not in check
        expected = np.where(varied.indoor.eq(1), scenarios.Indoor.loc[varied.index], scenarios.Outdoor.loc[varied.index])
        np.testing.assert_allclose(check[PREDICTION], expected, rtol=0, atol=5.01e-7)
    pd.DataFrame(checks).to_csv(RES/"walk_coverage.csv", index=False)
    scenarios.round(6).rename_axis("row_zero_based").to_csv(HERE/"walk_scenarios.csv", index=True)
    save_json(RES/"walk_audit.json", dict(target_commit=REV, target_blob=BLOB, rows=len(raw),
             target_dates=days.nunique(), excluded_overlap=sorted(set(DEV).intersection(days)),
             available_settings=int(inputs.setting.ne("Unknown").sum()), portable_max_delta=largest,
             original_order_and_fields=True, mixed_setting_replay=True, ignored_decoy_response=True,
             station_covered=sum(c["prior_station"] for c in checks),
             output_sha256=hashlib.sha256(DEST.read_bytes()).hexdigest()))
    validate_discovery(history, station)


if __name__ == "__main__":
    run()

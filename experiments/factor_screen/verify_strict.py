"""Replay the strict CSV entry point on discovery inputs with counterfeit sensor columns."""
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from discovery_audit import DISCOVERY, HERE
from model import read_station
from score_strict import METHODS
from strict_data import INPUTS, ZONE, load_official
from strict_forward import forecast


def run():
    rows = load_official(DISCOVERY)
    test = rows.loc[rows.date.isin(DISCOVERY[7:]) & rows.setting.isin(["Indoor", "Outdoor"])]
    test = test.sample(frac=1, random_state=465).reset_index(drop=True)
    inputs = test[INPUTS].copy()
    inputs.time = inputs.time.astype(str)
    inputs.insert(0, "target_id", [f"{i:07d}" for i in range(len(inputs))])
    extra = inputs.iloc[[0]].copy()
    extra["time"] = pd.Timestamp(extra.time.iloc[0]).tz_localize(ZONE).tz_convert("UTC").isoformat()
    extra["target_id"] = "duplicate-clock"
    # None of these sentinel columns contains an actual evaluation answer.
    fixture = pd.concat([inputs, extra], ignore_index=True).assign(
        pm2_5="THIS IS NOT A NUMBER", pm1="-99999", humidity_pct="88888")
    reference = pd.read_csv(HERE/"strict_days.csv")
    evidence = {}
    with TemporaryDirectory() as folder:
        source, dest = Path(folder)/"fixture.csv", Path(folder)/"scored.csv"
        fixture.to_csv(source, index=False)
        for method in METHODS:
            subprocess.run([sys.executable, str(HERE/"score_strict.py"), str(source), str(dest),
                            "--method", method], check=True)
            result = pd.read_csv(dest, dtype={"target_id": str})
            np.testing.assert_array_equal(result.target_id, fixture.target_id)
            assert list(result) == list(inputs) + ["pm2_5"]
            assert result.pm2_5.iloc[0] == result.pm2_5.iloc[-1]
            scored = test.assign(error=result.pm2_5.iloc[:-1].to_numpy()-test.pm.to_numpy())
            paired = []
            for setting, part in [("all", scored), *scored.groupby("setting")]:
                observed = part.groupby("date").error.apply(lambda e: np.sqrt(np.mean(e**2)))
                expected = reference.loc[reference.gap_days.eq(0) & reference.model.eq(method)
                                         & reference.setting.eq(setting)].set_index("day").rmse
                assert set(expected.index) == set(observed.index)
                diff = observed - expected.loc[observed.index]
                np.testing.assert_allclose(diff, 0, rtol=0, atol=1e-6)
                paired.extend(diff.abs().tolist())
            evidence[method] = {"replayed_day_setting_scores": len(paired),
                                "largest_rmse_difference_after_csv_rounding": max(paired)}

        # Override target station coverage while keeping the training station cache fixed.
        one = fixture.iloc[:1]
        one.to_csv(source, index=False)
        station_path = Path(folder)/"stub_station.csv"
        stub = pd.Series([1.0], index=pd.DatetimeIndex(["2026-09-01"], name="hour_local"), name="pm25_station")
        stub.to_csv(station_path)
        subprocess.run([sys.executable, str(HERE/"score_strict.py"), str(source), str(dest),
                        "--station", str(station_path)], check=True)
        expected = forecast(rows, test[INPUTS].iloc[:1], stub, methods=("local",), history_station=read_station())
        np.testing.assert_allclose(pd.read_csv(dest).pm2_5, expected.local, rtol=0, atol=1e-6)
    output = dict(official_discovery_rows_scored=len(inputs), duplicate_with_explicit_utc_checked=True,
                  heldout_sensor_columns_omitted=True, missing_target_station_checked=True, methods=evidence)
    (HERE/"strict_replay.json").write_text(json.dumps(output, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    run()

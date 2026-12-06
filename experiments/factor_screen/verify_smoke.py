"""Check the smoke coverage decision against the saved forecast fields and source."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
import requests

import smoke_change as experiment


def verify_source():
    from mixing_source import ZONE, campus_forecast

    checks = []
    with requests.Session() as session:
        for filename, element, column in [("mixing_forecasts.csv", "HPBL", "height_m"),
                                          ("smoke_forecasts.csv", "MASSDEN", "smoke_ug_m3")]:
            saved = pd.read_csv(experiment.HERE/filename).query("status == 'ok'")
            # Check one nonzero published field when possible, independent of any course PM outcome.
            row = saved.loc[saved[column].idxmax()]
            deadline = pd.Timestamp(row.day, tz=ZONE).tz_convert("UTC")-pd.Timedelta(hours=1)
            actual = campus_forecast(session, pd.Timestamp(row.run_utc), pd.Timestamp(row.valid_utc), deadline, element)
            for key in ["status","sha256","range_start","range_end","row","col","field_bytes"]:
                assert actual[key] == row[key], f"Changed {element} source field: {key}"
            assert pd.Timestamp(actual["available_utc"]) == pd.Timestamp(row.available_utc)
            np.testing.assert_allclose(actual[column], row[column], atol=1e-12, rtol=1e-12)
            checks.append(dict(field=element, forecast_utc=row.valid_utc, digest=row.sha256))
    return checks


def verify(check_source):
    here = experiment.HERE
    gate = json.loads((here/"smoke_gate.json").read_text())
    loader = experiment.load_official
    calls = []

    def guarded(days, *, include_outcomes=True):
        if not gate["passed"] and include_outcomes:
            raise AssertionError("Rejected coverage gate requested PM outcomes")
        calls.append(dict(dates=list(days), outcomes=bool(include_outcomes)))
        return loader(days, include_outcomes=include_outcomes)

    with TemporaryDirectory() as temp, patch.object(experiment, "load_official", guarded), \
            patch.object(requests.Session, "request", side_effect=AssertionError("Unexpected network access")):
        target = Path(temp)
        experiment.run(target)
        assert gate == json.loads((target/"smoke_gate.json").read_text())
        files = ["smoke_coverage.csv"]
        if gate["passed"]:
            files += ["smoke_days.csv","smoke_comparison.csv"]
        for name in files:
            pd.testing.assert_frame_equal(pd.read_csv(here/name), pd.read_csv(target/name), atol=1e-8, rtol=1e-12)
    result = dict(gate=gate, requests_for_pm=sum(c["outcomes"] for c in calls), data_reads=calls,
                  replayed_files=files+["smoke_gate.json"])
    if check_source:
        result["fresh_archive_checks"] = verify_source()
    print(json.dumps(result, indent=2))
    if check_source:
        (here/"smoke_replay.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-source", action="store_true")
    verify(parser.parse_args().check_source)

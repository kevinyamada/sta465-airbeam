"""Replay the locked mixing-depth test from the saved forecast table without network access."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from mixing_height import HERE, SNAPSHOT, ZONE, run


def verify():
    source = pd.read_csv(SNAPSHOT)
    usable = source[source.status.eq("ok")]
    assert usable.sha256.str.fullmatch("[0-9a-f]{64}").all()
    assert (usable.range_end - usable.range_start + 1).eq(usable.field_bytes).all()
    available = pd.to_datetime(usable.available_utc, utc=True)
    issued = pd.to_datetime(usable.run_utc, utc=True)
    first_hour = pd.to_datetime(usable.day).dt.tz_localize(ZONE).dt.tz_convert("UTC")
    assert (available >= issued).all() and (available <= first_hour - pd.Timedelta(hours=1)).all()
    with TemporaryDirectory() as folder:
        target = Path(folder)
        run(target)
        gate = json.loads((HERE/"mixing_gate.json").read_text())
        assert json.loads((target/"mixing_gate.json").read_text()) == gate
        files = ["mixing_coverage.csv"]
        if gate["passed"]:
            files += ["mixing_days.csv", "mixing_comparison.csv"]
        for name in files:
            reference, replay = [pd.read_csv(base/name) for base in (HERE, target)]
            pd.testing.assert_frame_equal(reference, replay, atol=1e-8, rtol=1e-12)
        difference = None
        if gate["passed"]:
            ref_days = pd.read_csv(HERE/"mixing_days.csv")
            rerun_days = pd.read_csv(target/"mixing_days.csv")
            difference = float(np.max(np.abs(rerun_days.rmse-ref_days.rmse)))
    result = dict(archived_hours=len(source), verified_source_hours=len(usable),
                  source_dates=usable.day.nunique(),
                  smallest_hours_from_object_timestamp_to_local_midnight=float(
                      ((first_hour-available).dt.total_seconds()/3600).min()),
                  verified_files=files+["mixing_gate.json"], largest_replayed_rmse_delta=difference)
    (HERE/"mixing_replay.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    verify()

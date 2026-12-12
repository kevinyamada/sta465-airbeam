"""Replay the bundled scoring program on shuffled mixed settings without PM responses."""
import io
import json
import subprocess
import sys
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from build_walks import DEST, HERE, ROOT, get_release
from model import read_station
from sources import fetch_hours
from strict_data import course_payload, identity_keys


def verify(refresh=False):
    raw, inputs = get_release()
    assert raw.iloc[:, 0].is_unique
    meta = pd.read_csv(io.BytesIO(course_payload()), usecols=["timestamp", "lat", "lon"])
    train = identity_keys(pd.to_datetime(meta.timestamp), meta.lon, meta.lat)
    matches = {}
    for offset in (0, 4, 5):
        keys = identity_keys(inputs.time + pd.Timedelta(hours=offset), inputs.lon, inputs.lat)
        matches[str(offset)] = int(keys.isin(train).sum())
    if any(matches.values()):
        raise ValueError("Review shared timestamp and rounded GPS identities")
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        if refresh:
            previous = inputs.time.dt.floor("h") - pd.Timedelta(hours=1)
            for day, hours in previous.groupby(previous.dt.date):
                fresh = folder / f"station_{day}.csv"
                fetch_hours(day, day, fresh)
                np.testing.assert_allclose(hours.map(read_station(fresh)), hours.map(read_station()),
                                           equal_nan=True, atol=0, rtol=0)
        with zipfile.ZipFile(ROOT / "submission/AirBeam_submission.zip") as archive:
            assert archive.testzip() is None
            archive.extractall(folder)
        for item in (DEST, ROOT/"report/AirBeam_Report.pdf"):
            assert (folder/item.name).read_bytes() == item.read_bytes()
        for name in ("models/campus_forward.json.gz", "models/personal.json", "src/predict_walks.py"):
            assert (folder/name).read_bytes() == (ROOT/name).read_bytes()
        test = raw.assign(indoor=np.resize(["1", "0", ""], len(raw)), pm2_5="ignored")
        shuffled = test.sample(frac=1, random_state=241)
        shuffled.to_csv(folder / "future.csv", index=False)
        subprocess.run([sys.executable, "src/predict_walks.py", "future.csv", "result.csv"],
                       cwd=folder, check=True)
        result = pd.read_csv(folder/"result.csv", dtype=str, keep_default_na=False)
        scenarios = pd.read_csv(HERE/"walk_scenarios.csv", index_col="row_zero_based").loc[shuffled.index]
        expected = np.select([shuffled.indoor.eq("1"), shuffled.indoor.eq("0")],
                             [scenarios.Indoor, scenarios.Outdoor], default=scenarios.Unknown)
        assert result.iloc[:, 0].tolist() == shuffled.iloc[:, 0].tolist()
        assert "pm2_5" not in result
        np.testing.assert_allclose(result.pm2_5_prediction.astype(float), expected, atol=1e-6, rtol=0)
    print(json.dumps(dict(clock_shift_matches=matches, replay_rows=len(raw), station_rechecked=refresh)))


if __name__ == "__main__":
    verify("--refresh-station" in sys.argv)

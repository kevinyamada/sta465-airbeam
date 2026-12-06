"""Read just the campus grid cell from an as-issued NOAA HRRR boundary-layer forecast."""
import hashlib
from datetime import timezone
from email.utils import parsedate_to_datetime

import pandas as pd
from importlib.util import find_spec
from pathlib import Path
import os

# Prefer the projection database supplied with this GDAL wheel over a system database.
_proj = Path(find_spec("rasterio").origin).parent / "proj_data"
if (_proj / "proj.db").is_file():
    os.environ["PROJ_DATA"] = os.environ["PROJ_LIB"] = str(_proj)

import rasterio
from rasterio.io import MemoryFile
from rasterio.warp import transform

CAMPUS = (43.661, -79.395)
BASE = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com"
ZONE = "America/Toronto"


def campus_height(session, cycle, valid, deadline):
    lead = int((valid-cycle).total_seconds() // 3600)
    assert 1 <= lead <= 48 and valid == cycle + pd.Timedelta(hours=lead)
    url = f"{BASE}/hrrr.{cycle:%Y%m%d}/conus/hrrr.t{cycle:%H}z.wrfsfcf{lead:02d}.grib2"
    index = session.get(url + ".idx", timeout=(8, 30))
    index.raise_for_status()
    fields = [line.split(":") for line in index.text.splitlines()]
    hits = [i for i, row in enumerate(fields) if row[3:5] == ["HPBL", "surface"]]
    if len(hits) != 1 or hits[0] + 1 >= len(fields):
        raise ValueError(f"Expected one bounded HPBL message in {url}")
    start = int(fields[hits[0]][1])
    stop = int(fields[hits[0]+1][1]) - 1
    with session.get(url, headers={"Range": f"bytes={start}-{stop}"}, stream=True, timeout=(8, 40)) as response:
        response.raise_for_status()
        if response.status_code != 206 or not response.headers["Content-Range"].startswith(f"bytes {start}-{stop}/"):
            raise ValueError("Server did not honor the field range")
        published = pd.Timestamp(parsedate_to_datetime(response.headers["Last-Modified"]).astimezone(timezone.utc))
        if published > deadline:
            raise ValueError(f"Archived object is newer than the prediction cutoff: {url}")
        field = response.content
    if len(field) != stop-start+1 or field[:4] != b"GRIB" or field[-4:] != b"7777":
        raise ValueError("Incomplete GRIB2 record")
    with MemoryFile(field) as mem, mem.open() as grid:
        tags = grid.tags(1)
        if tags["GRIB_ELEMENT"] != "HPBL" or tags["GRIB_UNIT"] != "[m]":
            raise ValueError(f"Unexpected field or units: {tags}")
        for key, stamp in [("GRIB_REF_TIME", cycle), ("GRIB_VALID_TIME", valid)]:
            if int(tags[key].split()[0]) != int(stamp.timestamp()):
                raise ValueError(f"GRIB time mismatch in {url}")
        lat, lon = CAMPUS
        xx, yy = transform("EPSG:4326", grid.crs, [lon], [lat])
        row, col = grid.index(xx[0], yy[0])
        if not (0 <= row < grid.height and 0 <= col < grid.width):
            raise ValueError("Campus outside the HRRR grid")
        z = float(next(grid.sample([(xx[0], yy[0])], masked=True))[0])
        if not 0 <= z <= 12000:
            raise ValueError(f"Invalid height at campus: {z}")
        x, y = grid.xy(row, col)
        longitude, latitude = transform(grid.crs, "EPSG:4326", [x], [y])
    return dict(run_utc=cycle.isoformat(), valid_utc=valid.isoformat(), lead_hours=lead,
                available_utc=published.isoformat(), height_m=z, latitude=latitude[0],
                longitude=longitude[0], row=row, col=col, field_bytes=len(field),
                sha256=hashlib.sha256(field).hexdigest(), range_start=start, range_end=stop)

def fetch_runs(days, output):
    from concurrent.futures import ThreadPoolExecutor
    import json
    from pathlib import Path
    from threading import local

    import requests
    from sources import connection

    cache = Path(__file__).resolve().parents[2] / "data/work/hrrr_campus_hpbl"
    cache.mkdir(parents=True, exist_ok=True)
    state = local()

    def retrieve(args):
        day, cycle, valid, deadline = args
        file = cache / f"{cycle:%Y%m%d%H}_{valid:%Y%m%d%H}.json"
        if file.exists():
            return json.loads(file.read_text())
        if not hasattr(state, "http"):
            state.http = connection()
        try:
            record = campus_height(state.http, cycle, valid, deadline)
            record["status"] = "ok"
        except requests.HTTPError as err:
            if err.response is None or err.response.status_code != 404:
                raise
            record = dict(run_utc=cycle.isoformat(), valid_utc=valid.isoformat(), status="archive_404")
        record["day"] = day
        pending = file.with_suffix(".tmp")
        pending.write_text(json.dumps(record), encoding="utf-8")
        pending.replace(file)
        return record

    records = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for day in days:
            midnight = pd.Timestamp(day, tz=ZONE).tz_convert("UTC")
            cycle = pd.Timestamp(day, tz="UTC") - pd.Timedelta(hours=6)
            end = (pd.Timestamp(day) + pd.Timedelta(days=1)).tz_localize(ZONE).tz_convert("UTC")
            start = midnight - pd.Timedelta(hours=1)
            jobs = [(day, cycle, valid, start) for valid in pd.date_range(start, end, freq="h", inclusive="left")]
            records.extend(pool.map(retrieve, jobs))
            print("Archived forecast checked", day, flush=True)
    table = pd.DataFrame(records)
    table.to_csv(output, index=False)
    return table

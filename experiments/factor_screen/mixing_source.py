"""Extract an as-issued NOAA HRRR forecast at the fixed campus grid cell."""
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import timezone
from email.utils import parsedate_to_datetime
from importlib.util import find_spec
from pathlib import Path
from threading import local

import numpy as np
import pandas as pd
import requests

# A PostGIS installation on Windows can point GDAL to an incompatible database.
_proj = Path(find_spec("rasterio").origin).parent / "proj_data"
if (_proj / "proj.db").is_file():
    os.environ["PROJ_DATA"] = os.environ["PROJ_LIB"] = str(_proj)

from rasterio.io import MemoryFile
from rasterio.warp import transform

CAMPUS = (43.661, -79.395)
BASE = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com"
ZONE = "America/Toronto"
FIELDS = {
    "HPBL": ("surface", {"m"}, "height_m", 1.0),
    "MASSDEN": ("8 m above ground", {"kg/m^3", "kg/m3", "kgm^-3", "kgm-3"}, "smoke_ug_m3", 1e9),
}


def campus_forecast(session, cycle, valid, deadline, element):
    level, units, column, scale = FIELDS[element]
    lead = int((valid-cycle).total_seconds() // 3600)
    assert 1 <= lead <= 48 and valid == cycle + pd.Timedelta(hours=lead)
    url = f"{BASE}/hrrr.{cycle:%Y%m%d}/conus/hrrr.t{cycle:%H}z.wrfsfcf{lead:02d}.grib2"
    index = session.get(url + ".idx", timeout=(8, 30))
    index.raise_for_status()
    fields = [line.split(":") for line in index.text.splitlines() if line.strip()]
    hits = [i for i, row in enumerate(fields) if row[3:5] == [element, level]]
    timing = dict(run_utc=cycle.isoformat(), valid_utc=valid.isoformat(), lead_hours=lead)
    if not hits and len(fields) > 1:
        return dict(**timing, status="field_absent")
    if len(hits) != 1 or hits[0] + 1 >= len(fields):
        raise ValueError(f"Expected one bounded {element} message in {url}")
    start = int(fields[hits[0]][1])
    stop = int(fields[hits[0]+1][1]) - 1
    with session.get(url, headers={"Range": f"bytes={start}-{stop}"}, stream=True, timeout=(8, 40)) as response:
        response.raise_for_status()
        if response.status_code != 206 or not response.headers["Content-Range"].startswith(f"bytes {start}-{stop}/"):
            raise ValueError("Server did not honor the field range")
        published = pd.Timestamp(parsedate_to_datetime(response.headers["Last-Modified"]).astimezone(timezone.utc))
        if published > deadline:
            return dict(**timing, available_utc=published.isoformat(), status="archive_after_cutoff")
        field = response.content
    if len(field) != stop-start+1 or field[:4] != b"GRIB" or field[-4:] != b"7777":
        raise ValueError("Incomplete GRIB2 record")
    with MemoryFile(field) as mem, mem.open() as grid:
        tags = grid.tags(1)
        native_unit = tags["GRIB_UNIT"].strip("[]").replace(" ", "").replace("(", "").replace(")", "").replace("**", "^")
        if tags["GRIB_ELEMENT"] != element or native_unit not in units:
            raise ValueError(f"Unexpected {element} metadata: {tags['GRIB_ELEMENT']} {tags['GRIB_UNIT']}")
        for key, stamp in [("GRIB_REF_TIME", cycle), ("GRIB_VALID_TIME", valid)]:
            if int(tags[key].split()[0]) != int(stamp.timestamp()):
                raise ValueError(f"GRIB time mismatch in {url}")
        lat, lon = CAMPUS
        xx, yy = transform("EPSG:4326", grid.crs, [lon], [lat])
        row, col = grid.index(xx[0], yy[0])
        if not (0 <= row < grid.height and 0 <= col < grid.width):
            raise ValueError("Campus outside the HRRR grid")
        sample = next(grid.sample([(xx[0], yy[0])], masked=True))[0]
        if np.ma.is_masked(sample) or not np.isfinite(sample) or sample < 0:
            raise ValueError(f"Invalid {element} at campus: {sample}")
        value = float(sample) * scale
        if element == "HPBL" and value > 12000:
            raise ValueError(f"Invalid mixing height: {value}")
        x, y = grid.xy(row, col)
        longitude, latitude = transform(grid.crs, "EPSG:4326", [x], [y])
    return {**timing, "available_utc": published.isoformat(), column: value, "latitude": latitude[0],
            "longitude": longitude[0], "row": row, "col": col, "field_bytes": len(field),
            "sha256": hashlib.sha256(field).hexdigest(), "range_start": start, "range_end": stop, "status": "ok"}


def campus_height(session, cycle, valid, deadline):
    return campus_forecast(session, cycle, valid, deadline, "HPBL")


def fetch_fields(hours_by_day, output, element):
    from sources import connection

    cache = Path(__file__).resolve().parents[2] / "data/work" / f"hrrr_campus_{element.lower()}"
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
            record = campus_forecast(state.http, cycle, valid, deadline, element)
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
        for day, hours in sorted(hours_by_day.items()):
            cycle = pd.Timestamp(day, tz="UTC") - pd.Timedelta(hours=6)
            deadline = pd.Timestamp(day, tz=ZONE).tz_convert("UTC") - pd.Timedelta(hours=1)
            jobs = [(day, cycle, valid, deadline) for valid in sorted(set(hours))]
            records.extend(pool.map(retrieve, jobs))
            print(f"Checked {element} for {day}", flush=True)
    table = pd.DataFrame(records)
    pending = output.with_suffix(".csv.tmp")
    table.to_csv(pending, index=False)
    pending.replace(output)
    return table


def fetch_runs(days, output):
    schedule = {}
    for day in days:
        midnight = pd.Timestamp(day, tz=ZONE).tz_convert("UTC")
        end = (pd.Timestamp(day) + pd.Timedelta(days=1)).tz_localize(ZONE).tz_convert("UTC")
        schedule[day] = pd.date_range(midnight-pd.Timedelta(hours=1), end, freq="h", inclusive="left")
    return fetch_fields(schedule, output, "HPBL")

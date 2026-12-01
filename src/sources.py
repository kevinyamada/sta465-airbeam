"""Fetch public reference data. Air Quality Ontario tables give Toronto civil-clock labels."""
import argparse
import gzip
import json
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "data/reference"
STATION_URL = "https://www.airqualityontario.com/aqhi/chart.php"
MAP_EXTENT = (-79.408, 43.653, -79.381, 43.673)


def connection():
    s = requests.Session()
    s.mount("https://", HTTPAdapter(max_retries=Retry(total=3, backoff_factor=1,
        status_forcelist=(429, 500, 502, 503, 504))))
    return s


def fetch_hours(start, end, output, station_id=31130, station_name=None):
    rows = {}
    dates_seen = set()
    s = connection()
    day = start
    while day <= end:
        params = dict(stationid=station_id, pol_code=124, start_day=day.day, start_month=day.month,
                      start_year=day.year, showType="table", target_url="/history/pollutant.php")
        r = s.get(STATION_URL, params=params, timeout=35)
        r.raise_for_status()
        soup = BeautifulSoup(r.content, "html.parser")
        if station_name and f"{station_name}: hourly" not in soup.get_text(" ", strip=True):
            raise ValueError(f"Expected {station_name} in {r.url}")
        table = soup.find("table")
        if table is None:
            raise ValueError(f"Station hour table missing for {day}")
        head = ["".join(c.stripped_strings).replace(" ", "").upper()
                for c in table.find("tr").find_all(["th", "td"])]
        expected = ["12AM"] + [f"{h}AM" for h in range(1,12)] + ["12PM"] + [f"{h}PM" for h in range(1,12)]
        if head[1:] != expected:
            raise ValueError(f"Unexpected hourly labels at {r.url}: {head}")
        returned = set()
        for tr in table.find_all("tr")[1:]:
            cells = [c.get_text(" ", strip=True) for c in tr.find_all(["th", "td"])]
            if len(cells) != 25:
                raise ValueError(f"Unexpected number of station values: {cells[:2]}")
            d = date.fromisoformat(cells[0])
            returned.add(d)
            if not start <= d <= end:
                continue
            dates_seen.add(d)
            for h, v in enumerate(cells[1:]):
                # On the fall DST transition the portal exposes a single 1 AM column.
                t = pd.Timestamp(d) + pd.Timedelta(hours=h)
                if pd.isna(t.tz_localize("America/Toronto", ambiguous="NaT", nonexistent="NaT")):
                    continue
                num = pd.to_numeric(v, errors="coerce")
                rows[t] = float(num) if pd.notna(num) and 0 <= num < 9999 else None
        if day not in returned:
            raise ValueError(f"Requested {day} but the server returned {sorted(returned)}")
        day += timedelta(days=3)
    needed = set(pd.date_range(start, end).date)
    if dates_seen != needed:
        raise ValueError(f"Missing station dates: {sorted(needed - dates_seen)}")
    frame = pd.DataFrame(sorted(rows.items()), columns=["hour_local", "pm25_station"])
    if not frame.pm25_station.notna().any():
        raise ValueError("No numeric station data returned")
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    print(f"Station {station_id}: {len(frame)} clock labels, {frame.pm25_station.count()} numeric values -> {output}")


def fetch_map():
    """Clip the City's published WGS84 shapefile archives to a fixed campus map window."""
    import tempfile
    import geopandas as gpd
    from shapely.geometry import box
    import zipfile
    s = connection()
    REF.mkdir(parents=True, exist_ok=True)
    catalog = "https://ckan0.cf.opendata.inter.prod-toronto.ca/api/3/action/package_show"
    for name, package in [("roads","toronto-centreline-tcl"),("buildings","topographic-mapping-building-outlines")]:
        index = s.get(catalog,params={"id":package},timeout=20)
        index.raise_for_status()
        resource = next(r for r in index.json()["result"]["resources"] if r["name"].endswith("4326.zip"))
        out = REF/f"{name}.geojson.gz"
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp)/"map.zip"
            with s.get(resource["url"],stream=True,timeout=(20,90)) as r:
                r.raise_for_status()
                with archive.open("wb") as f:
                    for block in r.iter_content(1024*1024):
                        f.write(block)
            # Local ZIP avoids GDAL HTTP-range dependency. Only campus features enter memory.
            with zipfile.ZipFile(archive) as z:
                shp = next(v for v in z.namelist() if v.lower().endswith(".shp"))
            g = gpd.read_file("zip://"+archive.as_posix()+"!"+shp,bbox=MAP_EXTENT)
            geom = g.geometry.intersection(box(*MAP_EXTENT))
            if name=="roads":
                # Shapefile name truncation varies by release. Keep all source attributes in this small clip.
                g = g.copy()
            else:
                g = g[[g.geometry.name]].copy()
            g.geometry=geom
            g=g[~g.geometry.is_empty]
            if g.empty:
                raise ValueError("Empty city map extent")
            data=g.to_json(drop_id=True).encode()
            out.write_bytes(gzip.compress(data,mtime=0))
            print(f"City of Toronto {name}: {len(g)} features, {archive.stat().st_size:,} source bytes, {list(g.columns)}",flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("product", choices=["station","map"])
    ap.add_argument("--start", type=date.fromisoformat, default=date(2026,9,26))
    ap.add_argument("--end", type=date.fromisoformat, default=date(2026,11,27))
    ap.add_argument("--out", type=Path, default=REF/"station31130.csv")
    args = ap.parse_args()
    if args.product == "map":
        fetch_map()
    else:
        fetch_hours(args.start, args.end, args.out)

"""Cache hourly Downtown NO2 and ozone from the Air Quality Ontario station tables."""
from datetime import date
from pathlib import Path
import sys

import pandas as pd
from bs4 import BeautifulSoup

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from sources import STATION_URL, connection

CACHE = HERE / "downtown_gases.csv"
POLLUTANTS = {"no2": (36, "nitrogen dioxide"), "ozone": (122, "ozone")}


def download(start, end):
    days = set(pd.date_range(start, end).date)
    hours = ["12AM", *[f"{i}AM" for i in range(1, 12)], "12PM", *[f"{i}PM" for i in range(1, 12)]]
    columns = {}
    with connection() as client:
        for name, (code, label) in POLLUTANTS.items():
            remaining = days.copy()
            values = {}
            while remaining:
                day = min(remaining)
                params = dict(stationid=31130, pol_code=code, start_day=day.day,
                              start_month=day.month, start_year=day.year, showType="table",
                              target_url="/history/pollutant.php")
                response = client.get(STATION_URL, params=params, timeout=(8, 15))
                response.raise_for_status()
                page = BeautifulSoup(response.content, "html.parser")
                if f"Toronto Downtown: hourly {label}" not in page.get_text(" ", strip=True):
                    raise ValueError(f"Unexpected station or pollutant at {response.url}")
                table = page.find("table")
                header = ["".join(c.stripped_strings).replace(" ", "").upper()
                          for c in table.find("tr").find_all(["td", "th"])]
                if header[1:] != hours:
                    raise ValueError(f"Unrecognized clock labels at {response.url}")
                for row in table.find_all("tr")[1:]:
                    cells = [c.get_text(" ", strip=True) for c in row.find_all(["td", "th"])]
                    if len(cells) != 25:
                        raise ValueError("Expected one local date and 24 hours")
                    observed = date.fromisoformat(cells[0])
                    if observed not in remaining:
                        continue
                    remaining.remove(observed)
                    for hour, value in enumerate(cells[1:]):
                        time = pd.Timestamp(observed) + pd.Timedelta(hours=hour)
                        utc = time.tz_localize("America/Toronto", ambiguous="NaT", nonexistent="NaT")
                        if pd.notna(utc):
                            number = pd.to_numeric(value, errors="coerce")
                            values[utc.tz_convert("UTC")] = number if 0 <= number < 9999 else float("nan")
                if day in remaining:
                    raise ValueError(f"No requested table for {day}")
            columns[name] = pd.Series(values)
            print(name, "valid hourly observations", int(columns[name].count()), flush=True)
    data = pd.DataFrame(columns).sort_index()
    assert data.index.is_unique and (data.count() > 0).all()
    return data.rename_axis("hour_utc")


if __name__ == "__main__":
    if CACHE.exists():
        print("Using existing public station cache")
    else:
        data = download("2026-09-26", "2026-11-08")
        temp = CACHE.with_suffix(".tmp")
        data.to_csv(temp)
        temp.replace(CACHE)

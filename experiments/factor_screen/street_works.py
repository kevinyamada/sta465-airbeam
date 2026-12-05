"""Measure historical work-zone coverage from dates and GPS without parsing the PM column."""
import json

import numpy as np
import pandas as pd
import requests
import shapely
from shapely.geometry import LineString

from discovery_audit import DISCOVERY, HERE
from model import xy
from strict_data import load_official

INTERSECTIONS = "https://gis.toronto.ca/arcgis/rest/services/cot_geospatial/FeatureServer/19/query"
CACHE = HERE / "street_works_anchors.json"
PROJECTS = {
    "24ECS-LU-06SU": ("University Ave", ["Armoury St", "Dundas St", "Elm St", "Gerrard St", "College St"]),
    "26ECS-RD-04SW": ("College St", ["Bay St", "Yonge St"]),
}


def city_anchors():
    if CACHE.exists():
        return json.loads(CACHE.read_text(encoding="utf-8"))["anchors"]
    query = dict(where="1=1", geometry="-79.397,43.650,-79.377,43.663",
                 geometryType="esriGeometryEnvelope", inSR=4326, outSR=4326,
                 spatialRel="esriSpatialRelIntersects", returnGeometry="true", f="json",
                 outFields="INTERSECTION_ID,INTERSECTION_DESC,DATE_EFFECTIVE,DATE_EXPIRY")
    response = requests.get(INTERSECTIONS, params=query, timeout=(10, 30))
    response.raise_for_status()
    payload = response.json()
    if "error" in payload or payload.get("exceededTransferLimit"):
        raise RuntimeError(f"City intersection query was incomplete: {payload.get('error')}")
    start = pd.Timestamp(min(DISCOVERY), tz="America/Toronto").timestamp()*1000
    end = (pd.Timestamp(max(DISCOVERY), tz="America/Toronto")+pd.Timedelta(days=1)).timestamp()*1000
    anchors = {}
    for main, cross_streets in PROJECTS.values():
        for cross in cross_streets:
            key = f"{main} / {cross}"
            matches = []
            for feature in payload["features"]:
                info = feature["attributes"]
                name = (info["INTERSECTION_DESC"] or "").lower()
                if main.lower() not in name or cross.lower() not in name:
                    continue
                effective, expiry = info["DATE_EFFECTIVE"], info["DATE_EXPIRY"]
                if effective is None or effective > start or (expiry is not None and expiry < end):
                    continue
                loc = feature["geometry"]
                matches.append(dict(intersection_id=info["INTERSECTION_ID"], name=info["INTERSECTION_DESC"],
                                    lon=loc["x"], lat=loc["y"], effective_ms=effective, expiry_ms=expiry))
            if not matches:
                raise ValueError(f"No dated city intersection for {key}")
            x, y = xy([m["lon"] for m in matches], [m["lat"] for m in matches])
            if np.hypot(np.ptp(x), np.ptp(y)) > 80:
                raise ValueError(f"Ambiguous intersection geometry for {key}")
            anchors[key] = matches
    CACHE.write_text(json.dumps(dict(source=INTERSECTIONS, query=query, anchors=anchors), indent=2)+"\n",
                     encoding="utf-8")
    return anchors


def run():
    anchors = city_anchors()
    rows = load_official(DISCOVERY, include_outcomes=False)
    assert "pm" not in rows and set(rows.date) == set(DISCOVERY)
    outdoor = rows.loc[rows.setting.eq("Outdoor")].copy()
    points = shapely.points(*xy(outdoor.lon, outdoor.lat))
    dates = DISCOVERY[7:]
    records = []
    for contract, (street, cross_streets) in PROJECTS.items():
        coords = []
        for cross in cross_streets:
            nodes = anchors[f"{street} / {cross}"]
            coords.append(xy(np.mean([p["lon"] for p in nodes]), np.mean([p["lat"] for p in nodes])))
        line = LineString(coords)
        if not line.is_simple or not 100 <= line.length <= 2000:
            raise ValueError(f"Unexpected line for {contract}")
        distances = pd.Series(shapely.distance(points, line), index=outdoor.index)
        for radius in (100, 150):
            near = outdoor.loc[distances <= radius]
            for day in dates:
                at_day = outdoor.date.eq(day)
                visits = near.loc[near.date.eq(day), "time"]
                history = near.loc[near.date < day, "date"].nunique()
                records.append(dict(contract=contract, radius_m=radius, day=day, outdoor_rows=int(at_day.sum()),
                                    min_distance_m=float(distances[at_day].min()), near_rows=len(visits),
                                    near_hours=visits.dt.floor("h").nunique(), prior_near_dates=history,
                                    eligible=bool(len(visits) and history >= 2)))
    scores = pd.DataFrame(records)
    scores.to_csv(HERE/"street_works_coverage.csv", index=False)
    conclusions = []
    for radius, part in scores.groupby("radius_m"):
        eligible = part.loc[part.eligible]
        result = dict(radius_m=int(radius), projects_visited=part.loc[part.near_rows.gt(0), "contract"].nunique(),
                      dates_visited=part.loc[part.near_rows.gt(0), "day"].nunique(),
                      eligible_projects=eligible.contract.nunique(), eligible_dates=eligible.day.nunique())
        result["meets_support_rule"] = result["eligible_projects"] >= 2 and result["eligible_dates"] >= 3
        conclusions.append(result)
    print(json.dumps(conclusions, indent=2))
    print(scores.groupby(["contract", "radius_m"]).agg(near_readings=("near_rows","sum"),
          closest_m=("min_distance_m","min"), sampled_dates=("near_rows",lambda s:s.gt(0).sum())).to_string())
    (HERE/"street_works_support.json").write_text(json.dumps(conclusions, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    run()

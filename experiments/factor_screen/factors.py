"""Target-time factors derived from independent public observations and campus coordinates."""
from functools import lru_cache

import numpy as np
import pandas as pd
import shapely
from shapely.geometry import shape

from discovery_audit import HERE
from predictors import environmental_table, geometry
from prepare import layer
from model import xy
from public_gases import CACHE
from sources import MAP_EXTENT

INPUTS = ["time", "lat", "lon", "setting"]
# One physical scale per variable, fixed before validation.
MODELS = {
    "autumn_drift": ("season", ["week"], "both"),
    "heating_demand": ("season", ["heat", "indoor_heat"], "both"),
    "daytime_mixing": ("weather", ["warming", "ventilation"], "Outdoor"),
    "lake_wind": ("weather", ["lake", "lake_speed"], "Outdoor"),
    "humid_particles": ("weather", ["damp", "damp_pm"], "Outdoor"),
    "nitrogen_dioxide": ("gases", ["no2"], "Outdoor"),
    "ozone": ("gases", ["ozone"], "Outdoor"),
    "traffic_plume": ("gases", ["no2", "road", "road_no2_anomaly"], "Outdoor"),
    "oxidants": ("gases", ["oxidants", "fresh_fraction"], "Outdoor"),
    "built_cover": ("space", ["cover", "cover_light_wind"], "Outdoor"),
    "local_anomaly": ("space", [], "both"),
}


@lru_cache(maxsize=1)
def building_union():
    shapes = [shapely.make_valid(shapely.transform(shape(f["geometry"]), xy, interleaved=False))
              for f in layer("buildings") if f["geometry"]]
    result = shapely.union_all(shapes)
    shapely.prepare(result)
    return result


def building_fraction(rows, x, y):
    # Fraction of points within an 80 m disk lying inside a mapped building.
    # Snap to a 20 m lattice, so repeated observations share the same map feature.
    centres, inverse = np.unique(np.rint(np.column_stack((x,y)) / 20) * 20, axis=0, return_inverse=True)
    offsets = [(dx,dy) for dx in range(-80,81,20) for dy in range(-80,81,20) if dx*dx+dy*dy <= 80**2]
    cover = np.mean([shapely.contains_xy(building_union(), centres[:,0]+dx, centres[:,1]+dy)
                     for dx,dy in offsets], axis=0)[inverse]
    west, south, east, north = MAP_EXTENT
    safe = rows.lon.between(west+.0012, east-.0012) & rows.lat.between(south+.0009,north-.0009)
    return pd.Series(cover, index=rows.index).where(safe)


def factor_table(inputs):
    if set(inputs.columns) != set(INPUTS):
        raise ValueError("Pass only the four prediction inputs")
    rows = inputs
    env = environmental_table()
    gases = pd.read_csv(CACHE, parse_dates=["hour_utc"]).set_index("hour_utc")
    env = env.join(gases, validate="one_to_one")
    env["daily_temp"] = env.temp.rolling(24, min_periods=18).mean()
    env["warming"] = env.temp - env.temp.rolling(8, min_periods=6).min()
    env["prior_no2"] = env.no2.shift(1).rolling(24, min_periods=12).median()
    hour = rows.time.dt.tz_localize("America/Toronto", ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC")
    previous = hour.dt.floor("h") - pd.Timedelta(hours=1)
    assert (previous.dropna() < hour.loc[previous.notna()]).all()
    f = env.reindex(pd.DatetimeIndex(previous)).set_axis(rows.index)
    x, y = xy(rows.lon, rows.lat)
    roads, _ = geometry()
    lookup, distance = roads.query_nearest(shapely.points(x,y), all_matches=False, return_distance=True)
    np.testing.assert_array_equal(lookup[0], np.arange(len(rows)))
    d = pd.DataFrame(index=rows.index)
    d["week"] = ((rows.time - pd.Timestamp("2026-09-28")).dt.total_seconds() / (28*86400)).clip(-2,2)
    d["heat"] = (18-f.daily_temp).clip(lower=0)/10
    d["indoor_heat"] = d.heat * rows.setting.eq("Indoor")
    d["warming"] = f.warming/5
    d["ventilation"] = d.warming * (f.wind/20).clip(0,2)
    d["lake"] = (-f.wind_n/f.wind.where(f.wind > 0)).clip(0,1).where(f.wind.ne(0), 0)
    d["lake_speed"] = d.lake * f.wind / 15
    d["damp"] = ((f.rh-75)/15).clip(lower=0)
    d["damp_pm"] = d.damp * f.dt1/8
    d["no2"] = (f.no2-12)/10
    d["ozone"] = (f.ozone-25)/15
    d["road"] = np.exp(-distance/75)
    d["road_no2_anomaly"] = d.road * (f.no2-f.prior_no2)/10
    total = f.no2 + f.ozone
    d["oxidants"] = (total-40)/15
    d["fresh_fraction"] = (f.no2/total.where(total>0)-0.35)*3
    d["cover"] = building_fraction(rows, x, y)
    d["cover_light_wind"] = d.cover / (1 + f.wind/10)
    return d

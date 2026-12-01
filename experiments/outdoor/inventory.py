"""Count pre-term AirCasting session metadata around St. George. Never request a trace."""
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

HERE = Path(__file__).resolve().parent
AREA = {"west": -79.408, "east": -79.381, "south": 43.653, "north": 43.673}
FIRST, LAST = "2014-01-01", "2026-08-31"
SENSORS = ["airbeam-pm", "airbeam-pm2.5", "airbeam2-pm2.5", "airbeam3-pm2.5", "airbeam4-pm2.5"]
ENDPOINTS = {"mobile": "mobile/sessions", "fixed_dormant": "fixed/dormant/sessions",
             "fixed_active": "fixed/active/sessions2"}
URL = "https://aircasting.org/api"
MOBILE_OUTDOOR = re.compile(r"\b(outdoor|outdoors|outside)\b", re.I)
MOBILE_MIXED = re.compile(r"\b(indoor|indoors|inside|mixed|in/out|out/in)\b", re.I)


def epoch(day, clock):
    return int(datetime.fromisoformat(day+"T"+clock).replace(tzinfo=timezone.utc).timestamp())


def campus_candidate(session, sensor, mode):
    if mode != "mobile":
        x, y = session.get("longitude"), session.get("latitude")
        return (x is not None and y is not None and AREA["west"] <= x <= AREA["east"]
                and AREA["south"] <= y <= AREA["north"] and session.get("is_indoor") is False)
    stream = next((s for name,s in session.get("streams",{}).items() if name.lower() == sensor),{})
    coords = [stream.get(k) for k in ("min_longitude","max_longitude","min_latitude","max_latitude")]
    if any(v is None for v in coords):
        return False
    # A route's bounding box can intersect campus even when its track never enters campus.
    left,right,bottom,top = coords
    return (left <= AREA["east"] and right >= AREA["west"] and
            bottom <= AREA["north"] and top >= AREA["south"])


def fetch(api, mode, sensor, tag, found, explicit):
    limit, offset, seen = 100, 0, set()
    while True:
        params = {**AREA, "time_from":epoch(FIRST, "00:00:00"), "time_to":epoch(LAST, "23:59:59"),
                  "tags":tag, "usernames":"", "limit":limit, "offset":offset, "sensor_name":sensor,
                  "measurement_type":"Particulate Matter", "unit_symbol":"\u00b5g/m\u00b3"}
        if mode != "mobile":
            params["is_indoor"] = False
        response = api.get(f"{URL}/{ENDPOINTS[mode]}.json",params={"q":json.dumps(params)},timeout=20)
        response.raise_for_status()
        body = response.json()
        sessions = body["sessions"]
        if not isinstance(sessions,list):
            raise ValueError("Unexpected session list")
        for session in sessions:
            sid = session["id"]
            if sid in seen:
                raise ValueError("Non-advancing pagination")
            seen.add(sid)
            start = str(session.get("start_time_local") or "")[:10]
            end = str(session.get("end_time_local") or "")[:10]
            if not (FIRST <= start <= end <= LAST) or not campus_candidate(session,sensor,mode):
                continue
            found.add(sid)
            title = str(session.get("title") or "")
            if mode != "mobile" or ((tag or MOBILE_OUTDOOR.search(title)) and not MOBILE_MIXED.search(title)):
                explicit.add(sid)
        offset += len(sessions)
        if offset >= int(body.get("fetchableSessionsCount",offset)) or not sessions:
            if offset < int(body.get("fetchableSessionsCount",offset)):
                raise ValueError("API advertised more results than it served")
            return len(seen)


def run():
    api = requests.Session()
    retry = Retry(total=2,backoff_factor=.4,status_forcelist=(429,502,503,504))
    api.mount("https://",HTTPAdapter(max_retries=retry))
    found = {name:set() for name in ENDPOINTS}
    explicit = {name:set() for name in ENDPOINTS}
    queries = []
    for mode in ENDPOINTS:
        for sensor in SENSORS:
            # A mobile user can describe outdoor placement either in a tag or in a title.
            for tag in (("", "outdoor", "outdoors", "outside") if mode=="mobile" else ("",)):
                detail = {"mode":mode, "sensor":sensor, "tag":tag}
                try:
                    detail["listed"] = fetch(api,mode,sensor,tag,found[mode],explicit[mode])
                except (requests.RequestException, KeyError, ValueError, TypeError) as ex:
                    # Save short statuses, without person-level or session-level data.
                    detail["error"] = type(ex).__name__
                    if isinstance(ex, requests.HTTPError):
                        detail["http_status"] = ex.response.status_code
                queries.append(detail)
    fixed = explicit["fixed_dormant"] | explicit["fixed_active"]
    result = {"period":[FIRST,LAST],"bounding_box":AREA,"source":"AirCasting map session listings",
              "unique_pre_term_mobile_box_candidates":len(found["mobile"]),
              "mobile_candidates_with_outdoor_title_or_tag":len(explicit["mobile"]),
              "unique_fixed_candidates_marked_outdoor":len(fixed),
              "completed_queries":sum("listed" in q for q in queries),"queries":queries}
    (HERE/"aircasting_inventory.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k!="queries"},indent=2),flush=True)


if __name__=="__main__":
    run()

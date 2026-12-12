"""Bundle the deliverables and smoke-test the scorer without the private training data."""
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from model import ROOT

README = """STA465 AirBeam project — Kevin Yamada

Open AirBeam_Report.pdf for both aims. predictions.csv contains one provisional
PM2.5 prediction in micrograms per cubic metre for each row of course revision
e9c93a302c3824e2689cfe09589c63bcbbe64bdd. The release has no setting column.
The first unnamed column is the original course identifier. Row order is preserved.

Extract the archive and run these commands from its root using Python 3.13.

    python -m pip install -r requirements.txt
    python src/predict_walks.py test.csv replay.csv

Use the course test.csv for the ten released dates. The scorer uses the stored
earlier-date models, previous-hour station cache and an offline fallback.
It treats timestamps without offsets as Toronto time. To apply updated settings,
run the same command with the revised file. Use indoor = 1 for indoors and 0
for outdoors. Blank settings follow the unlabelled fit. The response column is
pm2_5_prediction. A different set of dates requires a new training cutoff check.

For Aim 1, use the personal model with your own timestamp, lon, lat and setting.

    python src/predict.py personal_targets.csv estimates.csv --model personal

personal_readings.csv contains the personal readings by session in Toronto time,
with setting, label source, indoor setting and matched station concentration.
It omits exact GPS coordinates. The session maps are in the report.
sessions.csv contains per-session summaries. All concentrations are in µg/m³.

walk_coverage.csv and walk_validation.csv document training cutoffs and the
October sensitivity check. Instructor outcomes do not enter either calculation.
"""
FILES=["models/campus_forward.json.gz","models/personal.json","src/model.py","src/predict.py",
       "src/predict_walks.py","src/sources.py","data/reference/station31130.csv"]
REQUIREMENTS="numpy==2.4.6\nscipy==1.18.1\npandas==3.0.6\nscikit-learn==1.9.1\ntzdata==2026.5\nrequests==2.32.4\nbeautifulsoup4==4.15.0\n"


def run():
    final=ROOT/"submission/AirBeam_submission.zip"
    final.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp)
        archive=folder/"AirBeam_submission.zip"
        with zipfile.ZipFile(archive,"w",compression=zipfile.ZIP_DEFLATED) as z:
            for name in FILES:
                z.write(ROOT/name,name)
            z.write(ROOT/"report/AirBeam_Report.pdf","AirBeam_Report.pdf")
            z.write(ROOT/"submission/predictions.csv","predictions.csv")
            import pandas as pd
            sessions=pd.read_csv(ROOT/"results/sessions.csv",dtype={"session_id":str})
            personal=pd.read_csv(ROOT/"results/personal_observations.csv.gz",dtype={"session_id":str})
            personal["session"]=personal.session_id.map(sessions.set_index("session_id").session)
            assert personal.session.notna().all() and len(personal)==sessions.n.sum()
            columns=["session","time","pm","setting","setting_source","indoor_setting","same_hour"]
            safe=personal[columns].rename(columns={"time":"toronto_time","pm":"pm2_5","same_hour":"station_pm2_5"})
            z.writestr("personal_readings.csv",safe.to_csv(index=False,lineterminator="\n"))
            z.writestr("sessions.csv",sessions.drop(columns=["session_id","title"]).to_csv(index=False,lineterminator="\n"))
            for name in ("walk_coverage.csv", "walk_validation.csv"):
                z.write(ROOT/"results"/name, name)
            z.writestr("README.txt",README)
            z.writestr("requirements.txt",REQUIREMENTS)
        extracted=folder/"test"
        with zipfile.ZipFile(archive) as z:
            if z.testzip() is not None: raise ValueError("Package CRC check failed")
            z.extractall(extracted)
        # Personal table check against the session summaries after extraction.
        rows = pd.read_csv(extracted/"personal_readings.csv")
        summary = pd.read_csv(extracted/"sessions.csv").set_index("session")
        if set(rows.columns) != set(safe.columns) or not rows.setting.equals(safe.setting.reset_index(drop=True)):
            raise ValueError("Personal setting labels or exported columns changed")
        totals = rows.groupby("session").agg(n=("pm2_5","size"), mean=("pm2_5","mean"),
                                             station=("station_pm2_5","mean"), peak=("pm2_5","max"),
                                             outdoor=("setting",lambda s: s.eq("Outdoor").sum()),
                                             unknown=("setting",lambda s: s.eq("Unknown").sum()))
        pd.testing.assert_frame_equal(totals, summary[totals.columns].sort_index(),
                                      check_dtype=False, atol=1e-9, rtol=0)
        (extracted/"smoke.csv").write_text("id,timestamp,lat,lon,indoor\n007,2026-10-07 13:00:00,43.664,-79.395,0\n",encoding="utf-8")
        subprocess.run([sys.executable,"src/predict.py","smoke.csv","pred.csv","--model","personal"],cwd=extracted,check=True)
        import csv
        with (extracted/"pred.csv").open(encoding="utf-8") as fp:
            row=next(csv.DictReader(fp))
        if row["id"]!="007" or not 0<=float(row["pm2_5_prediction"])<1000:raise ValueError("Packaged scorer failed")
        source = ROOT/"data/private/official_e9c93a3.csv"
        subprocess.run([sys.executable,"src/predict_walks.py",str(source),"replay.csv"],
                       cwd=extracted,check=True)
        if (extracted/"replay.csv").read_bytes() != (extracted/"predictions.csv").read_bytes():
            raise ValueError("Packaged walk predictions differ from the report build")
        staged=final.with_suffix(".tmp")
        staged.write_bytes(archive.read_bytes());os.replace(staged,final)
    print("Verified the standalone submission package.",flush=True)


if __name__=="__main__":run()

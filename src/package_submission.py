"""Bundle the deliverables and smoke-test the scorer without the private training data."""
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from model import ROOT

README = """STA465 AirBeam project — Kevin Yamada
Open AirBeam_Report.pdf for the writeup.

To score instructor-supplied rows, extract this entire folder and run

    python -m pip install -r requirements.txt
    python src/predict.py targets.csv predictions.csv

Required columns are timestamp (or date and time), latitude and longitude.
Use indoor = 1 for indoor and 0 for outdoor. Text labels and blank settings are
also supported. Rows and IDs keep their input order. The scorer fills a recognized
empty PM2.5 column or appends pm2_5_prediction. Use --column for another name.

Naive timestamps default to Toronto time. Use --timezone UTC if appropriate.
The station cache covers September 26 through November 27, 2026.
--refresh-station retrieves official historical station values for other dates.
Without that flag scoring works offline. The fitted fallback takes over where
the previous clock-hour station value is missing. To use the personal model,
pass --model personal. The default model is the pooled campus model.

The fitted models were refit after the internal validation described in the report.
The instructor target rows were pending when this package was prepared.
"""
FILES=["models/campus.json","models/personal.json","src/model.py","src/predict.py",
       "src/sources.py","data/reference/station31130.csv"]
REQUIREMENTS="numpy==2.4.6\npandas==3.0.6\nscikit-learn==1.9.1\ntzdata==2026.5\nrequests==2.32.4\nbeautifulsoup4==4.15.0\n"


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
            z.writestr("README.txt",README)
            z.writestr("requirements.txt",REQUIREMENTS)
        extracted=folder/"test"
        with zipfile.ZipFile(archive) as z:
            if z.testzip() is not None: raise ValueError("Package CRC check failed")
            z.extractall(extracted)
        (extracted/"smoke.csv").write_text("id,timestamp,lat,lon,indoor\n007,2026-10-07 13:00:00,43.664,-79.395,0\n",encoding="utf-8")
        subprocess.run([sys.executable,"src/predict.py","smoke.csv","pred.csv"],cwd=extracted,check=True)
        import csv
        with (extracted/"pred.csv").open(encoding="utf-8") as fp:
            row=next(csv.DictReader(fp))
        if row["id"]!="007" or not 0<=float(row["pm2_5_prediction"])<1000:raise ValueError("Packaged scorer failed")
        staged=final.with_suffix(".tmp")
        staged.write_bytes(archive.read_bytes());os.replace(staged,final)
    print("Verified the standalone submission package.",flush=True)


if __name__=="__main__":run()

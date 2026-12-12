"""Run both aims, render the report and validate the submission outputs."""
import os
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"src"))
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("OMP_NUM_THREADS","1")

if __name__=="__main__":
    from datetime import datetime, timezone
    from model import WORK,save_json
    from prepare import prepare
    from analyse import run as analyse
    from diagnostics import run as diagnose
    from figures import run as figures
    from report import build,pdf
    from verify import run as verify
    from package_submission import run as package
    print("Starting AirBeam analysis",flush=True)
    prepare()
    analyse()
    diagnose()
    figures()
    import subprocess
    subprocess.run([sys.executable, str(ROOT/"experiments/factor_screen/build_walks.py")],
                   cwd=ROOT, check=True)
    pdf(build())
    verify()
    package()
    save_json(WORK/"last_run.json",dict(completed_utc=datetime.now(timezone.utc).isoformat(),
             terminal=os.environ.get("TERM_PROGRAM",""),pid=os.getpid(),
             vscode_terminal=bool(os.environ.get("TERM_PROGRAM")=="vscode" or os.environ.get("VSCODE_SHELL_INTEGRATION")),
             python=sys.version.split()[0],verification="passed"))
    print("Complete. Open report/AirBeam_Report.pdf.",flush=True)

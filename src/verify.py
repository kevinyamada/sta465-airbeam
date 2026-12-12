"""Checks that connect each deliverable back to the project data and scoring interface."""
import json
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
from pypdf import PdfReader
from model import ROOT,RES,WORK,MODELS,read_station,add_station,predict_pair
from predict import score,parse_rows


def run():
    audit=json.loads((RES/"data_audit.json").read_text())
    choice=json.loads((RES/"model_selection.json").read_text())
    p=pd.read_pickle(WORK/"personal.pkl");b=pd.read_pickle(WORK/"campus_bins.pkl")
    s=pd.read_csv(RES/"sessions.csv")
    assert int(s.n.sum())==len(p)==audit["personal_rows"]
    assert not p.duplicated(["session_id","original_utc"]).any()
    assert int(p.class_match.sum())==audit["matched"]
    assert audit["personal_rows"]==audit["matched"]+audit["added"]+audit["outside"]
    assert b.n.sum()==audit["campus_rows"]==audit["class_rows"]+audit["added"]
    assert p.loc[p.class_match,"setting"].eq("Outdoor").all()
    assert p.sampling_purpose.str.strip().ne("").all()
    assert len(set(choice["development_days"])&set(choice["test_days"]))==0
    assert max(choice["development_days"])<min(choice["test_days"])
    pred=pd.read_csv(RES/"campus_heldout_predictions.csv.gz",parse_dates=["time"])
    assert set(pred.time.dt.strftime("%Y-%m-%d"))==set(choice["test_days"])
    assert len(pred)==choice["test_bins"]
    folds=pd.read_csv(RES/"validation_folds.csv");chosen=choice["campus"]
    co=pred[pred.setting!="Unknown"].copy();co["se"]=(co[chosen]-co.pm)**2
    daily=co.groupby(co.time.dt.strftime("%Y-%m-%d")).se.mean().pow(.5)
    fs=folds[(folds.task=="campus_later_days")&(folds.subset=="labelled")&(folds.model==chosen)].set_index("fold").rmse
    assert np.allclose(daily,fs.loc[daily.index])
    assert len(PdfReader(ROOT/"report/AirBeam_Report.pdf").pages)==8
    with tempfile.TemporaryDirectory() as tmp:
        loc=Path(tmp);src=loc/"targets.csv";out=loc/"pred.csv"
        target=pd.DataFrame(dict(id=["007","003","010","004"],timestamp=["2026-10-07T17:00:00Z","2026-10-07 13:00:00","2027-03-01 12:00:00","2026-11-11 12:00:00"],
              lat=["43.664"]*4,lon=["-79.395"]*4,indoor=["0","outdoors","","1"],pm2_5=[""]*4))
        target.to_csv(src,index=False)
        expected=parse_rows(target)
        for label in ["campus","personal"]:
            result=score(src,out,model=label)
            actual=pd.read_csv(out,dtype={"id":str})
            assert actual.id.tolist()==target.id.tolist() and len(result)==len(target)
            assert actual.pm2_5.iloc[0]==actual.pm2_5.iloc[1]
            bundle=json.loads((MODELS/(label+".json")).read_text())
            vals,used=predict_pair(bundle,add_station(expected,read_station()))
            assert not used[2] and np.allclose(actual.pm2_5,vals,atol=.000001)
        alt=target.drop(columns="timestamp").iloc[:1].assign(date="2026-10-07",time="13:00:00")
        assert parse_rows(alt).time.iloc[0]==expected.time.iloc[1]
        try:
            parse_rows(target.assign(indoor="unexpected"))
        except ValueError:pass
        else:raise AssertionError("Invalid setting was accepted")
    print("Verified source counts, merged labels, held-out days, reported scores, PDF and both scoring interfaces.",flush=True)


if __name__ == "__main__":
    run()

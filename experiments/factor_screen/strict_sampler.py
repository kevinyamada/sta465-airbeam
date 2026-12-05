"""Check the frozen spatial smoother on one identifiable participant held out of training."""
import numpy as np
import pandas as pd

from discovery_audit import DISCOVERY, HERE
from model import read_station
from score_strict import METHODS
from strict_data import INPUTS, load_official
from strict_forward import forecast


def run():
    raw = load_official(DISCOVERY)
    target = raw.loc[raw.date.isin(DISCOVERY[7:]) & raw.session.notna()]
    assert target.setting.eq("Outdoor").all()
    station = read_station()
    records = []
    for day, part in target.groupby("date"):
        past = raw.loc[raw.time < pd.Timestamp(day)]
        others = past.loc[past.session.isna()]
        assert not set(past.session.dropna()).intersection(part.session)
        assert others.session.isna().all() and others.index.intersection(part.index).empty
        outputs = {}
        for schedule, history in [("ordinary", past), ("identified_sampler_withheld", others)]:
            values = forecast(history, part[INPUTS], station, methods=METHODS)
            outputs[schedule] = values
            for method in METHODS:
                errors = values[method].to_numpy() - part.pm.to_numpy()
                sse = float(errors @ errors)
                records.append(dict(day=day, schedule=schedule, model=method, readings=len(part),
                                    sessions=part.session.nunique(), train_rows=len(history),
                                    train_identified_rows=int(history.session.notna().sum()),
                                    last_training=history.time.max(), sse=sse, rmse=np.sqrt(sse/len(part))))
        if len(past) == len(others):
            np.testing.assert_array_equal(outputs["ordinary"], outputs["identified_sampler_withheld"])
    scores = pd.DataFrame(records)
    scores.to_csv(HERE/"strict_sampler_days.csv", index=False)
    for schedule, group in scores.groupby("schedule"):
        daily = group.pivot(index="day", columns="model", values="rmse")
        for method, part in group.groupby("model"):
            assert part.readings.sum() == len(target)
            print(schedule, method, "dates", len(part), "sessions", part.sessions.sum(),
                  "readings", part.readings.sum(), "daily", part.rmse.mean(),
                  "pooled", np.sqrt(part.sse.sum()/part.readings.sum()))
        print("Neighbour-average wins", (daily.neighbour_average < daily.local).sum())
    print(scores[["day", "schedule", "model", "train_identified_rows", "rmse"]].round(4).to_string(index=False))


if __name__ == "__main__":
    run()

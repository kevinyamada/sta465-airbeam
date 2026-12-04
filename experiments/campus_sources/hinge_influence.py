"""Check whether a single scored day or the choice of scoring unit explains the hinge gain."""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def compare(rows, gap, subset, omitted):
    record = dict(gap=gap, subset=subset, omitted=omitted, days=len(rows), cells=rows.cells.sum())
    for model in ("original", "hinge"):
        record[f"{model}_daily"] = rows[model].mean()
        record[f"{model}_pooled"] = np.sqrt(np.average(rows[model]**2, weights=rows.cells))
    for metric in ("daily", "pooled"):
        record[f"delta_{metric}"] = record[f"hinge_{metric}"] - record[f"original_{metric}"]
    return record


def run():
    records = []
    reference = pd.read_csv(HERE / "equal_date_fit_scores.csv")
    for gap, file in [(0, "station_hinge_scores.csv"), (2, "station_hinge_gap2_scores.csv")]:
        scores = pd.read_csv(HERE / file)
        check = reference.loc[reference.gap.eq(gap)].merge(scores, on=["day", "cells", "subset"],
                                                           validate="one_to_one")
        assert len(check) == len(scores) == 26
        np.testing.assert_allclose(check.baseline, check.original)
        for subset, rows in scores.groupby("subset"):
            assert rows.day.nunique() == len(rows) == 13
            records.append(compare(rows, gap, subset, "none"))
            for day in rows.day:
                records.append(compare(rows.loc[rows.day.ne(day)], gap, subset, day))
    results = pd.DataFrame(records)
    results.to_csv(HERE / "hinge_influence_scores.csv", index=False)
    outdoor = results.loc[results.subset.eq("outdoor")]
    print(outdoor.loc[outdoor.omitted.eq("none")].to_string(index=False))
    for gap, rows in outdoor.loc[outdoor.omitted.ne("none")].groupby("gap"):
        for metric in ("daily", "pooled"):
            delta = rows[f"delta_{metric}"]
            print(gap, metric, "gain persists", int((delta < 0).sum()), "of", len(rows),
                  "range", delta.min(), delta.max(), "largest delta omits", rows.loc[delta.idxmax(), "omitted"])


if __name__ == "__main__":
    run()

"""Test a fixed equal blend of labelled-only and missing-setting adjusted forecasts."""
import numpy as np
import pandas as pd

from temporal_gap import DEV, HERE, load_rows, adjusted_predictions, score_rows


def run():
    rows = load_rows(DEV)
    known = rows.setting.isin(["Outdoor", "Indoor"])
    records = []
    for gap, filename, adjusted_col in [
        (0, "unknown_transfer_scores.csv", "separate"),
        (2, "temporal_gap_scores.csv", "adjusted"),
    ]:
        for day in sorted(DEV)[7:]:
            test = rows.loc[rows.date.eq(day) & known]
            if test.empty:
                continue
            train = rows.loc[rows.time < pd.Timestamp(day) - pd.Timedelta(days=gap)]
            adjusted = adjusted_predictions(train, test)
            excluded = score_rows(train.loc[known.loc[train.index]], test)
            blend = (adjusted + excluded) / 2
            for subset, mask in [("all", np.ones(len(test), dtype=bool)),
                                 ("outdoor", test.setting.eq("Outdoor").to_numpy())]:
                if mask.any():
                    truth = test.pm.to_numpy()[mask]
                    loss = {k: np.sqrt(np.mean((v[mask]-truth)**2))
                            for k, v in [("adjusted", adjusted), ("exclude", excluded), ("blend", blend)]}
                    records.append(dict(gap=gap, day=day, subset=subset, cells=int(mask.sum()), **loss))
        current = pd.DataFrame(records).query("gap == @gap")
        reference = pd.read_csv(HERE / filename)
        keys = ["day", "subset", "cells"]
        reference = reference[keys + [adjusted_col, "exclude"]].rename(
            columns={adjusted_col: "ref_adjusted", "exclude": "ref_exclude"})
        paired = current.merge(reference, on=keys, validate="one_to_one")
        assert len(paired) == len(reference) == len(current)
        np.testing.assert_allclose(paired.adjusted, paired.ref_adjusted)
        np.testing.assert_allclose(paired.exclude, paired.ref_exclude)
    scores = pd.DataFrame(records)
    scores.to_csv(HERE / "setting_blend_scores.csv", index=False)
    print(scores.groupby(["gap","subset"])[["adjusted","exclude","blend"]].mean())


if __name__ == "__main__":
    run()

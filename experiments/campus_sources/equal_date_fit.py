"""Test equal total ridge training weight per date on ordinary and gapped forward folds."""
import numpy as np
import pandas as pd

from temporal_gap import DEV, HERE, adjusted_predictions, load_rows


def run():
    rows = load_rows(DEV)
    results = []
    for gap in (0, 2):
        reference_file = "station_hinge_scores.csv" if gap == 0 else "station_hinge_gap2_scores.csv"
        reference = pd.read_csv(HERE / reference_file)
        for day in sorted(DEV)[7:]:
            test = rows.loc[rows.date.eq(day) & rows.setting.isin(["Outdoor", "Indoor"])]
            if test.empty:
                continue
            train = rows.loc[rows.time < pd.Timestamp(day) - pd.Timedelta(days=gap)]
            weights = 1 / train.groupby("date").date.transform("size")
            weights /= weights.mean()
            totals = weights.groupby(train.date).sum()
            np.testing.assert_allclose(totals, len(train) / len(totals))
            baseline = adjusted_predictions(train, test)
            balanced = adjusted_predictions(train, test, sample_weight=weights)
            for subset, part in [("all", test), ("outdoor", test.loc[test.setting.eq("Outdoor")])]:
                if part.empty:
                    continue
                mask = test.index.isin(part.index)
                truth = part.pm.to_numpy()
                rmse = np.sqrt(np.mean((baseline[mask] - truth)**2))
                expected = reference.loc[reference.day.eq(day) & reference.subset.eq(subset)]
                assert len(expected) == 1 and expected.cells.item() == len(part)
                np.testing.assert_allclose(rmse, expected.original.item())
                results.append(dict(day=day, gap=gap, subset=subset, cells=len(part),
                                    baseline=rmse, balanced=np.sqrt(np.mean((balanced[mask]-truth)**2))))
    scores = pd.DataFrame(results)
    assert len(scores) == 2 * len(reference)
    scores.to_csv(HERE / "equal_date_fit_scores.csv", index=False)
    print(scores.assign(wins=scores.balanced < scores.baseline).groupby(["gap", "subset"]).agg(
        dict(baseline="mean", balanced="mean", wins="sum")))


if __name__ == "__main__":
    run()

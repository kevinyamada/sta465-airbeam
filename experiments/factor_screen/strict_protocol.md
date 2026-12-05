# Forward validation from the official class observations

## Why repeat the evaluation?

The historical cache used PM2.5, clock and GPS together to identify Kevin's readings. It also used a boundary drawn around all class coordinates to admit seven extra personal readings. Those decisions complicate a strict simulation of predicting a new walk. This replay uses only official class rows. It identifies Kevin's already-reported campus walks from timestamp and GPS alone. Only unique matches may correct the clock or supply a missing setting. Each matched class measurement enters once. All other class settings and the documented clock convention carry through.

## Lock before scoring

Use the 14 previously declared September–October discovery dates. Train on the first seven dates before scoring the next seven in order. Run the same experiment with the entire preceding calendar day excluded. Make every prediction from the target timestamp, coordinates and reported setting. Get the most recent *previous completed hour* from the independent Downtown station if present. Fit every imputation, coefficient and spatial residual using eligible training rows. Use the observed PM2.5 from the evaluation rows only after predictions are available. Exclude unknown-setting rows from scoring. Keep them in eligible training history under the existing missing-setting adjustment.

The primary comparison uses individual class readings at their actual time and GPS. Report mean daily RMSE and pooled reading RMSE. Record the indoor and outdoor breakdown, the number of days won, and whether one day's removal reverses the mean difference. Sampling dates are the comparison units. The many consecutive sensor readings do not provide independent replications. The date split is enforceable for all class rows. Session overlap can be checked directly only on identified walks because the compiled class export lacks session IDs.

Use the frozen local model as the reference. Fix two alternatives and evaluate both without changing them after scoring.

1. **Shared air conditions within an hour.** Add a penalized intercept for each training hour across settings in the base ridge fit. Use the existing ridge penalty of 15, give a new hour an offset of zero and retain the reference model's spatial residual correction. This tests whether persistent place effects have been confused with temporary citywide changes.
2. **More than one nearby point on each past walk day.** Replace the single nearest cell by a distance-weighted average of all same-setting cells on that past date within 75 m. Keep the existing 50 m Gaussian scale, nearest-distance weight per date and shrinkage constant of three. This tests whether single neighbouring cells make the local correction too noisy.

A separate, already-specified map experiment applies only to outdoor cells with no earlier nearby observation of that setting. Remove the target's whole 250 m square from earlier training data and refit. Compare the reference against a fallback using arterial length within 100 m and building coverage within 80 m. Check it on strictly prepared class cells. Keep this unfamiliar-route stress test separate from the ordinary raw-row predictions.

A candidate can be carried forward for future validation only if both raw metrics improve under both training schedules and the ordinary mean daily gain survives omitting each individual date. Report all alternatives and preserve the incumbent until fresh evidence is available. These dates have supported earlier research. The November confirmation results and the seven reserved dates must stay out of this study.

## Checks

Rebuild the inputs from the pinned source. Test whether deliberately changing held-out answers leaves predictions unchanged. Verify train/test dates and row identities, known session separation, public-hour cutoffs, and target row ordering. In the spatial experiment assert that no training cell belongs to the held-out tile. Keep fold sizes, time bounds and aggregate results in the private branch.

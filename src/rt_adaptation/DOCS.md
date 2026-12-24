# RT adaptation

The library RT comes from a prediction model that does not know the column and the gradient of the run. The RT
calibration of a run moves the whole time axis, but it cannot correct peptides that the model places too early or too
late because of their sequence. The adaptation learns this part from the identifications of the calibration.

# Input

For each identification its sequence, its calibrated RT `t` and its observed RT `o`. The residual is `r = o - t`.

# Model

**1. Correction.** `c(s)` is a ridge regression of `r` on the sequence `s`: the count of each amino acid, and the amino
acid at each of the first three and the last three positions. Residuals above 5 robust standard deviations are left
out of the fit, since they are mostly false matches.

**2. Out-of-fold corrections.** The identifications are divided into 5 folds by sequence. The correction of each
identification comes from a fit without its fold, so it shows how well the correction works on peptides that the fit
has not seen.

**3. Gain.** The identifications are divided along `t` into 10 bins of equal size. The gain of a bin is the slope of `r`
against the out-of-fold correction, limited to 0 to 1. Where the correction does not hold, for example in the wash at
the end of the gradient where all peptides elute together, the gain is near 0. Between the bins it is interpolated.

The adapted RT is `t + gain(t) · c(s)`.

# Contract

- There is no adaptation from fewer than 300 identifications, or if the out-of-fold corrections reduce the median
  absolute residual by less than 5 %.
- The caller must not adapt a library with measured RTs. The 5 % do not always prevent it.
- `out_of_fold_rt` gives the adapted RT of the identifications from the out-of-fold corrections. The RT tolerance must
  come from these values, since the fit makes the residuals of its own identifications too small.
- Targets and decoys get the same correction for the same sequence.
- The result does not depend on the order of the identifications.

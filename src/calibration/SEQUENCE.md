# Correction for the sequence

The library RT comes from a prediction model that does not know the column and the gradient of the run. The curve of the
RT calibration moves the whole time axis, but it cannot correct peptides that the model places too early or too late
because of their sequence. With the sequences, the estimator also learns this part from the identifications.

# Model

The calibrated value is `t + gain(t) · c(s)`, with `t` the value of the curve and `s` the sequence. The correction learns
from the residuals `r` of the curve, the observed value minus `t`.

**1. Correction.** `c(s)` is a ridge regression of `r` on the sequence: the count of each amino acid, and the amino acid
at each of the first three and the last three positions. Residuals above 5 robust standard deviations are left out of
the fit, since they are mostly false matches.

**2. Folds.** The peptides are divided into 5 folds by sequence, and there is one regression without each fold. A peptide
always gets the correction of the regression without its fold. No peptide thus gets a correction that learned from
it, and the residuals of the identifications show how well the correction works on all other peptides. The tolerances
can come from these residuals.

**3. Gain.** The identifications are divided along `t` into 10 bins of equal size. The gain of a bin is the slope of `r`
against the correction, limited to 0 to 1. Where the correction does not hold, for example in the wash at the end of the
gradient where all peptides elute together, the gain is near 0. Between the bins it is interpolated.

# Contract

- There is no correction from fewer than 300 identifications, or if it reduces the median absolute residual by less than
  5 %. The estimator is then the curve only.
- The caller must not give the sequences for a library with measured RTs. The 5 % do not always prevent it.
- Targets and decoys get the same correction for the same sequence.
- The correction does not depend on the order of the identifications.

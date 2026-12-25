//! The MS1 rows of the fit: the M0 and the M+1 peak of a precursor, two more measurements of its run quantities.

use rayon::prelude::*;

use super::algorithm::Group;
use crate::numeric::functions::quantile;
use crate::peak_group_quantification::Ms1Quantity;
use crate::peak_group_scoring::feature_block::FeatureBlock;

/// The values of `Ms1Quantity`, which are the intensity, the correlation and the flank of each row.
pub const N_VALUES: usize = Ms1Quantity::NAMES.len();
/// M0 and M+1
const N_ROWS: usize = 2;

// The variance of an MS1 value, see "MS1 rows" in DOCS.md.
const MIN_VARIANCE: f64 = 0.05;
const INTERCEPT: f64 = -1.085;
const SHAPE_WEIGHT: f64 = 2.189;
const FLANK_WEIGHT: f64 = 0.253;
const FLANK_OFFSET: f64 = 0.05;
const MAX_FLANK: f64 = 5.0;
const EXCESS_WEIGHT: f64 = 1.051;
const MAX_EXCESS: f64 = 6.0;
/// Share of the MS1 values of a run, those with the cleanest elution profile, that give its MS1/MS2 ratio.
const CLEAN_SHARE: f64 = 0.2;

/// Adds the MS1 rows and their variances to the precursors.
///
/// `ms1` has the shape `(n_runs, n_precursors, N_VALUES)`. `quantity` holds the first estimate of the run quantities from the
/// fragments, which gives the MS1/MS2 ratio of each run and the excess of each value.
pub fn add_ms1_rows(
    groups: &mut [Group],
    variances: &mut [Vec<f64>],
    quantity: &[Vec<f64>],
    ms1: &[f32],
) {
    let n_runs = groups.first().map_or(0, |group| group.n_runs);
    let measurement = |precursor: usize, row: usize, run: usize| {
        let start = (run * quantity.len() + precursor) * N_VALUES + row * N_VALUES / N_ROWS;
        Measurement::new(&ms1[start..start + N_VALUES / N_ROWS])
    };
    // row-major like the values of a group
    let cells: Vec<(usize, usize)> = (0..N_ROWS)
        .flat_map(|row| (0..n_runs).map(move |run| (row, run)))
        .collect();
    let log_ratio: Vec<f64> = cells
        .par_iter()
        .map(|&(row, run)| {
            clean_median(
                (0..quantity.len())
                    .map(|precursor| {
                        let m = measurement(precursor, row, run);
                        (m.log_variance, m.log_intensity - quantity[precursor][run])
                    })
                    .filter(|(_, log_ratio)| log_ratio.is_finite())
                    .collect(),
            )
        })
        .collect();
    groups
        .par_iter_mut()
        .zip(variances)
        .zip(quantity)
        .enumerate()
        .for_each(|(precursor, ((group, variance), quantity))| {
            for (&(row, run), log_ratio) in cells.iter().zip(&log_ratio) {
                let m = measurement(precursor, row, run);
                let value = m.log_intensity - log_ratio;
                let excess = (value - quantity[run]).clamp(0.0, MAX_EXCESS);
                group.values.push(value);
                variance.push(MIN_VARIANCE + (m.log_variance + EXCESS_WEIGHT * excess).exp());
            }
        });
}

struct Measurement {
    /// NaN without signal
    log_intensity: f64,
    /// Log of the variance that the elution profile gives, without `MIN_VARIANCE`
    log_variance: f64,
}

impl Measurement {
    fn new(values: &[f32]) -> Self {
        let [intensity, correlation, flank] = [values[0], values[1], values[2]].map(f64::from);
        Self {
            log_intensity: if intensity > 0.0 {
                intensity.log2()
            } else {
                f64::NAN
            },
            log_variance: INTERCEPT
                + SHAPE_WEIGHT * (1.0 - correlation.max(0.0))
                + FLANK_WEIGHT * (FLANK_OFFSET + flank.min(MAX_FLANK)).log2(),
        }
    }
}

/// The median value of the `CLEAN_SHARE` of the `(log variance, value)` pairs with the smallest variance, NaN without pairs.
fn clean_median(mut pairs: Vec<(f64, f64)>) -> f64 {
    pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    pairs.truncate((pairs.len() as f64 * CLEAN_SHARE).ceil() as usize);
    let mut values: Vec<f64> = pairs.into_iter().map(|(_, value)| value).collect();
    if values.is_empty() {
        f64::NAN
    } else {
        quantile(&mut values, 0.5)
    }
}

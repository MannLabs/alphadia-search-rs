//! Whether the fragments of a candidate share one ion mobility peak, on data with ion mobility.
//!
//! The fragments of a precursor leave the trap at the mobility of the precursor, so near the apex in retention time
//! their mobilograms have the same shape, and the MS1 peak of the precursor has it too. A fragment that matches
//! an ion of another precursor has its peak at a different mobility. The features compare each fragment
//! mobilogram with the sum of the others and locate the summed peak. Data without ion mobility gets 0.

use numpy::ndarray::{Array1, Array2, Axis};

use crate::peak_group_scoring::feature_block::feature_block;
use crate::peak_group_scoring::utils::{calculate_correlation_safe, finite_or_zero};
use crate::traits::Mobilograms;

/// Cycles on each side of the apex that the mobilograms sum.
pub const APEX_HALF_WIDTH: usize = 1;
/// Standard deviation in scans of the Gaussian that smooths the mobilograms; the scans sample single ions.
const SMOOTHING_SIGMA_SCANS: f32 = 2.0;
/// A fragment with a correlation above this counts as co-mobile.
const COMOBILE_CORRELATION: f32 = 0.5;

feature_block! {
    /// The ion mobility features of one candidate.
    pub struct MobilityFeatures {
        /// intensity-weighted mean correlation of each fragment mobilogram with the sum of the other fragments
        pub mobility_corr: f32,
        /// share of the fragments with signal whose correlation is above COMOBILE_CORRELATION
        pub mobility_comobile_share: f32,
        /// FWHM of the summed fragment mobilogram in 1/K0
        pub mobility_fwhm: f32,
        /// distance in 1/K0 of the apex of the summed fragment mobilogram from the expected mobility
        pub mobility_apex_delta: f32,
        /// intensity-weighted standard deviation of the mobility of the fragment peaks in 1/K0
        pub mobility_apex_spread: f32,
        /// correlation of the MS1 mobilogram with the summed fragment mobilogram
        pub mobility_ms1_corr: f32,
    }
}

/// The cycles of the mobilograms: the apex and APEX_HALF_WIDTH cycles on each side, within the candidate.
pub fn apex_cycles(cycle_start: usize, cycle_center: usize, cycle_stop: usize) -> (usize, usize) {
    (
        cycle_center
            .saturating_sub(APEX_HALF_WIDTH)
            .max(cycle_start),
        (cycle_center + APEX_HALF_WIDTH + 1).min(cycle_stop),
    )
}

/// The width in 1/K0 of the summed fragment mobilogram at half its maximum. None without fragment signal.
pub fn observed_fwhm(mobilograms: &Mobilograms) -> Option<f32> {
    if mobilograms.mobility.len() < 2 || mobilograms.fragments.nrows() == 0 {
        return None;
    }
    let summed: Array1<f32> = smooth_rows(&mobilograms.fragments).sum_axis(Axis(0));
    (summed.sum() > 0.0).then(|| {
        fwhm(
            summed.as_slice().expect("an owned Array1 is contiguous"),
            &mobilograms.mobility,
        )
    })
}

/// The features from the mobilograms of a candidate and its expected mobility (1/K0).
pub fn calculate_mobility_features(
    mobilograms: &Mobilograms,
    expected_mobility: f32,
) -> MobilityFeatures {
    let num_scans = mobilograms.mobility.len();
    if num_scans < 2 || mobilograms.fragments.nrows() == 0 {
        return MobilityFeatures::default();
    }
    let smoothed = smooth_rows(&mobilograms.fragments);
    let summed: Array1<f32> = smoothed.sum_axis(Axis(0));
    let total: f32 = summed.sum();
    if total <= 0.0 {
        return MobilityFeatures::default();
    }

    let mut weighted_corr = 0.0;
    let mut weight = 0.0;
    let mut with_signal = 0usize;
    let mut comobile = 0usize;
    let mut apex_mobility = Vec::new();
    for row in smoothed.rows() {
        let intensity: f32 = row.sum();
        if intensity <= 0.0 {
            continue;
        }
        with_signal += 1;
        let others: Vec<f32> = summed.iter().zip(row.iter()).map(|(s, r)| s - r).collect();
        let correlation = finite_or_zero(calculate_correlation_safe(
            row.as_slice()
                .expect("rows of a standard-layout array are contiguous"),
            &others,
        ));
        weighted_corr += correlation * intensity;
        weight += intensity;
        if correlation > COMOBILE_CORRELATION {
            comobile += 1;
        }
        apex_mobility.push((mobilograms.mobility[argmax(row.iter().copied())], intensity));
    }

    let apex = argmax(summed.iter().copied());
    let mean_apex = weighted_mean(&apex_mobility);
    let spread = weighted_mean(
        &apex_mobility
            .iter()
            .map(|(m, w)| ((m - mean_apex).powi(2), *w))
            .collect::<Vec<_>>(),
    )
    .sqrt();
    let ms1_smoothed = smooth(&mobilograms.ms1);
    let ms1_corr = if ms1_smoothed.len() == num_scans {
        calculate_correlation_safe(
            &ms1_smoothed,
            summed.as_slice().expect("an owned Array1 is contiguous"),
        )
    } else {
        0.0
    };
    MobilityFeatures {
        mobility_corr: finite_or_zero(weighted_corr / weight),
        mobility_comobile_share: comobile as f32 / with_signal as f32,
        mobility_fwhm: finite_or_zero(fwhm(
            summed.as_slice().expect("contiguous"),
            &mobilograms.mobility,
        )),
        mobility_apex_delta: finite_or_zero((mobilograms.mobility[apex] - expected_mobility).abs()),
        mobility_apex_spread: finite_or_zero(spread),
        mobility_ms1_corr: finite_or_zero(ms1_corr),
    }
}

fn argmax(values: impl Iterator<Item = f32>) -> usize {
    values
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .map_or(0, |(i, _)| i)
}

fn weighted_mean(values: &[(f32, f32)]) -> f32 {
    let weight: f32 = values.iter().map(|(_, w)| w).sum();
    values.iter().map(|(v, w)| v * w).sum::<f32>() / weight
}

/// Width in 1/K0 of the scans at or above half the maximum of `values`.
fn fwhm(values: &[f32], mobility: &[f32]) -> f32 {
    let maximum = values.iter().copied().fold(0.0, f32::max);
    let above = values.iter().filter(|&&v| v >= 0.5 * maximum).count();
    let scan_width =
        (mobility[0] - mobility[mobility.len() - 1]).abs() / (mobility.len() - 1) as f32;
    above as f32 * scan_width
}

fn gaussian_kernel() -> Vec<f32> {
    let radius = (3.0 * SMOOTHING_SIGMA_SCANS).ceil() as i32;
    let kernel: Vec<f32> = (-radius..=radius)
        .map(|x| (-0.5 * (x as f32 / SMOOTHING_SIGMA_SCANS).powi(2)).exp())
        .collect();
    let sum: f32 = kernel.iter().sum();
    kernel.into_iter().map(|k| k / sum).collect()
}

/// `values` convolved with the Gaussian kernel, the same length; scans outside count as 0.
fn smooth(values: &[f32]) -> Vec<f32> {
    let kernel = gaussian_kernel();
    let radius = (kernel.len() / 2) as isize;
    (0..values.len() as isize)
        .map(|i| {
            kernel
                .iter()
                .enumerate()
                .filter_map(|(k, w)| {
                    let j = i + k as isize - radius;
                    (0..values.len() as isize)
                        .contains(&j)
                        .then(|| w * values[j as usize])
                })
                .sum()
        })
        .collect()
}

fn smooth_rows(rows: &Array2<f32>) -> Array2<f32> {
    let mut out = Array2::zeros(rows.raw_dim());
    for (i, row) in rows.rows().into_iter().enumerate() {
        let smoothed = smooth(&row.to_vec());
        out.row_mut(i).assign(&Array1::from_vec(smoothed));
    }
    out
}

#[cfg(test)]
mod tests;

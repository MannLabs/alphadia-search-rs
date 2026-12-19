//! Co-elution of a candidate's fragments against a reference that a weak peptide still has.
//!
//! The other co-elution features compare each fragment with the median profile of all fragments. With few fragments
//! above the noise, as in weak peptides, that median is mostly empty, and every correlation is low. Here the reference
//! is the fragment that co-elutes best with the strongest fragments (`ref_best_`), or the library-weighted sum of the
//! other fragments (`ref_weighted_`, `ref_fit_`). The signal-to-noise features (`ref_snr_`) compare the apex with
//! the flanks of the XIC.
//!
//! The fragments are ranked by library intensity; `TOP` of them count as the strongest. The features depend on the
//! candidate alone. They use no labels.

use numpy::ndarray::Array2;

use crate::peak_group_scoring::feature_block::feature_block;

/// Cycles on each side of the apex whose XICs are correlated
pub const NEAR: usize = 3;
/// The strongest fragments by library intensity
pub const TOP: usize = 6;
/// Cycles at each end of the context XIC that give the flank intensity
pub const FLANK: usize = 3;
/// Smoothing of each XIC before the correlations: weights of the cycle before, the cycle, and the cycle after
const SMOOTH: [f64; 3] = [0.25, 0.5, 0.25];
/// A fragment co-elutes with the reference above this correlation
const COELUTING: f64 = 0.8;
/// Floor of a denominator that can be 0
const EPSILON: f64 = 1e-9;

feature_block! {
    /// The reference-shape features of one candidate.
    pub struct ReferenceShapeFeatures {
        /// sum of the correlations of the other fragments with the best fragment, the one among the `TOP` strongest
        /// with the largest sum of correlations with all others
        pub ref_best_sum: f32,
        /// the same over the `TOP` strongest fragments
        pub ref_best_sum_top: f32,
        /// library-weighted mean of the correlations with the best fragment
        pub ref_best_lib: f32,
        /// rank of the best fragment by library intensity
        pub ref_best_rank: f32,
        /// the largest correlation with the best fragment
        pub ref_best_1: f32,
        /// the second largest
        pub ref_best_2: f32,
        /// the third largest
        pub ref_best_3: f32,
        /// the fourth largest
        pub ref_best_4: f32,
        /// the fifth largest
        pub ref_best_5: f32,
        /// mean correlation of the pairs of the `TOP` strongest fragments
        pub ref_pair_mean_top: f32,
        /// library-weighted mean correlation of all pairs of fragments
        pub ref_pair_lib: f32,
        /// library-weighted mean correlation of each fragment with the library-weighted sum of the others
        pub ref_weighted_lib: f32,
        /// mean of these correlations over the `TOP` strongest fragments
        pub ref_weighted_mean_top: f32,
        /// number of fragments whose correlation is above `COELUTING`
        pub ref_weighted_coeluting: f32,
        /// cosine of the library with the intensities fitted to the sum of the others
        pub ref_fit_cosine: f32,
        /// the same on square roots (Bhattacharyya coefficient)
        pub ref_fit_cosine_sqrt: f32,
        /// fitted intensity capped at what the median abundance of the strongest fragments explains, over that
        /// abundance
        pub ref_fit_clipped: f32,
        /// the capped fitted intensity over the observed intensity
        pub ref_fit_explained: f32,
        /// share of the observed intensity that the fit leaves
        pub ref_fit_residual: f32,
        /// cycles between the apex and the maximum of the library-weighted sum
        pub ref_weighted_apex_off: f32,
        /// library-weighted mean of log2 of each fragment's apex over its flank
        pub ref_snr_lib: f32,
        /// mean of these over the `TOP` strongest fragments
        pub ref_snr_top: f32,
        /// number of fragments whose apex is more than twice their flank
        pub ref_snr_count: f32,
        /// log2 of the apex of the library-weighted sum over its flank
        pub ref_snr_profile: f32,
        /// library share of the fragments without signal in the apex cycle
        pub ref_missing_lib: f32,
    }
}

/// The reference-shape features of one candidate.
///
/// `dense_xic` holds the fragment XICs (fragments x cycles) around the candidate, `apex` is the column of its apex
/// cycle, and `library_intensities` holds one value per fragment. All features are 0 if the XIC rows do not match
/// the fragments, or if the XIC does not reach `NEAR + 1` cycles on both sides of the apex.
pub fn calculate_reference_shape_features(
    dense_xic: &Array2<f32>,
    apex: usize,
    library_intensities: &[f32],
) -> ReferenceShapeFeatures {
    let (n, cycles) = dense_xic.dim();
    if n == 0 || n != library_intensities.len() || apex < NEAR + 1 || apex + NEAR + 1 >= cycles {
        return ReferenceShapeFeatures::default();
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| library_intensities[b].total_cmp(&library_intensities[a]));
    let library_total: f64 = library_intensities.iter().map(|&x| x as f64).sum();
    let share: Vec<f64> = order
        .iter()
        .map(|&f| library_intensities[f] as f64 / library_total.max(EPSILON))
        .collect();
    let raw: Vec<Vec<f64>> = order
        .iter()
        .map(|&f| dense_xic.row(f).iter().map(|&x| x as f64).collect())
        .collect();
    let smooth: Vec<Vec<f64>> = raw
        .iter()
        .map(|xic| {
            (apex - NEAR..=apex + NEAR)
                .map(|c| SMOOTH[0] * xic[c - 1] + SMOOTH[1] * xic[c] + SMOOTH[2] * xic[c + 1])
                .collect()
        })
        .collect();
    let top = TOP.min(n);

    let mut features = ReferenceShapeFeatures::default();
    best_fragment(&smooth, &share, top, &mut features);
    let total = weighted_fit(&smooth, &share, top, &mut features);
    signal_to_noise(&raw, &smooth, &share, &total, apex, top, &mut features);
    features
}

/// The `ref_best_` and `ref_pair_` features.
fn best_fragment(
    smooth: &[Vec<f64>],
    share: &[f64],
    top: usize,
    features: &mut ReferenceShapeFeatures,
) {
    let pair: Vec<Vec<f64>> = smooth
        .iter()
        .enumerate()
        .map(|(f, a)| {
            smooth
                .iter()
                .enumerate()
                .map(|(g, b)| if f == g { 0.0 } else { correlation(a, b) })
                .collect()
        })
        .collect();
    let best = (0..top)
        .max_by(|&a, &b| {
            let sum = |f: usize| pair[f].iter().sum::<f64>();
            sum(a).total_cmp(&sum(b)).then(b.cmp(&a))
        })
        .unwrap_or(0);
    let to_best = &pair[best];
    let mut ordered = to_best.clone();
    ordered.sort_by(|a, b| b.total_cmp(a));
    let largest = |k: usize| ordered.get(k).copied().unwrap_or(0.0) as f32;

    features.ref_best_sum = to_best.iter().sum::<f64>() as f32;
    features.ref_best_sum_top = to_best[..top].iter().sum::<f64>() as f32;
    features.ref_best_lib = (to_best.iter().zip(share).map(|(r, s)| r * s).sum::<f64>()
        / (1.0 - share[best]).max(EPSILON)) as f32;
    features.ref_best_rank = best as f32;
    features.ref_best_1 = largest(0);
    features.ref_best_2 = largest(1);
    features.ref_best_3 = largest(2);
    features.ref_best_4 = largest(3);
    features.ref_best_5 = largest(4);
    if top > 1 {
        let top_sum: f64 = pair[..top].iter().map(|row| row[..top].iter().sum::<f64>()).sum();
        features.ref_pair_mean_top = (top_sum / (top * (top - 1)) as f64) as f32;
    }
    let weighted: f64 = pair
        .iter()
        .zip(share)
        .map(|(row, a)| row.iter().zip(share).map(|(r, b)| r * a * b).sum::<f64>())
        .sum();
    let squares: f64 = share.iter().map(|s| s * s).sum();
    features.ref_pair_lib = (weighted / (1.0 - squares).max(EPSILON)) as f32;
}

/// The `ref_weighted_` and `ref_fit_` features. Returns the library-weighted sum of the smoothed XICs.
fn weighted_fit(
    smooth: &[Vec<f64>],
    share: &[f64],
    top: usize,
    features: &mut ReferenceShapeFeatures,
) -> Vec<f64> {
    let n = smooth.len();
    let width = smooth[0].len();
    let total: Vec<f64> = (0..width)
        .map(|c| (0..n).map(|f| share[f] * smooth[f][c]).sum())
        .collect();
    let (own, fit): (Vec<f64>, Vec<f64>) = smooth
        .iter()
        .zip(share)
        .map(|(xic, s)| {
            let others: Vec<f64> = total.iter().zip(xic).map(|(t, x)| t - s * x).collect();
            let own = correlation(xic, &others);
            let square: f64 = others.iter().map(|x| x * x).sum();
            if square > 0.0 && own > 0.0 {
                let dot: f64 = xic.iter().zip(&others).map(|(x, o)| x * o).sum();
                // back to intensities on one scale: each fit is to a reference without the fragment
                (own, dot / square * others.iter().sum::<f64>())
            } else {
                (own, 0.0)
            }
        })
        .unzip();
    let observed: f64 = smooth.iter().flatten().sum();

    features.ref_weighted_lib = own.iter().zip(share).map(|(r, s)| r * s).sum::<f64>() as f32;
    features.ref_weighted_mean_top = (own[..top].iter().sum::<f64>() / top as f64) as f32;
    features.ref_weighted_coeluting = own.iter().filter(|&&r| r > COELUTING).count() as f32;
    let fit_squares: f64 = fit.iter().map(|x| x * x).sum();
    let share_squares: f64 = share.iter().map(|s| s * s).sum();
    let size = (fit_squares * share_squares).sqrt();
    if size > 0.0 {
        let dot: f64 = fit.iter().zip(share).map(|(x, s)| x * s).sum();
        features.ref_fit_cosine = (dot / size) as f32;
    }
    let size = (fit.iter().sum::<f64>() * share.iter().sum::<f64>()).sqrt();
    if size > 0.0 {
        features.ref_fit_cosine_sqrt =
            (fit.iter().zip(share).map(|(x, s)| (x * s).sqrt()).sum::<f64>() / size) as f32;
    }
    // The abundance as the median ratio to the library; interference only adds, so what is above it does not count.
    let scale = median((0..top).map(|f| fit[f] / share[f].max(EPSILON)).collect());
    if scale > 0.0 {
        let clipped: f64 = fit.iter().zip(share).map(|(x, s)| x.min(scale * s)).sum();
        features.ref_fit_clipped = (clipped / scale) as f32;
        features.ref_fit_explained = (clipped / observed.max(EPSILON)) as f32;
    }
    features.ref_fit_residual = (1.0 - fit.iter().sum::<f64>() / observed.max(EPSILON)) as f32;
    let maximum = (0..width)
        .max_by(|&a, &b| total[a].total_cmp(&total[b]).then(b.cmp(&a)))
        .unwrap_or(NEAR);
    features.ref_weighted_apex_off = maximum.abs_diff(NEAR) as f32;
    total
}

/// The `ref_snr_` features and `ref_missing_lib`.
fn signal_to_noise(
    raw: &[Vec<f64>],
    smooth: &[Vec<f64>],
    share: &[f64],
    total: &[f64],
    apex: usize,
    top: usize,
    features: &mut ReferenceShapeFeatures,
) {
    let cycles = raw[0].len();
    let flank_cycles = FLANK.min(cycles / 2);
    let flank: Vec<f64> = raw
        .iter()
        .map(|xic| {
            let before: f64 = xic[..flank_cycles].iter().sum();
            let after: f64 = xic[cycles - flank_cycles..].iter().sum();
            (before + after) / (2 * flank_cycles).max(1) as f64
        })
        .collect();
    let ratio: Vec<f64> = smooth
        .iter()
        .zip(&flank)
        .map(|(xic, f)| ((xic[NEAR] + 1.0) / (f + 1.0)).log2())
        .collect();
    features.ref_snr_lib = ratio.iter().zip(share).map(|(r, s)| r * s).sum::<f64>() as f32;
    features.ref_snr_top = (ratio[..top].iter().sum::<f64>() / top as f64) as f32;
    features.ref_snr_count = ratio.iter().filter(|&&r| r > 1.0).count() as f32;
    let weighted_flank: f64 = share.iter().zip(&flank).map(|(s, f)| s * f).sum();
    features.ref_snr_profile = ((total[NEAR] + 1.0) / (weighted_flank + 1.0)).log2() as f32;
    features.ref_missing_lib = raw
        .iter()
        .zip(share)
        .filter(|(xic, _)| xic[apex] == 0.0)
        .map(|(_, s)| s)
        .sum::<f64>() as f32;
}

/// Pearson correlation, 0 if either input is constant.
fn correlation(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len() as f64;
    let mean_a = a.iter().sum::<f64>() / n;
    let mean_b = b.iter().sum::<f64>() / n;
    let (mut ab, mut aa, mut bb) = (0.0, 0.0, 0.0);
    for (x, y) in a.iter().zip(b) {
        let (x, y) = (x - mean_a, y - mean_b);
        ab += x * y;
        aa += x * x;
        bb += y * y;
    }
    let norm = (aa * bb).sqrt();
    if norm > 0.0 {
        ab / norm
    } else {
        0.0
    }
}

/// Median, the mean of the two middle values for an even count.
fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(|a, b| a.total_cmp(b));
    let n = values.len();
    match n {
        0 => 0.0,
        _ if n.is_multiple_of(2) => (values[n / 2 - 1] + values[n / 2]) / 2.0,
        _ => values[n / 2],
    }
}

#[cfg(test)]
mod tests;

//! Ridge regression of the RT residuals on the peptide sequence. `DOCS.md` gives the model.

use std::hash::Hasher;

use rustc_hash::FxHasher;

use crate::numeric::linear_algebra::solve_positive_definite;

/// Letters A to Z
const LETTERS: usize = 26;
/// Number of positions at each end of the sequence that have their own features
const TERMINAL: usize = 3;
/// The counts of the amino acids, then the amino acid at each terminal position
const NUM_FEATURES: usize = LETTERS * (1 + 2 * TERMINAL);
/// Ridge penalty of each weight, in identifications
const PENALTY: f64 = 10.0;
const NUM_FOLDS: usize = 5;
const NUM_GAIN_BINS: usize = 10;
/// Fewer identifications give no adaptation: a gain bin needs about 30.
const MIN_IDENTIFICATIONS: usize = 300;
/// Residuals above this many robust standard deviations are left out of the fit.
const MAX_DEVIATIONS: f64 = 5.0;
/// Standard deviation of a normal distribution with a median absolute deviation of 1
const SD_PER_MAD: f64 = 1.4826;
/// The adaptation is used if it lowers the median absolute residual at least to this share.
const MAX_REMAINING_RESIDUAL: f64 = 0.95;

/// An identification of the calibration
pub struct Identification<'a> {
    pub sequence: &'a [u8],
    /// Calibrated RT
    pub rt: f64,
    /// Observed minus calibrated RT
    pub residual: f64,
}

/// The features of `sequence` that are 1. An amino acid that occurs several times is given several times.
fn features(sequence: &[u8]) -> impl Iterator<Item = usize> + Clone + '_ {
    let letters = sequence.iter().enumerate();
    letters
        .filter(|(_, letter)| letter.is_ascii_uppercase())
        .flat_map(|(from_start, letter)| {
            let letter = usize::from(letter - b'A');
            let from_end = sequence.len() - 1 - from_start;
            let first = (from_start < TERMINAL).then(|| 1 + from_start);
            let last = (from_end < TERMINAL).then(|| 1 + TERMINAL + from_end);
            let blocks = [Some(0), first, last].into_iter().flatten();
            blocks.map(move |block| block * LETTERS + letter)
        })
}

/// The RT correction of a sequence in seconds
#[derive(Clone, Debug)]
struct Correction {
    weights: Vec<f64>,
    intercept: f64,
}

impl Correction {
    /// Ridge regression with an unpenalised intercept. `identifications` must not be empty.
    fn fit(identifications: &[&Identification]) -> Self {
        let n = identifications.len() as f64;
        let mut products = vec![0.0; NUM_FEATURES * NUM_FEATURES];
        let mut mean = vec![0.0; NUM_FEATURES];
        let mut right_hand_side = vec![0.0; NUM_FEATURES];
        for identification in identifications {
            let features = features(identification.sequence);
            for a in features.clone() {
                mean[a] += 1.0 / n;
                right_hand_side[a] += identification.residual;
                for b in features.clone() {
                    products[a * NUM_FEATURES + b] += 1.0;
                }
            }
        }
        let residuals = identifications.iter().map(|i| i.residual);
        let mean_residual = residuals.sum::<f64>() / n;
        for a in 0..NUM_FEATURES {
            right_hand_side[a] -= n * mean[a] * mean_residual;
            for b in 0..NUM_FEATURES {
                products[a * NUM_FEATURES + b] -= n * mean[a] * mean[b];
            }
            products[a * NUM_FEATURES + a] += PENALTY;
        }
        let weights = solve_positive_definite(&products, &right_hand_side);
        let of_mean: f64 = weights.iter().zip(&mean).map(|(w, m)| w * m).sum();
        Self {
            weights,
            intercept: mean_residual - of_mean,
        }
    }

    fn of(&self, sequence: &[u8]) -> f64 {
        self.intercept + features(sequence).map(|f| self.weights[f]).sum::<f64>()
    }
}

/// The share of the correction to use along the calibrated RT
#[derive(Clone, Debug)]
struct Gain {
    /// Mean calibrated RT of each bin, ascending
    rt: Vec<f64>,
    gain: Vec<f64>,
}

impl Gain {
    /// `corrections` are the out-of-fold corrections of the identifications.
    fn fit(identifications: &[&Identification], corrections: &[f64]) -> Self {
        let mut order: Vec<usize> = (0..identifications.len()).collect();
        // the residual and the correction decide between identifications with the same RT, not their order
        let key = |i: usize| {
            (
                identifications[i].rt,
                identifications[i].residual,
                corrections[i],
            )
        };
        order.sort_by(|&a, &b| {
            let (a, b) = (key(a), key(b));
            a.0.total_cmp(&b.0)
                .then(a.1.total_cmp(&b.1))
                .then(a.2.total_cmp(&b.2))
        });
        let bins = order.chunks(order.len().div_ceil(NUM_GAIN_BINS));
        let (rt, gain) = bins
            .map(|bin| {
                let rt: f64 = bin.iter().map(|&i| identifications[i].rt).sum();
                let (mut product, mut square) = (0.0, 0.0);
                for &i in bin {
                    product += identifications[i].residual * corrections[i];
                    square += corrections[i] * corrections[i];
                }
                let slope = if square > 0.0 { product / square } else { 0.0 };
                (rt / bin.len() as f64, slope.clamp(0.0, 1.0))
            })
            .unzip();
        Self { rt, gain }
    }

    fn at(&self, rt: f64) -> f64 {
        let next = self.rt.partition_point(|&center| center <= rt);
        if next == 0 {
            return self.gain[0];
        }
        if next == self.rt.len() {
            return self.gain[next - 1];
        }
        let (start, stop) = (self.rt[next - 1], self.rt[next]);
        let part = (rt - start) / (stop - start);
        self.gain[next - 1] + part * (self.gain[next] - self.gain[next - 1])
    }
}

/// Adapts the calibrated RT of a run to the sequence.
#[derive(Clone, Debug)]
pub struct Adaptation {
    correction: Correction,
    gain: Gain,
}

impl Adaptation {
    /// Returns the adaptation and the out-of-fold adapted RT of each identification. None if it does not help.
    pub fn fit(identifications: &[Identification]) -> Option<(Self, Vec<f64>)> {
        let median_residual = median_abs(identifications.iter().map(|i| i.residual))?;
        let limit = MAX_DEVIATIONS * SD_PER_MAD * median_residual;
        let is_fitted = |i: &&Identification| i.residual.abs() <= limit;
        let fitted: Vec<&Identification> = identifications.iter().filter(is_fitted).collect();
        if fitted.len() < MIN_IDENTIFICATIONS {
            return None;
        }
        let folds: Vec<Correction> = (0..NUM_FOLDS)
            .map(|fold| {
                let others = fitted.iter().filter(|i| fold_of(i.sequence) != fold);
                let others: Vec<&Identification> = others.copied().collect();
                (!others.is_empty()).then(|| Correction::fit(&others))
            })
            .collect::<Option<_>>()?;
        let out_of_fold = |i: &Identification| folds[fold_of(i.sequence)].of(i.sequence);

        let corrections: Vec<f64> = fitted.iter().map(|i| out_of_fold(i)).collect();
        let gain = Gain::fit(&fitted, &corrections);
        let shifts: Vec<f64> = identifications
            .iter()
            .map(|i| gain.at(i.rt) * out_of_fold(i))
            .collect();
        let remaining = identifications.iter().zip(&shifts);
        let remaining = median_abs(remaining.map(|(i, shift)| i.residual - shift))?;
        if remaining >= MAX_REMAINING_RESIDUAL * median_residual {
            return None;
        }
        let adapted = identifications.iter().zip(&shifts);
        let adapted = adapted.map(|(i, shift)| i.rt + shift).collect();
        let correction = Correction::fit(&fitted);
        Some((Self { correction, gain }, adapted))
    }

    /// The adapted RT of a peptide with the calibrated RT `rt`.
    pub fn adapt(&self, sequence: &[u8], rt: f64) -> f64 {
        rt + self.gain.at(rt) * self.correction.of(sequence)
    }
}

/// The same peptide is always in the same fold.
fn fold_of(sequence: &[u8]) -> usize {
    let mut hasher = FxHasher::default();
    sequence.iter().for_each(|&letter| hasher.write_u8(letter));
    (hasher.finish() >> 32) as usize % NUM_FOLDS
}

/// None without values
fn median_abs(values: impl Iterator<Item = f64>) -> Option<f64> {
    let mut values: Vec<f64> = values.map(f64::abs).collect();
    let middle = values.len() / 2;
    (!values.is_empty()).then(|| *values.select_nth_unstable_by(middle, f64::total_cmp).1)
}

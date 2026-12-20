//! Fragment mass-accuracy block (final feature set only).
//!
//! The mass tolerance is set by the faint ions: an ion seen with a few charges is measured to a few ppm, a bright one
//! to well under 1 ppm. A mean absolute error inside the tolerance treats both alike. This block scores the mass error
//! of each fragment hit at the apex scan against what a real fragment of that intensity and ion length shows in this
//! run.
//!
//! The hits are binned by intensity (`NUM_INTENSITY_BINS` quantile bins of log10 intensity) and by ion length
//! (`ion_class`): a chance hit on a short ion is mostly a real ion of the same composition, so it is as accurate as a
//! real fragment, while a chance hit on a long ion falls anywhere in the tolerance. Per cell, the error histogram of
//! the hits of the reference candidates (the best-ranked candidates with the highest selection scores: mostly real
//! peptides) over that of the hits of all candidates (mostly chance) is the likelihood ratio of a hit. Targets and
//! decoys enter alike, so the model is the same for every candidate (`MassModel`).
//! - `mass_llr_apex`: sum of the log ratios of the candidate's apex hits, in nats.
//! - `mass_llr_expected`: that sum for a real peptide with hits of the same intensities and ion lengths, on average.
//! - `mass_llr_z`: (`mass_llr_apex` - `mass_llr_expected`) over the spread of the sum of a real peptide: whether the
//!   hits are as accurate as real hits of their intensity. It does not grow with the number or the brightness of the
//!   hits, so a faint real peptide scores like a bright one.
//!
//! The second part reads the peaks around each fragment in a window `WIDE_TOLERANCE_FACTOR` times the mass tolerance
//! at the apex scan (`WideObservation`): the peaks beside the tolerance window measure how crowded the spectrum is
//! around the candidate's fragments, which is the chance level of its hits.
//! - `mass_near_misses`: fragments with peaks in the wide window but none within the tolerance.
//! - `mass_side_density`: log10 of the peaks beside the tolerance window per ppm and fragment.
//! - `mass_hit_excess`: fragments with a peak inside the tolerance window minus the number that this density gives by
//!   chance.
//! - `mass_hit_surprise`: the hits times the surprisal of one chance hit at this density, in nats: a hit in a quiet
//!   spectrum counts more than one in a crowded spectrum.
//!
//! Each candidate keeps a small `MassEvidence` (its apex hits); the cross-candidate step of the block
//! (`set_cross_candidate_fields`) fits the model on the evidence of all candidates and fills the first three values.
//! All values are finite.

use rayon::prelude::*;

use crate::peak_group_scoring::cross_candidate::CrossCandidateInput;
use crate::peak_group_scoring::feature_block::feature_block;
use crate::peak_group_scoring::features::CandidateFeature;

/// Share of the best-ranked candidates, by selection score, whose hits are the reference of the model.
const REFERENCE_SHARE: f64 = 0.03;
/// Reference hits below which no model is fitted; the model values of the block are then 0.
const MIN_REFERENCE_HITS: usize = 2_000;
pub(super) const NUM_INTENSITY_BINS: usize = 8;
pub(super) const NUM_ION_CLASSES: usize = 3;
/// Ions up to this number of residues are short, up to `MID_ION_MAX` mid, longer ones long.
const SHORT_ION_MAX: u8 = 3;
const MID_ION_MAX: u8 = 7;
/// Bins of the error histogram over the mass tolerance window.
pub(super) const NUM_ERROR_BINS: usize = 30;
/// Gaussian smoothing of the histograms in bins and its kernel half-width.
const SMOOTH_SIGMA_BINS: f64 = 1.0;
const SMOOTH_KERNEL_HALF: i64 = 4;
const PSEUDO_COUNT: f64 = 1.0;
/// Bound of the log ratio of one hit: one hit must not decide for or against a candidate.
const MAX_ABS_LOG_RATIO: f64 = 4.0;
/// Width of the wide window in units of the mass tolerance.
pub const WIDE_TOLERANCE_FACTOR: f32 = 10.0 / 3.0;
/// Peaks beside the tolerance window that every candidate is credited with, so that the density is never 0.
const SIDE_PEAK_PRIOR: f32 = 0.5;
/// Floor of the chance probability of a hit, which bounds the surprisal of one hit.
const MIN_CHANCE_HIT: f32 = 1e-3;

feature_block! {
    /// The fragment mass-accuracy features of one candidate.
    pub struct MassEvidenceFeatures {
        /// sum of the mass-error log likelihood ratios of the apex hits
        pub mass_llr_apex: f32,
        /// that sum for a real peptide with the same hits, on average
        pub mass_llr_expected: f32,
        /// standardised difference of the two: accuracy of the hits against real hits of their intensity
        pub mass_llr_z: f32,
        /// fragments with peaks in the wide window at the apex scan but none within the tolerance
        pub mass_near_misses: f32,
        /// log10 of the peaks beside the tolerance window per ppm and fragment
        pub mass_side_density: f32,
        /// fragments with a peak inside the tolerance window minus the chance expectation from the side density
        pub mass_hit_excess: f32,
        /// surprisal of the hits under the chance level of the side density alone, in nats
        pub mass_hit_surprise: f32,
    }
}

/// One fragment hit at the apex scan.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MassHit {
    pub error_ppm: f32,
    pub log10_intensity: f32,
    pub ion_class: u8,
}

/// What one candidate hands to the cross-candidate step: its apex hits (9 bytes each, at most one per fragment) and
/// its selection score. The default (no hits) is the evidence of a candidate without the block.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MassEvidence {
    pub hits: Vec<MassHit>,
    pub selection_score: f32,
}

/// The peaks around the fragments of a candidate at its apex scan: one entry per fragment.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct WideObservation {
    /// peaks within the wide window of each fragment
    pub num_peaks: Vec<u32>,
    /// whether a peak is within the mass tolerance of each fragment
    pub hit: Vec<bool>,
}

/// Ion length class of a fragment with `fragment_number` residues.
pub fn ion_class(fragment_number: u8) -> u8 {
    u8::from(fragment_number > SHORT_ION_MAX) + u8::from(fragment_number > MID_ION_MAX)
}

/// Mass error of an observed m/z against the fragment m/z in ppm.
pub fn error_ppm(observed_mz: f32, fragment_mz: f32) -> f32 {
    ((observed_mz as f64 - fragment_mz as f64) / fragment_mz as f64 * 1e6) as f32
}

/// The apex hits of a candidate.
///
/// * `apex_intensity`, `apex_mz` - monoisotopic intensity and observed m/z of each fragment at the apex scan, 0
///   without signal
/// * `fragment_mz`, `fragment_number` - search m/z and number of residues of each fragment
pub fn mass_evidence(
    apex_intensity: &[f32],
    apex_mz: &[f32],
    fragment_mz: &[f32],
    fragment_number: &[u8],
    selection_score: f32,
) -> MassEvidence {
    let hits = (0..fragment_mz.len())
        .filter(|&f| apex_intensity[f] > 0.0 && apex_mz[f] > 0.0)
        .map(|f| MassHit {
            error_ppm: error_ppm(apex_mz[f], fragment_mz[f]),
            log10_intensity: apex_intensity[f].max(1.0).log10(),
            ion_class: ion_class(fragment_number[f]),
        })
        .collect();
    MassEvidence {
        hits,
        selection_score,
    }
}

/// The per-candidate values of the block; the model values stay 0 until the cross-candidate step fills them.
///
/// * `wide` - the peaks around the fragments at the apex scan
/// * `mass_tolerance` - the mass tolerance in ppm; the wide window is `WIDE_TOLERANCE_FACTOR` times as wide
pub fn calculate_mass_evidence_features(
    wide: &WideObservation,
    mass_tolerance: f32,
) -> MassEvidenceFeatures {
    let num_fragments = wide.num_peaks.len().max(1) as f32;
    let side_width = 2.0 * (WIDE_TOLERANCE_FACTOR - 1.0) * mass_tolerance;
    let inside_hits = wide.hit.iter().filter(|&&hit| hit).count() as f32;
    // further peaks inside the tolerance window count as side peaks: they are as much chance as those beside it
    let side_peaks: u32 = wide
        .num_peaks
        .iter()
        .zip(&wide.hit)
        .map(|(&all, &hit)| all - u32::from(hit))
        .sum();
    let near_misses = wide
        .num_peaks
        .iter()
        .zip(&wide.hit)
        .filter(|(&peaks, &hit)| peaks > 0 && !hit)
        .count();
    let density = (side_peaks as f32 + SIDE_PEAK_PRIOR) / (num_fragments * side_width);
    let chance_hit = 1.0 - (-2.0 * mass_tolerance * density).exp();
    MassEvidenceFeatures {
        mass_llr_apex: 0.0,
        mass_llr_expected: 0.0,
        mass_llr_z: 0.0,
        mass_near_misses: near_misses as f32,
        mass_side_density: density.log10(),
        mass_hit_excess: inside_hits - wide.num_peaks.len() as f32 * chance_hit,
        mass_hit_surprise: -inside_hits * chance_hit.max(MIN_CHANCE_HIT).ln(),
    }
}

/// Index of a cell of the model: intensity bin x ion class.
fn cell(intensity_bin: usize, ion_class: u8) -> usize {
    intensity_bin * NUM_ION_CLASSES + ion_class as usize
}

const NUM_CELLS: usize = NUM_INTENSITY_BINS * NUM_ION_CLASSES;

/// The run-wide model of the block: per cell (intensity bin x ion class), the log likelihood ratio of a hit by its
/// error bin, and the mean and the variance of that ratio over the hits of the reference candidates.
#[derive(Debug, Clone, PartialEq)]
pub struct MassModel {
    mass_tolerance: f32,
    /// upper edge of every intensity bin but the last, in log10 intensity
    intensity_edges: [f32; NUM_INTENSITY_BINS - 1],
    log_ratio: Vec<[f32; NUM_ERROR_BINS]>,
    expected: Vec<f32>,
    variance: Vec<f32>,
}

type Histogram = Vec<[f64; NUM_ERROR_BINS]>;

fn empty_histogram() -> Histogram {
    vec![[0.0; NUM_ERROR_BINS]; NUM_CELLS]
}

fn add_histograms(mut a: Histogram, b: Histogram) -> Histogram {
    for (row_a, row_b) in a.iter_mut().zip(&b) {
        for (value_a, value_b) in row_a.iter_mut().zip(row_b) {
            *value_a += value_b;
        }
    }
    a
}

/// The histogram with `PSEUDO_COUNT` in every bin, normalised to 1 and smoothed with a Gaussian kernel whose ends
/// repeat the outermost bin.
fn density(counts: &[f64; NUM_ERROR_BINS]) -> [f64; NUM_ERROR_BINS] {
    let total: f64 = counts.iter().sum::<f64>() + PSEUDO_COUNT * NUM_ERROR_BINS as f64;
    let kernel: Vec<f64> = (-SMOOTH_KERNEL_HALF..=SMOOTH_KERNEL_HALF)
        .map(|k| (-0.5 * (k as f64 / SMOOTH_SIGMA_BINS).powi(2)).exp())
        .collect();
    let kernel_sum: f64 = kernel.iter().sum();
    let mut smoothed = [0.0; NUM_ERROR_BINS];
    for (bin, value) in smoothed.iter_mut().enumerate() {
        *value = kernel
            .iter()
            .enumerate()
            .map(|(k, weight)| {
                let source = (bin as i64 + k as i64 - SMOOTH_KERNEL_HALF)
                    .clamp(0, NUM_ERROR_BINS as i64 - 1) as usize;
                weight * (counts[source] + PSEUDO_COUNT) / total
            })
            .sum::<f64>()
            / kernel_sum;
    }
    smoothed
}

impl MassModel {
    /// Fits the model on the evidence of all candidates; `best_rank` marks the best-ranked candidate of each
    /// precursor. None with fewer than `MIN_REFERENCE_HITS` reference hits.
    pub fn fit(
        evidence: &[&MassEvidence],
        best_rank: &[bool],
        mass_tolerance: f32,
    ) -> Option<Self> {
        let mut scores: Vec<f32> = evidence
            .iter()
            .zip(best_rank)
            .filter(|(_, &best)| best)
            .map(|(e, _)| e.selection_score)
            .collect();
        if scores.is_empty() {
            return None;
        }
        let num_reference =
            ((scores.len() as f64 * REFERENCE_SHARE).ceil() as usize).clamp(1, scores.len());
        let (_, &mut threshold, _) =
            scores.select_nth_unstable_by(num_reference - 1, |a, b| b.total_cmp(a));
        let is_reference =
            |index: usize| best_rank[index] && evidence[index].selection_score >= threshold;

        let mut reference_intensities: Vec<f32> = evidence
            .iter()
            .enumerate()
            .filter(|(index, _)| is_reference(*index))
            .flat_map(|(_, e)| e.hits.iter().map(|hit| hit.log10_intensity))
            .collect();
        if reference_intensities.len() < MIN_REFERENCE_HITS {
            return None;
        }
        reference_intensities.sort_unstable_by(f32::total_cmp);
        let mut intensity_edges = [0.0; NUM_INTENSITY_BINS - 1];
        for (bin, edge) in intensity_edges.iter_mut().enumerate() {
            *edge = reference_intensities
                [(bin + 1) * (reference_intensities.len() - 1) / NUM_INTENSITY_BINS];
        }

        let mut model = Self {
            mass_tolerance,
            intensity_edges,
            log_ratio: vec![[0.0; NUM_ERROR_BINS]; NUM_CELLS],
            expected: vec![0.0; NUM_CELLS],
            variance: vec![0.0; NUM_CELLS],
        };
        let (reference, all) = evidence
            .par_iter()
            .enumerate()
            .fold(
                || (empty_histogram(), empty_histogram()),
                |(mut reference, mut all), (index, e)| {
                    let counts_as_reference = is_reference(index);
                    for hit in &e.hits {
                        let (cell, bin) = (model.cell_of(hit), model.error_bin(hit.error_ppm));
                        all[cell][bin] += 1.0;
                        if counts_as_reference {
                            reference[cell][bin] += 1.0;
                        }
                    }
                    (reference, all)
                },
            )
            .reduce(
                || (empty_histogram(), empty_histogram()),
                |a, b| (add_histograms(a.0, b.0), add_histograms(a.1, b.1)),
            );
        for cell in 0..NUM_CELLS {
            let (reference_density, all_density) = (density(&reference[cell]), density(&all[cell]));
            let ratio: Vec<f64> = reference_density
                .iter()
                .zip(&all_density)
                .map(|(r, a)| (r / a).ln().clamp(-MAX_ABS_LOG_RATIO, MAX_ABS_LOG_RATIO))
                .collect();
            let expected: f64 = reference_density
                .iter()
                .zip(&ratio)
                .map(|(p, l)| p * l)
                .sum();
            let variance: f64 = reference_density
                .iter()
                .zip(&ratio)
                .map(|(p, l)| p * (l - expected).powi(2))
                .sum();
            for (bin, value) in ratio.iter().enumerate() {
                model.log_ratio[cell][bin] = *value as f32;
            }
            model.expected[cell] = expected as f32;
            model.variance[cell] = variance as f32;
        }
        Some(model)
    }

    fn cell_of(&self, hit: &MassHit) -> usize {
        let intensity_bin = self
            .intensity_edges
            .iter()
            .filter(|&&edge| hit.log10_intensity > edge)
            .count();
        cell(intensity_bin, hit.ion_class)
    }

    fn error_bin(&self, error_ppm: f32) -> usize {
        let position =
            (error_ppm + self.mass_tolerance) / (2.0 * self.mass_tolerance) * NUM_ERROR_BINS as f32;
        (position.max(0.0) as usize).min(NUM_ERROR_BINS - 1)
    }

    /// `mass_llr_apex`, `mass_llr_expected` and `mass_llr_z` of one candidate.
    pub fn score(&self, evidence: &MassEvidence) -> (f32, f32, f32) {
        let (mut sum, mut expected, mut variance) = (0.0f32, 0.0f32, 0.0f32);
        for hit in &evidence.hits {
            let cell = self.cell_of(hit);
            sum += self.log_ratio[cell][self.error_bin(hit.error_ppm)];
            expected += self.expected[cell];
            variance += self.variance[cell];
        }
        let z = if variance > 0.0 {
            (sum - expected) / variance.sqrt()
        } else {
            0.0
        };
        (sum, expected, z)
    }
}

/// The cross-candidate step of the block (`mass_llr_apex`, `mass_llr_expected`, `mass_llr_z`): the model is fitted on
/// the evidence of all candidates, then scores each candidate's evidence. `features` and `inputs` are in the same
/// candidate order.
pub fn set_cross_candidate_fields(
    features: &mut [CandidateFeature],
    inputs: &[CrossCandidateInput],
    mass_tolerance: f32,
) {
    let evidence: Vec<&MassEvidence> = inputs.iter().map(|input| &input.mass).collect();
    let best_rank: Vec<bool> = features.iter().map(|feature| feature.rank == 0).collect();
    let Some(model) = MassModel::fit(&evidence, &best_rank, mass_tolerance) else {
        return;
    };
    features
        .par_iter_mut()
        .zip(evidence.par_iter())
        .for_each(|(feature, evidence)| {
            if let Some(mass) = &mut feature.mass_evidence {
                (mass.mass_llr_apex, mass.mass_llr_expected, mass.mass_llr_z) =
                    model.score(evidence);
            }
        });
}

#[cfg(test)]
mod tests;

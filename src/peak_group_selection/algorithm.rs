use numpy::ndarray::Array1;
use rayon::prelude::*;
use std::cmp::min;
use std::collections::HashSet;
use std::time::Instant;

use crate::candidate::{Candidate, CandidateCollection};
use crate::convolution::convolution;
use crate::dense_xic_observation::{DenseXICMZObservation, DenseXICObservation};
use crate::kernel::GaussianKernel;
use crate::precursor::Precursor;
use crate::score::axis_log_dot_product;
use crate::speclib_flat::ShortIons;
use crate::traits::DIADataTrait;
use crate::SpecLibFlat;

use super::apex_features::{apex_features, ApexFeatures, PrecursorTraces, ScanTotals, RT_ERROR};
use super::q_value_cutoff::{q_value_cutoff, CutoffLimits, SampledScore};
use super::ranker::{fold_of, Label, Peaks, Ranker};
use super::SelectionParameters;


/// With a q-value cutoff, about this many precursors are sampled at a fixed stride. Their peaks give the decoy
/// examples of the score model and the cutoff. More precursors make both more precise, and more peaks are held until
/// the cutoff is chosen.
const NUM_SAMPLED_PRECURSORS: usize = 1_000_000;

/// Which candidates selection keeps.
#[derive(Clone, Copy, Debug)]
pub(super) enum Selection<'a> {
    /// every candidate, ranked by the dot-product score
    All,
    /// the candidates down to a q-value of the selection score, see `fit_selection_score`
    ByQValue {
        /// precursors that an earlier search identified with high confidence, as indices in the library
        high_confidence_precursor_idx: &'a [usize],
        limits: CutoffLimits,
    },
}

/// The cycle range [start, stop) of a candidate: peak_length cycles on each side of its apex, clipped to the run.
///
/// An apex can lie within peak_length cycles of the first cycle since the convolution smooths up to the run ends,
/// so the start must not underflow.
pub(super) fn candidate_cycle_limits(
    cycle_center_idx: usize,
    peak_length: usize,
    n_cycles: usize,
) -> (usize, usize) {
    (
        cycle_center_idx.saturating_sub(peak_length),
        min(cycle_center_idx + peak_length + 1, n_cycles),
    )
}

/// Add the log density of a Student-t prior on the retention time to the selection score of each cycle.
///
/// `score[j]` belongs to the cycle `start + j`, whose retention time is `rt[start + j]`. The log density is shifted to
/// zero at `predicted_rt`, so a peak at the predicted retention time keeps its score.
pub(super) fn add_rt_log_prior(
    score: &mut Array1<f32>,
    rt: &Array1<f32>,
    start: usize,
    predicted_rt: f32,
    scale: f32,
    df: f32,
) {
    let exponent = -0.5 * (df + 1.0);
    for (j, value) in score.iter_mut().enumerate() {
        let deviation = (rt[start + j] - predicted_rt) / scale;
        *value += exponent * (1.0 + deviation * deviation / df).ln();
    }
}

/// Finds local maxima in a 1D array.
/// A local maximum is a point strictly higher than its direct neighbours on both sides.
/// Returns a tuple of two vectors: (indices, values) sorted by value in descending order.
pub(super) fn find_local_maxima(array: &Array1<f32>, offset: usize) -> (Vec<usize>, Vec<f32>) {
    let mut indices = Vec::new();
    let mut values = Vec::new();
    let len = array.len();

    if len < 3 {
        return (indices, values);
    }

    // Only the direct neighbours are compared: at short gradients a peak spans about one cycle, so the
    // points two cycles away are background, and requiring them to be monotonic rejects real peaks.
    for i in 1..len - 1 {
        if array[i - 1] < array[i] && array[i] > array[i + 1] {
            indices.push(i + offset);
            values.push(array[i]);
        }
    }

    // Sort by value in descending order
    if !values.is_empty() {
        // Create index mapping for sorting
        let mut idx_map: Vec<usize> = (0..values.len()).collect();
        idx_map.sort_by(|&a, &b| {
            values[b]
                .partial_cmp(&values[a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        // Reorder both vectors using the sorted mapping
        let sorted_indices: Vec<usize> = idx_map.iter().map(|&i| indices[i]).collect();
        let sorted_values: Vec<f32> = idx_map.iter().map(|&i| values[i]).collect();

        indices = sorted_indices;
        values = sorted_values;
    }

    (indices, values)
}

/// A separate peak of a precursor, before selection scores it.
struct Peak {
    /// the cycle of the apex
    cycle_center: usize,
    dot_product_score: f32,
    /// None if they were not measured, or the precursor has no fragments
    features: Option<ApexFeatures>,
}

/// What selection needs to measure the apex features of peaks.
struct FeatureContext {
    scan_totals: ScanTotals,
    ms1_mass_tolerance: f32,
}

/// The robust spread in seconds of the retention time errors `abs_errors` (absolute values): the median absolute
/// error scaled to the standard deviation of a normal distribution.
fn rt_spread(mut abs_errors: Vec<f32>) -> f32 {
    const MAD_TO_SIGMA: f32 = 1.4826;
    if abs_errors.is_empty() {
        return 0.0;
    }
    let middle = abs_errors.len() / 2;
    let (_, median, _) = abs_errors.select_nth_unstable_by(middle, f32::total_cmp);
    MAD_TO_SIGMA * *median
}

/// The score of the candidates and the cutoff that a kept candidate is above.
struct SelectionScore<'a> {
    /// the fitted ranker, or None for the dot-product score
    model: Option<&'a Ranker>,
    /// in the units of the score. None keeps all candidates.
    cutoff: Option<f32>,
}

impl SelectionScore<'_> {
    /// The candidates of the separate peaks of a precursor of `fold`: the peaks with a score above the cutoff,
    /// ranked by their score from 0.
    fn candidates(
        &self,
        peaks: &[Peak],
        precursor_idx: usize,
        fold: usize,
        peak_length: usize,
        num_cycles: usize,
    ) -> Vec<Candidate> {
        let scores: Vec<f32> = match self.model {
            Some(model) => {
                let features: Vec<ApexFeatures> =
                    peaks.iter().filter_map(|peak| peak.features).collect();
                // the features of a precursor are measured for all its peaks or for none
                if features.len() == peaks.len() {
                    model.scores(&features, fold)
                } else {
                    vec![f32::NEG_INFINITY; peaks.len()]
                }
            }
            None => peaks.iter().map(|peak| peak.dot_product_score).collect(),
        };
        let mut scored: Vec<(f32, &Peak)> = scores.into_iter().zip(peaks).collect();
        // descending, NaN last; the sort is stable, so peaks of equal score keep their dot-product order
        scored.sort_by(|(a, _), (b, _)| a.is_nan().cmp(&b.is_nan()).then(b.total_cmp(a)));
        scored
            .into_iter()
            .take_while(|&(score, _)| self.cutoff.is_none_or(|cutoff| score > cutoff))
            .enumerate()
            .map(|(rank, (score, peak))| {
                let (cycle_start, cycle_stop) =
                    candidate_cycle_limits(peak.cycle_center, peak_length, num_cycles);
                Candidate::new(
                    precursor_idx,
                    rank,
                    score,
                    cycle_start,
                    peak.cycle_center,
                    cycle_stop,
                )
            })
            .collect()
    }
}

/// The peaks of the precursors of a sample of the library.
#[derive(Default)]
struct SampledPeaks {
    /// index in the library of the precursor of each peak, ascending
    precursor: Vec<usize>,
    peaks: Vec<Peak>,
}

impl SampledPeaks {
    /// The peaks of precursor `index`. Empty if the precursor was not sampled, or has no peak.
    fn peaks_of(&self, index: usize) -> &[Peak] {
        let start = self
            .precursor
            .partition_point(|&precursor| precursor < index);
        let stop = self
            .precursor
            .partition_point(|&precursor| precursor <= index);
        &self.peaks[start..stop]
    }
}

/// The selection score of a run and its cutoff.
struct FittedSelectionScore {
    /// the fitted ranker, or None for the dot-product score
    model: Option<Ranker>,
    /// None keeps all candidates
    cutoff: Option<f32>,
}

/// The first `count` maxima that are separate peaks, in the order of `maxima_indices`.
///
/// `maxima_indices` holds the local maxima of `score` in descending score order (see `find_local_maxima`).
/// The value `score[j]` belongs to the index `offset + j`. A maximum is a separate peak if the score falls by
/// `min_prominence` or more below it between it and each better separate peak.
///
/// The tail of an abundant peptide gives small maxima on a slowly falling score. They have no such valley towards
/// the peak, so they are not candidates of their own.
pub(super) fn separate_peaks(
    score: &Array1<f32>,
    maxima_indices: &[usize],
    offset: usize,
    min_prominence: f32,
    count: usize,
) -> Vec<usize> {
    let mut peaks: Vec<usize> = Vec::with_capacity(count.min(maxima_indices.len()));
    for &index in maxima_indices {
        if peaks.len() == count {
            break;
        }
        let valley_limit = score[index - offset] - min_prominence;
        let is_separate = peaks.iter().all(|&better| {
            let (from, to) = (index.min(better) - offset, index.max(better) - offset);
            (from + 1..to).any(|between| score[between] <= valley_limit)
        });
        if is_separate {
            peaks.push(index);
        }
    }
    peaks
}

/// Selects the candidates of the precursors of `lib`, see `Selection`.
///
/// With `Selection::ByQValue`, selection first fits the selection score and its cutoff on a sample of the library,
/// see `fit_selection_score`.
pub(super) fn search_generic<T: DIADataTrait + Sync>(
    params: &SelectionParameters,
    dia_data: &T,
    lib: &SpecLibFlat,
    selection: Selection,
) -> CandidateCollection {
    let start_time = Instant::now();
    let kernel = selection_kernel(params, dia_data);
    let feature_context = FeatureContext {
        scan_totals: ScanTotals::new(dia_data),
        ms1_mass_tolerance: params.ms1_mass_tolerance,
    };
    let (fitted, sample) = match selection {
        Selection::All => (
            FittedSelectionScore {
                model: None,
                cutoff: None,
            },
            SampledPeaks::default(),
        ),
        Selection::ByQValue {
            high_confidence_precursor_idx,
            limits,
        } => fit_selection_score(
            params,
            dia_data,
            &kernel,
            &feature_context,
            lib,
            high_confidence_precursor_idx,
            limits,
        ),
    };
    let score = SelectionScore {
        model: fitted.model.as_ref(),
        cutoff: fitted.cutoff,
    };

    let num_cycles = dia_data.rt_index().len();
    let candidates: Vec<Candidate> = (0..lib.num_precursors())
        .into_par_iter()
        .map_init(Precursor::default, |precursor, index| {
            let sampled = sample.peaks_of(index);
            let found;
            let peaks = if sampled.is_empty() {
                found = find_peaks(
                    params,
                    dia_data,
                    &kernel,
                    lib,
                    index,
                    precursor,
                    score.model.is_some().then_some(&feature_context),
                );
                &found
            } else {
                sampled
            };
            score.candidates(
                peaks,
                lib.precursor_idx_at(index),
                fold_of(lib.elution_group_idx_at(index)),
                params.peak_length,
                num_cycles,
            )
        })
        .flatten_iter()
        .collect();
    let duration = start_time.elapsed();

    let precursors_per_second = lib.num_precursors() as f32 / duration.as_secs_f32();
    println!("Precursors per second: {precursors_per_second:?}");
    println!("Found {} candidates", candidates.len());

    CandidateCollection::from_vec(candidates)
}

/// Fits the selection score and its cutoff on the peaks of a sample of the library, and returns them with the peaks
/// of the sample.
///
/// The sample is about `NUM_SAMPLED_PRECURSORS` precursors at a fixed stride and the precursors in
/// `high_confidence_precursor_idx`. The high-confidence precursors and the decoys at the stride are the examples of
/// the ranker. If they are too few, the selection score is the dot-product score. Either way, the cutoff is the
/// q-value cutoff of the score on the peaks at the stride, see `q_value_cutoff`.
fn fit_selection_score<T: DIADataTrait + Sync>(
    params: &SelectionParameters,
    dia_data: &T,
    kernel: &GaussianKernel,
    feature_context: &FeatureContext,
    lib: &SpecLibFlat,
    high_confidence_precursor_idx: &[usize],
    limits: CutoffLimits,
) -> (FittedSelectionScore, SampledPeaks) {
    let stride = lib.num_precursors().div_ceil(NUM_SAMPLED_PRECURSORS).max(1);
    let is_at_stride = |index: usize| index.is_multiple_of(stride);
    let high_confidence: HashSet<usize> = high_confidence_precursor_idx
        .iter()
        .filter_map(|&precursor_idx| lib.position_of(precursor_idx))
        .collect();
    let (precursor, peaks): (Vec<usize>, Vec<Peak>) = (0..lib.num_precursors())
        .into_par_iter()
        .filter(|&index| is_at_stride(index) || high_confidence.contains(&index))
        .map_init(Precursor::default, |precursor, index| {
            find_peaks(
                params,
                dia_data,
                kernel,
                lib,
                index,
                precursor,
                Some(feature_context),
            )
                .into_iter()
                .map(move |peak| (index, peak))
        })
        .flatten_iter()
        .unzip();

    let sample = SampledPeaks { precursor, peaks };

    // the precursors of the sample, each with its peaks `first[p]..first[p + 1]`
    let mut first = Vec::new();
    let mut sampled_precursors: Vec<usize> = Vec::new();
    for (i, &index) in sample.precursor.iter().enumerate() {
        if i == 0 || sample.precursor[i - 1] != index {
            sampled_precursors.push(index);
            first.push(i);
        }
    }
    first.push(sample.precursor.len());
    let labels: Vec<Label> = sampled_precursors
        .iter()
        .map(|&index| {
            if high_confidence.contains(&index) {
                Label::HighConfidence
            } else if lib.is_decoy_at(index) && is_at_stride(index) {
                Label::Decoy
            } else {
                Label::Unlabelled
            }
        })
        .collect();
    let precursor_folds: Vec<usize> = sampled_precursors
        .iter()
        .map(|&index| fold_of(lib.elution_group_idx_at(index)))
        .collect();
    // The peaks of a precursor are in descending dot-product score: the RT spread is that of the best peaks of the
    // high-confidence precursors.
    let rt_errors: Vec<f32> = (0..sampled_precursors.len())
        .filter(|&p| labels[p] == Label::HighConfidence)
        .filter_map(|p| sample.peaks[first[p]].features.map(|f| f.0[RT_ERROR]))
        .collect();
    // In the MBR search the library holds the retention times observed in the first search, so the high-confidence
    // precursors lie almost exactly on them. An RT error below the peak width says nothing, so the spread is at
    // least the peak width.
    let rt_sigma = rt_spread(rt_errors).max(params.fwhm_rt);
    let features: Vec<ApexFeatures> = sample
        .peaks
        .iter()
        .map(|peak| peak.features.expect("the features of sampled peaks are measured"))
        .collect();
    let model = Ranker::fit(
        &Peaks {
            features: &features,
            first: &first,
            labels: &labels,
            folds: &precursor_folds,
        },
        rt_sigma,
    );
    match &model {
        Some(_) => println!("Selection ranker fitted, retention time spread {rt_sigma:.2} s"),
        None => println!(
            "Too few examples for the selection ranker: selection keeps the dot-product score"
        ),
    }
    let scores: Vec<f32> = match &model {
        Some(model) => (0..sampled_precursors.len())
            .into_par_iter()
            .flat_map_iter(|p| model.scores(&features[first[p]..first[p + 1]], precursor_folds[p]))
            .collect(),
        None => sample.peaks.iter().map(|peak| peak.dot_product_score).collect(),
    };
    let score_of = |i: usize| scores[i];
    let sampled: Vec<SampledScore> = (0..sample.peaks.len())
        .filter(|&i| is_at_stride(sample.precursor[i]))
        .map(|i| SampledScore {
            score: score_of(i),
            precursor: sample.precursor[i],
            is_decoy: lib.is_decoy_at(sample.precursor[i]),
        })
        .collect();
    // the best peak of each high-confidence precursor under the selection score
    let high_confidence_scores: Vec<f32> = (0..sampled_precursors.len())
        .filter(|&p| labels[p] == Label::HighConfidence)
        .map(|p| (first[p]..first[p + 1]).map(score_of).fold(f32::NEG_INFINITY, f32::max))
        .collect();
    let cutoff = q_value_cutoff(&sampled, &high_confidence_scores, limits);
    println!(
        "Selection cutoff at a q-value of {} (at most {:?} of the candidates): {cutoff}",
        limits.max_q_value, limits.max_share_of_peaks
    );
    (
        FittedSelectionScore {
            model,
            cutoff: cutoff.cutoff,
        },
        sample,
    )
}

/// The kernel that the fragment traces are convolved with.
fn selection_kernel<T: DIADataTrait>(params: &SelectionParameters, dia_data: &T) -> GaussianKernel {
    // fwhm_rt is in seconds, the convolution runs on the cycle grid.
    GaussianKernel::new(
        params.fwhm_rt,
        1.0, // sigma_scale_rt
        params.kernel_size,
        dia_data.rt_index().delta_t(),
    )
}

/// The separate peaks of precursor `index` of `lib`, at most `params.candidate_count`, in descending dot-product
/// score. Their apex features are measured only with `features`, and are None without.
fn find_peaks<T: DIADataTrait>(
    params: &SelectionParameters,
    dia_data: &T,
    kernel: &GaussianKernel,
    lib: &SpecLibFlat,
    index: usize,
    precursor: &mut Precursor,
    features: Option<&FeatureContext>,
) -> Vec<Peak> {
    lib.fill_precursor_filtered(index, ShortIons::Drop, params.top_k_fragments, precursor);
    let (cycle_start_idx, cycle_stop_idx) = dia_data.rt_index().get_cycle_idx_limits(
        precursor.rt,
        params.rt_tolerance,
        params.kernel_size,
    );

    // Validate cycle range
    if cycle_stop_idx <= cycle_start_idx {
        return Vec::new();
    }

    let mobility = precursor.mobility_filter(params.mobility_tolerance);
    // the features read the m/z of the peaks too
    let (dense_xic, dense_mz) = match features {
        Some(_) => {
            let observation = DenseXICMZObservation::new(
                dia_data,
                precursor.mz,
                mobility,
                cycle_start_idx,
                cycle_stop_idx,
                params.mass_tolerance,
                &precursor.fragment_mz,
            );
            (observation.dense_xic, Some(observation.dense_mz))
        }
        None => {
            let observation = DenseXICObservation::new(
                dia_data,
                precursor.mz,
                mobility,
                cycle_start_idx,
                cycle_stop_idx,
                params.mass_tolerance,
                &precursor.fragment_mz,
            );
            (observation.dense_xic, None)
        }
    };

    let convolved_xic = convolution(kernel, &dense_xic);

    let mut score = axis_log_dot_product(&convolved_xic, &precursor.fragment_intensity);

    if let Some((scale, df)) = params.rt_prior {
        add_rt_log_prior(
            &mut score,
            &dia_data.rt_index().rt,
            cycle_start_idx,
            precursor.rt,
            scale,
            df,
        );
    }

    let (local_maxima_indices, _) = find_local_maxima(&score, cycle_start_idx);
    let peak_indices = separate_peaks(
        &score,
        &local_maxima_indices,
        cycle_start_idx,
        params.min_prominence,
        params.candidate_count,
    );
    let mut measured: Vec<Option<ApexFeatures>> = vec![None; peak_indices.len()];
    if let (Some(context), Some(dense_mz)) = (features, &dense_mz) {
        let apexes: Vec<usize> = peak_indices.iter().map(|&c| c - cycle_start_idx).collect();
        let traces = PrecursorTraces {
            precursor,
            charge: lib.charge_at(index),
            xic: &dense_xic,
            mz: dense_mz,
            cycle_start: cycle_start_idx,
            mass_tolerance: params.mass_tolerance,
            ms1_mass_tolerance: context.ms1_mass_tolerance,
        };
        let values = apex_features(dia_data, &context.scan_totals, &traces, &apexes);
        // without library intensities there are no features, and the ranker cannot score the peaks
        if values.len() != apexes.len() {
            return Vec::new();
        }
        measured = values.into_iter().map(Some).collect();
    }
    peak_indices
        .into_iter()
        .zip(measured)
        .map(|(cycle_center, features)| Peak {
            cycle_center,
            dot_product_score: score[cycle_center - cycle_start_idx],
            features,
        })
        .collect()
}

use numpy::ndarray::{s, Array1, Array2, ArrayView2, Axis};
use rayon::prelude::*;
use std::cmp::min;
use std::collections::HashSet;
use std::ops::Range;
use std::time::Instant;

use crate::candidate::{Candidate, CandidateCollection, SelectionEvidence};
use crate::candidate_admission::{fold_of, AdmissionRule, Example, NUM_REPRESENTATIVE_PRECURSORS};
use crate::convolution::convolution;
use crate::dense_xic_observation::DenseXICObservation;
use crate::kernel::GaussianKernel;
use crate::peak_group_scoring::apex_coincidence::{
    calculate_apex_coincidence_features, cycle_range, FLANK_MIN_DISTANCE, HALF_WIDTH,
};
use crate::score::axis_log_dot_product;
use crate::traits::{DIADataTrait, MobilityBinnedXics, MobilityFilter};
use crate::SpecLibFlat;

use super::SelectionParameters;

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

/// The selection evidence of a candidate with its apex in column `apex` of `fragment_xics`.
///
/// `fragment_xics` holds the traces (fragments x cycles) that selection extracted over the retention time
/// tolerance. `library_intensities` holds one value per fragment, and `abs_delta_rt` is the distance in seconds of
/// the apex to the retention time of the precursor.
pub(super) fn selection_evidence(
    fragment_xics: &Array2<f32>,
    apex: usize,
    library_intensities: &[f32],
    abs_delta_rt: f32,
) -> SelectionEvidence {
    let (start, stop) = cycle_range(apex, HALF_WIDTH, fragment_xics.ncols());
    let xics_around_apex = fragment_xics.slice(s![.., start..stop]).to_owned();
    SelectionEvidence {
        abs_delta_rt,
        apex_coincidence: calculate_apex_coincidence_features(
            &xics_around_apex,
            apex - start,
            library_intensities,
            FLANK_MIN_DISTANCE,
        ),
    }
}

/// Which of the candidates of a precursor selection keeps.
enum Admission<'a> {
    All,
    /// the candidates with a selection score above the value
    ScoreAbove(f32),
    /// the candidates that the rule admits
    ByEvidence(&'a AdmissionRule),
}

impl Admission<'_> {
    /// Whether a candidate of `fold` is kept.
    fn keeps(&self, candidate: &Candidate, fold: usize) -> bool {
        match self {
            Admission::All => true,
            Admission::ScoreAbove(score_cutoff) => candidate.score > *score_cutoff,
            Admission::ByEvidence(rule) => rule.admits(candidate, fold),
        }
    }
}

/// The candidates of the precursors that were selected before the others, without admission.
#[derive(Default)]
struct Preselected {
    /// index in the library of the precursor of each candidate, ascending
    precursor: Vec<usize>,
    candidates: Vec<Candidate>,
}

impl Preselected {
    /// The candidates of precursor `index`. Empty if the precursor was not selected before, or has no candidate.
    fn candidates_of(&self, index: usize) -> &[Candidate] {
        let start = self
            .precursor
            .partition_point(|&precursor| precursor < index);
        let stop = self
            .precursor
            .partition_point(|&precursor| precursor <= index);
        &self.candidates[start..stop]
    }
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

/// The selection score of every cycle in its best mobility window, and the scans of that window.
///
/// A window is two neighbouring bins, so that a mobility peak on a bin border is in one window. With one bin, the
/// bin is the only window.
pub(super) fn best_window_score(
    kernel: &GaussianKernel,
    binned: &MobilityBinnedXics,
    fragment_intensity: &[f32],
) -> (Array1<f32>, Option<Vec<Range<usize>>>) {
    let num_bins = binned.scans.len();
    let (_, num_fragments, num_cycles) = binned.xics.dim();
    let convolved: Vec<Array2<f32>> = binned
        .xics
        .axis_iter(Axis(0))
        .map(|bin| convolve_rows_with_signal(kernel, bin))
        .collect();
    let windows: Vec<(usize, usize)> = if num_bins <= 1 {
        (0..num_bins).map(|bin| (bin, bin + 1)).collect()
    } else {
        (0..num_bins - 1).map(|bin| (bin, bin + 2)).collect()
    };
    let mut best = Array1::from_elem(num_cycles, f32::NEG_INFINITY);
    let mut best_window = vec![0usize; num_cycles];
    let mut window_xic = Array2::<f32>::zeros((num_fragments, num_cycles));
    for (w, &(first, stop)) in windows.iter().enumerate() {
        window_xic.assign(&convolved[first]);
        for bin in &convolved[first + 1..stop] {
            window_xic += bin;
        }
        let score = axis_log_dot_product(&window_xic, fragment_intensity);
        for (cycle, &value) in score.iter().enumerate() {
            if value > best[cycle] {
                best[cycle] = value;
                best_window[cycle] = w;
            }
        }
    }
    if windows.is_empty() {
        best.fill(0.0);
        return (best, Some(vec![0..0; num_cycles]));
    }
    let best_scans = best_window
        .iter()
        .map(|&w| binned.scans[windows[w].0].start..binned.scans[windows[w].1 - 1].end)
        .collect();
    (best, Some(best_scans))
}

/// The mobility weights of the matched filter: a Gaussian with a FWHM of two bins at the bin and its neighbours.
const MOBILITY_FILTER_WEIGHTS: [f32; 3] = [0.5, 1.0, 0.5];

/// The selection score of every mobility bin and cycle, for a mobility peak with its apex in the bin.
///
/// The score is that of `best_window_score`, with the XICs of the bins weighted by a mobility peak of two bins FWHM.
/// Rows are bins and columns are cycles.
pub(super) fn matched_filter_score(
    kernel: &GaussianKernel,
    binned: &MobilityBinnedXics,
    fragment_intensity: &[f32],
) -> Array2<f32> {
    let num_bins = binned.scans.len();
    let (_, num_fragments, num_cycles) = binned.xics.dim();
    let convolved: Vec<Array2<f32>> = binned
        .xics
        .axis_iter(Axis(0))
        .map(|bin| convolve_rows_with_signal(kernel, bin))
        .collect();
    let mut score = Array2::<f32>::zeros((num_bins, num_cycles));
    let mut xic = Array2::<f32>::zeros((num_fragments, num_cycles));
    for bin in 0..num_bins {
        xic.fill(0.0);
        for (offset, &weight) in MOBILITY_FILTER_WEIGHTS.iter().enumerate() {
            if let Some(neighbour) = (bin + offset).checked_sub(1).filter(|&b| b < num_bins) {
                xic.scaled_add(weight, &convolved[neighbour]);
            }
        }
        score
            .row_mut(bin)
            .assign(&axis_log_dot_product(&xic, fragment_intensity));
    }
    score
}

/// The local maxima of a score over mobility bins (rows) and cycles (columns) as (bin, cycle), in descending score
/// order.
///
/// A local maximum is strictly higher than its direct neighbours, also the diagonal ones. As in
/// `find_local_maxima`, the first and the last cycle are no maxima. A bin at the border of the mobility range can be a
/// maximum.
pub(super) fn find_local_maxima_2d(score: &Array2<f32>) -> Vec<(usize, usize)> {
    let (num_bins, num_cycles) = score.dim();
    let mut maxima = Vec::new();
    if num_cycles < 3 {
        return maxima;
    }
    for bin in 0..num_bins {
        for cycle in 1..num_cycles - 1 {
            let value = score[[bin, cycle]];
            let is_maximum = (bin.saturating_sub(1)..min(bin + 2, num_bins)).all(|other_bin| {
                (cycle - 1..cycle + 2).all(|other_cycle| {
                    (other_bin == bin && other_cycle == cycle)
                        || score[[other_bin, other_cycle]] < value
                })
            });
            if is_maximum {
                maxima.push((bin, cycle));
            }
        }
    }
    maxima.sort_by(|&a, &b| {
        score[b]
            .partial_cmp(&score[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    maxima
}

/// The first `count` maxima that are separate peaks, in the order of `maxima`.
///
/// A maximum is a separate peak if the score falls by `min_prominence` or more below it towards each better separate
/// peak, in retention time or in mobility. In retention time, the score of a cycle is its best score over all bins.
/// In mobility, the score falls at the cycle of the maximum.
pub(super) fn separate_peaks_2d(
    score: &Array2<f32>,
    maxima: &[(usize, usize)],
    min_prominence: f32,
    count: usize,
) -> Vec<(usize, usize)> {
    let best_over_bins = score.fold_axis(Axis(0), f32::NEG_INFINITY, |&a, &b| a.max(b));
    let mut peaks: Vec<(usize, usize)> = Vec::with_capacity(count.min(maxima.len()));
    for &(bin, cycle) in maxima {
        if peaks.len() == count {
            break;
        }
        let valley_limit = score[[bin, cycle]] - min_prominence;
        let is_separate = peaks.iter().all(|&(better_bin, better_cycle)| {
            let rt_valley = (cycle.min(better_cycle) + 1..cycle.max(better_cycle))
                .any(|between| best_over_bins[between] <= valley_limit);
            let mobility_valley = (bin.min(better_bin) + 1..bin.max(better_bin))
                .any(|between| score[[between, cycle]] <= valley_limit);
            rt_valley || mobility_valley
        });
        if is_separate {
            peaks.push((bin, cycle));
        }
    }
    peaks
}

/// The scans of the mobility window of a peak in a bin at a cycle: one bin width on each side of the mobility apex,
/// within the scans of all bins.
///
/// The apex is the vertex of the parabola through the scores of the bin and its neighbours, and stays within the bin.
pub(super) fn apex_window(
    score: &Array2<f32>,
    scans: &[Range<usize>],
    bin: usize,
    cycle: usize,
) -> Range<usize> {
    let num_bins = scans.len();
    let (first_scan, stop_scan) = (scans[0].start, scans[num_bins - 1].end);
    let bin_width = (stop_scan - first_scan) as f32 / num_bins as f32;
    let mut apex_offset = 0.0;
    if bin > 0 && bin + 1 < num_bins {
        let (before, at, after) = (
            score[[bin - 1, cycle]],
            score[[bin, cycle]],
            score[[bin + 1, cycle]],
        );
        let curvature = before - 2.0 * at + after;
        if curvature < 0.0 {
            apex_offset = (0.5 * (before - after) / curvature).clamp(-0.5, 0.5);
        }
    }
    let apex = (scans[bin].start + scans[bin].end) as f32 / 2.0 + apex_offset * bin_width;
    let start = (apex - bin_width).round().max(first_scan as f32) as usize;
    let stop = (apex + bin_width).round().min(stop_scan as f32) as usize;
    start..stop
}

/// The fragment XICs summed over the mobility bins that overlap the scans of `window`.
fn xics_in_scan_window(binned: &MobilityBinnedXics, window: &Range<usize>) -> Array2<f32> {
    let (_, num_fragments, num_cycles) = binned.xics.dim();
    let mut xics = Array2::zeros((num_fragments, num_cycles));
    for (bin, scans) in binned.scans.iter().enumerate() {
        if scans.start < window.end && window.start < scans.end {
            xics += &binned.xics.index_axis(Axis(0), bin);
        }
    }
    xics
}

/// The convolution of the XICs of one bin. Rows without signal stay zero without being convolved.
fn convolve_rows_with_signal(kernel: &GaussianKernel, xics: ArrayView2<f32>) -> Array2<f32> {
    let with_signal: Vec<usize> = xics
        .outer_iter()
        .enumerate()
        .filter(|(_, row)| row.iter().any(|&v| v != 0.0))
        .map(|(i, _)| i)
        .collect();
    if with_signal.len() == xics.nrows() {
        return convolution(kernel, &xics.to_owned());
    }
    let mut convolved = Array2::zeros(xics.dim());
    if with_signal.is_empty() {
        return convolved;
    }
    let rows = convolution(kernel, &xics.select(Axis(0), &with_signal));
    for (row, &i) in rows.outer_iter().zip(&with_signal) {
        convolved.row_mut(i).assign(&row);
    }
    convolved
}

/// Generic search function that works with any type implementing DIADataTrait
pub(super) fn search_generic<T: DIADataTrait + Sync>(
    params: &SelectionParameters,
    dia_data: &T,
    lib: &SpecLibFlat,
) -> CandidateCollection {
    let admission = match params.score_cutoff {
        Some(score_cutoff) => Admission::ScoreAbove(score_cutoff),
        None => Admission::All,
    };
    search_all_precursors(params, dia_data, lib, &admission, &Preselected::default())
}

/// Selects the candidates of all precursors and keeps those that an admission rule admits, see
/// `candidate_admission`.
///
/// The rule is fitted on the candidates of a sample of the library, which are selected first: about
/// `NUM_REPRESENTATIVE_PRECURSORS` precursors at a fixed stride, and the precursors in `identified_precursor_idx`.
/// The best candidates of the identified precursors and the candidates of the decoys at the stride are the
/// examples. If no rule can be fitted on them, the candidates with a score above `score_cutoff` are kept.
///
/// Only the candidates of the sample are held before the admission. The rule is applied to the candidates of the
/// other precursors as soon as they are found.
pub(super) fn search_with_admission_generic<T: DIADataTrait + Sync>(
    params: &SelectionParameters,
    dia_data: &T,
    lib: &SpecLibFlat,
    score_cutoff: f32,
    identified_precursor_idx: &[usize],
) -> CandidateCollection {
    let kernel = selection_kernel(params, dia_data);
    let stride = lib
        .num_precursors()
        .div_ceil(NUM_REPRESENTATIVE_PRECURSORS)
        .max(1);
    let is_at_stride = |index: usize| index.is_multiple_of(stride);
    let identified: HashSet<usize> = identified_precursor_idx
        .iter()
        .filter_map(|&precursor_idx| lib.position_of(precursor_idx))
        .collect();
    let (precursor, candidates): (Vec<usize>, Vec<Candidate>) = (0..lib.num_precursors())
        .into_par_iter()
        .filter(|&index| is_at_stride(index) || identified.contains(&index))
        .flat_map_iter(|index| {
            search_precursor(params, dia_data, &kernel, lib, index, &Admission::All)
                .into_iter()
                .map(move |candidate| (index, candidate))
        })
        .unzip();
    let sample = Preselected {
        precursor,
        candidates,
    };

    let examples: Vec<Example> = sample
        .precursor
        .iter()
        .zip(&sample.candidates)
        .map(|(&index, candidate)| {
            // Rank 0 is the candidate with the best selection score of its precursor.
            if candidate.rank == 0 && identified.contains(&index) {
                Example::Identified
            } else if lib.is_decoy(index) && is_at_stride(index) {
                Example::Decoy
            } else {
                Example::Unlabelled
            }
        })
        .collect();
    let folds: Vec<usize> = sample
        .precursor
        .iter()
        .map(|&index| fold_of(lib.elution_group_idx(index)))
        .collect();
    let is_representative: Vec<bool> = sample
        .precursor
        .iter()
        .map(|&index| is_at_stride(index))
        .collect();

    let rule = AdmissionRule::fit(&sample.candidates, &examples, &folds, &is_representative);
    let admission = match &rule {
        Some(rule) => Admission::ByEvidence(rule),
        None => Admission::ScoreAbove(score_cutoff),
    };
    search_all_precursors(params, dia_data, lib, &admission, &sample)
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

/// The candidates of all precursors of `lib` that `admission` keeps. A precursor with candidates in `preselected`
/// is not searched again.
fn search_all_precursors<T: DIADataTrait + Sync>(
    params: &SelectionParameters,
    dia_data: &T,
    lib: &SpecLibFlat,
    admission: &Admission,
    preselected: &Preselected,
) -> CandidateCollection {
    let start_time = Instant::now();
    let kernel = selection_kernel(params, dia_data);
    let candidates: Vec<Candidate> = (0..lib.num_precursors())
        .into_par_iter()
        .flat_map_iter(|index| {
            let found_before = preselected.candidates_of(index);
            if found_before.is_empty() {
                return search_precursor(params, dia_data, &kernel, lib, index, admission);
            }
            let fold = fold_of(lib.elution_group_idx(index));
            found_before
                .iter()
                .filter(|candidate| admission.keeps(candidate, fold))
                .cloned()
                .collect()
        })
        .collect();
    let duration = start_time.elapsed();

    let precursors_per_second = lib.num_precursors() as f32 / duration.as_secs_f32();
    println!("Precursors per second: {precursors_per_second:?}");
    println!("Found {} candidates", candidates.len());

    CandidateCollection::from_vec(candidates)
}

/// The candidates of precursor `index` of `lib` that `admission` keeps.
fn search_precursor<T: DIADataTrait>(
    params: &SelectionParameters,
    dia_data: &T,
    kernel: &GaussianKernel,
    lib: &SpecLibFlat,
    index: usize,
    admission: &Admission,
) -> Vec<Candidate> {
    let precursor = lib.get_precursor_filtered(
        index,
        true, // Always filter non-zero intensities for scoring
        true, // Filter Y1 ions by default
        true, // b1, b2, y1 and y2 add signal at many wrong retention times
        params.top_k_fragments,
    );
    let (cycle_start_idx, cycle_stop_idx) = dia_data.rt_index().get_cycle_idx_limits(
        precursor.rt,
        params.rt_tolerance,
        params.kernel_size,
    );

    // Validate cycle range
    if cycle_stop_idx <= cycle_start_idx {
        return Vec::new();
    }

    let search_mobility = precursor.mobility_filter(params.mobility_tolerance);
    let binned = (params.mobility_peak_tolerance.is_finite()
        && params.mobility_peak_tolerance > 0.0)
        .then(|| {
            dia_data.mobility_binned_xics(
                precursor.mz,
                search_mobility,
                params.mobility_peak_tolerance,
                &precursor.fragment_mz,
                cycle_start_idx,
                cycle_stop_idx,
                params.mass_tolerance,
            )
        })
        .flatten();

    let rt_log_prior = |num_cycles: usize| {
        let mut prior = Array1::<f32>::zeros(num_cycles);
        if let Some((scale, df)) = params.rt_prior {
            add_rt_log_prior(
                &mut prior,
                &dia_data.rt_index().rt,
                cycle_start_idx,
                precursor.rt,
                scale,
                df,
            );
        }
        prior
    };

    let peaks: Vec<(usize, f32, Option<Range<usize>>, Array2<f32>)> = match binned {
        Some(binned) if params.mobility_matched_filter && !binned.scans.is_empty() => {
            let mut score = matched_filter_score(kernel, &binned, &precursor.fragment_intensity);
            score += &rt_log_prior(score.ncols());
            if let (Some((scale, df)), false) = (params.mobility_prior, precursor.mobility.is_nan()) {
                let exponent = -0.5 * (df + 1.0);
                for (bin, scans) in binned.scans.iter().enumerate() {
                    if let Some(MobilityFilter::Window { mobility, .. }) =
                        dia_data.scans_mobility_filter(scans.clone())
                    {
                        let deviation = (mobility - precursor.mobility) / scale;
                        let log_prior: f32 = exponent * (1.0f32 + deviation * deviation / df).ln();
                        score.row_mut(bin).mapv_inplace(|v| v + log_prior);
                    }
                }
            }
            let maxima = find_local_maxima_2d(&score);
            separate_peaks_2d(&score, &maxima, params.min_prominence, params.candidate_count)
                .into_iter()
                .map(|(bin, cycle)| {
                    let window = apex_window(&score, &binned.scans, bin, cycle);
                    let xics = xics_in_scan_window(&binned, &window);
                    (cycle_start_idx + cycle, score[[bin, cycle]], Some(window), xics)
                })
                .collect()
        }
        binned => {
            let (mut score, window_scans, binned, dense_xic) = match binned {
                Some(binned) => {
                    let (score, window_scans) =
                        best_window_score(kernel, &binned, &precursor.fragment_intensity);
                    (score, window_scans, Some(binned), None)
                }
                None => {
                    let dense_xic_obs = DenseXICObservation::new(
                        dia_data,
                        precursor.mz,
                        search_mobility,
                        cycle_start_idx,
                        cycle_stop_idx,
                        params.mass_tolerance,
                        &precursor.fragment_mz,
                    );
                    let convolved_xic = convolution(kernel, &dense_xic_obs.dense_xic);
                    let score = axis_log_dot_product(&convolved_xic, &precursor.fragment_intensity);
                    (score, None, None, Some(dense_xic_obs.dense_xic))
                }
            };
            if params.rt_prior.is_some() {
                score += &rt_log_prior(score.len());
            }
            let (local_maxima_indices, _) = find_local_maxima(&score, cycle_start_idx);
            separate_peaks(
                &score,
                &local_maxima_indices,
                cycle_start_idx,
                params.min_prominence,
                params.candidate_count,
            )
            .into_iter()
            .map(|cycle_center_idx| {
                let offset = cycle_center_idx - cycle_start_idx;
                let window = window_scans.as_ref().map(|scans| scans[offset].clone());
                let xics = match (&binned, &window, &dense_xic) {
                    (Some(binned), Some(window), _) => xics_in_scan_window(binned, window),
                    (_, _, Some(dense_xic)) => dense_xic.clone(),
                    _ => Array2::zeros((precursor.fragment_mz.len(), score.len())),
                };
                (cycle_center_idx, score[offset], window, xics)
            })
            .collect()
        }
    };
    let fold = fold_of(lib.elution_group_idx(index));
    let xic_start_idx = cycle_start_idx;

    let mut candidates = Vec::new();

    for (i, (cycle_center_idx, score, window_scans, evidence_xics)) in peaks.into_iter().enumerate() {
        // The maxima are in descending score order. Thus the candidates above the cutoff come first, and
        // their ranks start at 0 without gaps.
        if let Admission::ScoreAbove(score_cutoff) = admission {
            if score.is_nan() || score <= *score_cutoff {
                break;
            }
        }

        let (cycle_start_idx, cycle_stop_idx) = candidate_cycle_limits(
            cycle_center_idx,
            params.peak_length,
            dia_data.rt_index().len(),
        );

        let mut candidate = Candidate::new(
            precursor.precursor_idx,
            i,
            score,
            cycle_start_idx,
            cycle_center_idx,
            cycle_stop_idx,
        );
        if let Some(scans) = window_scans {
            candidate.scan_start = scans.start;
            candidate.scan_stop = scans.end;
            candidate.scan_center = (scans.start + scans.end) / 2;
        }
        let candidate = candidate.with_selection_evidence(selection_evidence(
            &evidence_xics,
            cycle_center_idx - xic_start_idx,
            &precursor.fragment_intensity,
            (dia_data.rt_index().rt[cycle_center_idx] - precursor.rt).abs(),
        ));

        // The evidence weight does not follow the score order: a later candidate can be admitted when an
        // earlier one is not, and the admitted candidates keep their ranks.
        if admission.keeps(&candidate, fold) {
            candidates.push(candidate);
        }
    }

    candidates
}

use numpy::ndarray::{s, Array1, Array2, Axis};
use rayon::prelude::*;
use std::cmp::min;
use std::collections::HashSet;
use std::ops::Range;
use std::time::Instant;

use crate::candidate::{Candidate, CandidateCollection};
use crate::convolution::convolution;
use crate::dense_xic_observation::DenseXICObservation;
use crate::kernel::GaussianKernel;
use crate::peak_group_scoring::apex_coincidence::{
    cycle_range, flank_min_distance, fwhm_cycles, half_width, ApexHits,
};
use crate::precursor::Precursor;
use crate::score::axis_log_dot_product;
use crate::speclib_flat::ShortIons;
use crate::traits::{DIADataTrait, MobilityBinnedXics, MobilityFilter};
use crate::SpecLibFlat;

use super::score_model::{equivalent_cutoff, fold_of, Example, PeakMeasures, ScoreModel};
use super::SelectionParameters;

/// With high-confidence precursors, about this many precursors are sampled at a fixed stride. Their peaks give the
/// decoy examples of the score model and its cutoff. More precursors make both more precise, and more peaks are held
/// until the model is fitted.
const NUM_SAMPLED_PRECURSORS: usize = 1_000_000;

/// Ion mobility bins per mobility peak width (FWHM) in which selection extracts the fragment traces.
const MOBILITY_BINS_PER_FWHM: f32 = 2.0;
/// The weights of a bin and its two neighbours in the mobility score of the bin: a Gaussian with a FWHM of two bins,
/// and so of one mobility peak width.
const MOBILITY_FILTER_WEIGHTS: [f32; 3] = [0.5, 1.0, 0.5];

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
    for (j, value) in score.iter_mut().enumerate() {
        *value += student_t_log_prior(rt[start + j] - predicted_rt, scale, df);
    }
}

/// The log density of a Student-t prior with `scale` and `df` at `deviation`, shifted to zero at a deviation of zero.
pub(super) fn student_t_log_prior(deviation: f32, scale: f32, df: f32) -> f32 {
    let deviation = deviation / scale;
    -0.5 * (df + 1.0) * (1.0 + deviation * deviation / df).ln()
}

/// The selection score of every mobility bin (rows) and cycle (columns), for a mobility peak with its apex in the bin.
///
/// The score of a bin is the dot-product score of the convolved fragment traces of the bin and its neighbours,
/// weighted by `MOBILITY_FILTER_WEIGHTS`. Ions at different mobilities thus give separate maxima.
pub(super) fn matched_filter_score(
    kernel: &GaussianKernel,
    binned: &MobilityBinnedXics,
    fragment_intensity: &[f32],
) -> Array2<f32> {
    let (num_bins, num_fragments, num_cycles) = binned.xics.dim();
    let convolved: Vec<Array2<f32>> = binned
        .xics
        .axis_iter(Axis(0))
        .map(|bin| convolution(kernel, &bin.to_owned()))
        .collect();
    let mut score = Array2::<f32>::zeros((num_bins, num_cycles));
    for bin in 0..num_bins {
        let mut xic = Array2::<f32>::zeros((num_fragments, num_cycles));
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
/// A local maximum is strictly higher than its direct neighbours, also the diagonal ones. As in `find_local_maxima`,
/// the first and the last cycle are no maxima. A bin at the border of the mobility range can be a maximum.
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
    maxima.sort_by(|&a, &b| score[b].total_cmp(&score[a]));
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

/// The scans of the mobility window of a peak in `bin` at `cycle`: one bin width on each side of the mobility apex,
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

/// The fragment traces summed over the mobility bins that overlap the scans `window`.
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

/// The apex hits of a peak with its apex in column `apex` of `fragment_xics`, see `apex_coincidence`.
///
/// `fragment_xics` holds the traces (fragments x cycles) that selection extracted over the retention time
/// tolerance, and `library_intensities` holds one value per fragment. The hits are read in the cycles of the
/// apex-coincidence block around the apex. `fwhm_cycles` is the peak width in cycles, see
/// `apex_coincidence::fwhm_cycles`.
pub(super) fn apex_hits(
    fragment_xics: &Array2<f32>,
    apex: usize,
    library_intensities: &[f32],
    fwhm_cycles: Option<f32>,
) -> Option<ApexHits> {
    let (start, stop) = cycle_range(apex, half_width(fwhm_cycles), fragment_xics.ncols());
    ApexHits::new(
        &fragment_xics.slice(s![.., start..stop]).to_owned(),
        apex - start,
        library_intensities,
        flank_min_distance(fwhm_cycles),
    )
}

/// A separate peak of a precursor, before selection scores it.
struct Peak {
    /// the cycle of the apex
    cycle_center: usize,
    /// the scans of the mobility window of the peak, None for data without ion mobility
    scans: Option<Range<usize>>,
    measures: PeakMeasures,
}

/// The score of the candidates and the cutoff that a kept candidate is above.
struct SelectionScore<'a> {
    /// the fitted score model, or None for the dot-product score
    model: Option<&'a ScoreModel>,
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
        let mut scored: Vec<(f32, &Peak)> = peaks
            .iter()
            .map(|peak| {
                let score = match self.model {
                    Some(model) => model.score(&peak.measures, fold),
                    None => peak.measures.dot_product_score(),
                };
                (score, peak)
            })
            .collect();
        // descending, NaN last; the sort is stable, so peaks of equal score keep their dot-product order
        scored.sort_by(|(a, _), (b, _)| a.is_nan().cmp(&b.is_nan()).then(b.total_cmp(a)));
        scored
            .into_iter()
            .take_while(|&(score, _)| self.cutoff.is_none_or(|cutoff| score > cutoff))
            .enumerate()
            .map(|(rank, (score, peak))| {
                let (cycle_start, cycle_stop) =
                    candidate_cycle_limits(peak.cycle_center, peak_length, num_cycles);
                let candidate = Candidate::new(
                    precursor_idx,
                    rank,
                    score,
                    cycle_start,
                    peak.cycle_center,
                    cycle_stop,
                );
                match &peak.scans {
                    Some(scans) => candidate.with_scans(scans.clone()),
                    None => candidate,
                }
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

/// A score model with its cutoff.
struct FittedScoreModel {
    model: ScoreModel,
    cutoff: f32,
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

/// Selects the candidates of the precursors of `lib`.
///
/// Without high-confidence precursors, the score of a candidate is its dot-product score, and with a score cutoff
/// in `params` only the candidates above it are kept. With high-confidence precursors and a score cutoff, selection
/// first fits a score model on a sample of the library, see `fit_score_model`. The score of a candidate is then the
/// score of the model, and the cutoff the one on that score that keeps about as many candidates. If the sample has
/// too few examples for a model, the dot-product score is kept.
pub(super) fn search_generic<T: DIADataTrait + Sync>(
    params: &SelectionParameters,
    dia_data: &T,
    lib: &SpecLibFlat,
    high_confidence_precursor_idx: Option<&[usize]>,
) -> CandidateCollection {
    let start_time = Instant::now();
    let kernel = selection_kernel(params, dia_data);
    let (fitted, sample) = match (params.score_cutoff, high_confidence_precursor_idx) {
        (Some(score_cutoff), Some(high_confidence_precursor_idx)) => fit_score_model(
            params,
            dia_data,
            &kernel,
            lib,
            score_cutoff,
            high_confidence_precursor_idx,
        ),
        _ => (None, SampledPeaks::default()),
    };
    let score = match &fitted {
        Some(fitted) => SelectionScore {
            model: Some(&fitted.model),
            cutoff: Some(fitted.cutoff),
        },
        None => SelectionScore {
            model: None,
            cutoff: params.score_cutoff,
        },
    };

    let num_cycles = dia_data.rt_index().len();
    let candidates: Vec<Candidate> = (0..lib.num_precursors())
        .into_par_iter()
        .map_init(Precursor::default, |precursor, index| {
            let sampled = sample.peaks_of(index);
            let found;
            let peaks = if sampled.is_empty() {
                let measure_apex = score.model.is_some();
                found = find_peaks(
                    params,
                    dia_data,
                    &kernel,
                    lib,
                    index,
                    precursor,
                    measure_apex,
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

/// Fits the score model on the peaks of a sample of the library, and returns it with the peaks of the sample.
///
/// The sample is about `NUM_SAMPLED_PRECURSORS` precursors at a fixed stride and the precursors in
/// `high_confidence_precursor_idx`. The best peaks of the high-confidence precursors and the peaks of the decoys at
/// the stride are the examples of the model. Its cutoff keeps as many peaks of the precursors at the stride as have a
/// dot-product score above `dot_product_cutoff`. The model is None if the examples are too few.
fn fit_score_model<T: DIADataTrait + Sync>(
    params: &SelectionParameters,
    dia_data: &T,
    kernel: &GaussianKernel,
    lib: &SpecLibFlat,
    dot_product_cutoff: f32,
    high_confidence_precursor_idx: &[usize],
) -> (Option<FittedScoreModel>, SampledPeaks) {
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
            find_peaks(params, dia_data, kernel, lib, index, precursor, true)
                .into_iter()
                .map(move |peak| (index, peak))
        })
        .flatten_iter()
        .unzip();

    let examples: Vec<Example> = (0..peaks.len())
        .map(|i| {
            let index = precursor[i];
            // The peaks of a precursor are in descending dot-product score.
            let is_best = i == 0 || precursor[i - 1] != index;
            if is_best && high_confidence.contains(&index) {
                Example::HighConfidence
            } else if lib.is_decoy_at(index) && is_at_stride(index) {
                Example::Decoy
            } else {
                Example::Unlabelled
            }
        })
        .collect();
    let folds: Vec<usize> = precursor
        .iter()
        .map(|&index| fold_of(lib.elution_group_idx_at(index)))
        .collect();
    let measures: Vec<PeakMeasures> = peaks.iter().map(|peak| peak.measures).collect();
    let sample = SampledPeaks { precursor, peaks };

    let Some(model) = ScoreModel::fit(&measures, &examples, &folds) else {
        println!(
            "Too few examples for a selection score model: selection keeps the dot-product score and its cutoff"
        );
        return (None, sample);
    };
    let at_stride: Vec<usize> = (0..measures.len())
        .filter(|&i| is_at_stride(sample.precursor[i]))
        .collect();
    let scores: Vec<f32> = at_stride
        .iter()
        .map(|&i| model.score(&measures[i], folds[i]))
        .collect();
    let dot_product_scores: Vec<f32> = at_stride
        .iter()
        .map(|&i| measures[i].dot_product_score())
        .collect();
    let cutoff = equivalent_cutoff(&scores, &dot_product_scores, dot_product_cutoff);
    println!(
        "Selection score model: the cutoff {cutoff:.3} keeps as many of {} sampled candidates as the dot-product \
         score cutoff {dot_product_cutoff}",
        at_stride.len()
    );
    (Some(FittedScoreModel { model, cutoff }), sample)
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
/// score. Their apex measures are computed only with `measure_apex`, and are 0 without.
fn find_peaks<T: DIADataTrait>(
    params: &SelectionParameters,
    dia_data: &T,
    kernel: &GaussianKernel,
    lib: &SpecLibFlat,
    index: usize,
    precursor: &mut Precursor,
    measure_apex: bool,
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
    let fwhm_cycles = fwhm_cycles(Some(params.fwhm_rt), dia_data.rt_index().delta_t());
    let peak = |offset: usize, score: f32, scans: Option<Range<usize>>, xic: &Array2<f32>| {
        let hits = measure_apex
            .then(|| apex_hits(xic, offset, &precursor.fragment_intensity, fwhm_cycles))
            .flatten();
        let cycle_center = cycle_start_idx + offset;
        Peak {
            cycle_center,
            scans,
            measures: PeakMeasures::new(
                score,
                (dia_data.rt_index().rt[cycle_center] - precursor.rt).abs(),
                hits.as_ref(),
            ),
        }
    };

    // On data with ion mobility, every mobility bin scores a mobility peak with its apex in the bin. The mobility
    // prior weighs the bins by their distance from the library mobility.
    let search_mobility = precursor.mobility_filter(params.mobility_tolerance);
    let binned = dia_data.mobility_binned_xics(
        precursor.mz,
        search_mobility,
        params.fwhm_mobility / MOBILITY_BINS_PER_FWHM,
        &precursor.fragment_mz,
        cycle_start_idx,
        cycle_stop_idx,
        params.mass_tolerance,
    );
    if let Some(binned) = binned {
        if binned.scans.is_empty() {
            return Vec::new();
        }
        let mut score = matched_filter_score(kernel, &binned, &precursor.fragment_intensity);
        score += &rt_log_prior(score.ncols());
        // A precursor without a library mobility has no deviation to weigh.
        if let Some((scale, df)) = params
            .mobility_prior
            .filter(|_| !precursor.mobility.is_nan())
        {
            for (bin, scans) in binned.scans.iter().enumerate() {
                if let Some(MobilityFilter::Window { mobility, .. }) =
                    dia_data.scans_mobility_filter(scans.clone())
                {
                    let log_prior = student_t_log_prior(mobility - precursor.mobility, scale, df);
                    score.row_mut(bin).mapv_inplace(|value| value + log_prior);
                }
            }
        }
        let maxima = find_local_maxima_2d(&score);
        return separate_peaks_2d(
            &score,
            &maxima,
            params.min_prominence,
            params.candidate_count,
        )
        .into_iter()
        .map(|(bin, cycle)| {
            let window = apex_window(&score, &binned.scans, bin, cycle);
            let xic = xics_in_scan_window(&binned, &window);
            peak(cycle, score[[bin, cycle]], Some(window), &xic)
        })
        .collect();
    }

    let dense_xic = DenseXICObservation::new(
        dia_data,
        precursor.mz,
        search_mobility,
        cycle_start_idx,
        cycle_stop_idx,
        params.mass_tolerance,
        &precursor.fragment_mz,
    )
    .dense_xic;
    let convolved_xic = convolution(kernel, &dense_xic);
    let score = axis_log_dot_product(&convolved_xic, &precursor.fragment_intensity)
        + rt_log_prior(dense_xic.ncols());
    let (local_maxima_indices, _) = find_local_maxima(&score, cycle_start_idx);
    separate_peaks(
        &score,
        &local_maxima_indices,
        cycle_start_idx,
        params.min_prominence,
        params.candidate_count,
    )
    .into_iter()
    .map(|cycle_center| {
        let offset = cycle_center - cycle_start_idx;
        peak(offset, score[offset], None, &dense_xic)
    })
    .collect()
}

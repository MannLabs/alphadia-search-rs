//! Peak group quantification operates only on candidates scored at 1% FDR.
//!
//! Avoids storing memory-intensive fragment-level properties for all possible candidates
//! (e.g., 3M precursors × 3 candidates × target+decoy = 18M candidates) by quantifying
//! only the pre-filtered high-confidence subset.

use pyo3::prelude::*;
use rayon::prelude::*;
use std::time::Instant;

use crate::candidate::{Candidate, CandidateCollection};
use crate::dense_xic_observation::{DenseXICMZObservation, DenseXICObservation};
use crate::dia_data::DIAData;
use crate::peak_group_scoring::utils::{
    calculate_correlation_safe, filter_non_zero, median_axis_0, normalize_profiles,
};
use crate::precursor_quantified::PrecursorQuantified;
use crate::traits::DIADataTrait;
use crate::utils::calculate_fragment_mz_and_errors;
use crate::{SpecLibFlat, SpecLibFlatQuantified};
use numpy::ndarray::Axis;

pub mod parameters;
pub mod tests;
pub use parameters::QuantificationParameters;

/// Sum of `trace` over `center +- half` minus the number of cycles summed times the off-peak level, the median of
/// the cycles at least `inner` away from `center` (an even count takes the mean of the two middle values). Without
/// any off-peak cycle nothing is subtracted. The result can be negative; such fragments are dropped downstream.
pub fn background_subtracted_sum(trace: &[f32], center: usize, half: usize, inner: usize) -> f32 {
    if trace.is_empty() {
        return 0.0;
    }
    let lo = center.saturating_sub(half);
    let hi = (center + half + 1).min(trace.len());
    let peak: f32 = trace[lo..hi].iter().sum();
    let mut off: Vec<f32> = trace
        .iter()
        .enumerate()
        .filter(|(i, _)| i.abs_diff(center) >= inner)
        .map(|(_, &v)| v)
        .collect();
    if off.is_empty() {
        return peak;
    }
    off.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let m = off.len();
    let level = if m % 2 == 1 {
        off[m / 2]
    } else {
        0.5 * (off[m / 2 - 1] + off[m / 2])
    };
    peak - (hi - lo) as f32 * level
}

/// `background_subtracted_sum` over a range that need not be a whole number of cycles: the cycles within
/// `half_width` of `center` count fully and the next one on each side with the remaining fraction (weight of a cycle
/// at distance d = `half_width` + 1 - d, limited to 0..1), so the range is 2 x `half_width` + 1 cycles wide. With
/// few cycles per peak a whole number of cycles jumps (3 or 5) between runs whose peak widths differ by a few
/// percent; the weighted sum follows the width continuously. A whole `half_width` gives `background_subtracted_sum`.
pub fn background_subtracted_weighted_sum(
    trace: &[f32],
    center: usize,
    half_width: f32,
    inner: usize,
) -> f32 {
    if trace.is_empty() {
        return 0.0;
    }
    let mut peak = 0.0f32;
    let mut weight = 0.0f32;
    let mut off: Vec<f32> = Vec::new();
    for (i, &v) in trace.iter().enumerate() {
        let d = i.abs_diff(center);
        let w = (half_width + 1.0 - d as f32).clamp(0.0, 1.0);
        if w > 0.0 {
            peak += w * v;
            weight += w;
        }
        if d >= inner {
            off.push(v);
        }
    }
    if off.is_empty() {
        return peak;
    }
    off.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let m = off.len();
    let level = if m % 2 == 1 {
        off[m / 2]
    } else {
        0.5 * (off[m / 2 - 1] + off[m / 2])
    };
    peak - weight * level
}

/// The level per Q1 step that is subtracted from a fragment's intensity as its Q1 baseline: the lower of the two
/// flanks (each the off-peak-subtracted signal per Q1 step just below / above the Q1 range that is summed), never
/// negative. The lower one, because a neighbouring precursor that shares the fragment sits on one side only. A
/// missing side (end of the Q1 range) leaves the other; without any flank nothing is subtracted.
pub fn q1_baseline_per_step(lower: Option<f32>, upper: Option<f32>) -> f32 {
    match (lower, upper) {
        (Some(a), Some(b)) => a.min(b).max(0.0),
        (Some(a), None) | (None, Some(a)) => a.max(0.0),
        (None, None) => 0.0,
    }
}

/// Full width at half maximum of the peak of `trace` near `center`, in cycles. The baseline is the median of the
/// whole trace, the apex the highest cycle within `center +- search`, and both half-maximum crossings are
/// interpolated linearly. 0 when it cannot be measured: no signal above the baseline, or a flank that does not
/// fall to half maximum within the trace (the width would be a lower bound, not a measurement).
pub fn fwhm_cycles(trace: &[f32], center: usize, search: usize) -> f32 {
    if trace.len() < 3 || center >= trace.len() {
        return 0.0;
    }
    let mut sorted = trace.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let m = sorted.len();
    let base = if m % 2 == 1 {
        sorted[m / 2]
    } else {
        0.5 * (sorted[m / 2 - 1] + sorted[m / 2])
    };
    let lo = center.saturating_sub(search);
    let hi = (center + search + 1).min(trace.len());
    let mut apex = lo;
    for i in lo..hi {
        if trace[i] > trace[apex] {
            apex = i;
        }
    }
    let height = trace[apex] - base;
    if height <= 0.0 {
        return 0.0;
    }
    let half = base + 0.5 * height;
    // position, in cycles from the apex, at which the trace crosses half maximum between `outer` and `inner`
    let crossing = |outer: usize, inner: usize| -> f32 {
        let d = trace[inner] - trace[outer];
        let f = if d > 0.0 { (half - trace[outer]) / d } else { 0.0 };
        (outer.abs_diff(apex)) as f32 - f
    };
    let mut left = None;
    for i in (0..apex).rev() {
        if trace[i] <= half {
            left = Some(crossing(i, i + 1));
            break;
        }
    }
    let mut right = None;
    for i in (apex + 1)..trace.len() {
        if trace[i] <= half {
            right = Some(crossing(i, i - 1));
            break;
        }
    }
    match (left, right) {
        (Some(l), Some(r)) => l + r,
        _ => 0.0,
    }
}

#[pyclass]
pub struct PeakGroupQuantification {
    params: QuantificationParameters,
}

#[pymethods]
impl PeakGroupQuantification {
    #[new]
    pub fn new(params: QuantificationParameters) -> Self {
        Self { params }
    }

    pub fn quantify(
        &self,
        dia_data: &DIAData,
        lib: &SpecLibFlat,
        candidates: &CandidateCollection,
    ) -> SpecLibFlatQuantified {
        self.quantify_generic(dia_data, lib, candidates)
    }

    /// Elution peak width (FWHM, in cycles) of every candidate, from its fragment traces summed over the fragments
    /// within `center +- background_outer_cycles`, see `fwhm_cycles`. 0 = not measurable. Unlike the `fwhm_rt` of
    /// the scoring, it is not limited to the candidate's own cycles, so it is not censored for peaks wider than
    /// those. Meant for a sample of confident precursors, to set the cycles of the quantification for a run.
    pub fn elution_fwhm(
        &self,
        dia_data: &DIAData,
        lib: &SpecLibFlat,
        candidates: &CandidateCollection,
    ) -> Vec<f32> {
        candidates
            .par_iter()
            .map(|candidate| {
                let Some(precursor) = lib.get_precursor_by_idx_filtered(
                    candidate.precursor_idx,
                    true,
                    true,
                    false,
                    self.params.top_k_fragments,
                ) else {
                    return 0.0;
                };
                let outer = self.params.background_outer_cycles;
                let n_cycles = dia_data.rt_index().rt.len();
                let center = candidate.cycle_center;
                if center >= n_cycles {
                    return 0.0;
                }
                let start = center.saturating_sub(outer);
                let stop = (center + outer + 1).min(n_cycles);
                let trace = DenseXICObservation::new(
                    dia_data,
                    precursor.mz,
                    start,
                    stop,
                    if self.params.intensity_tolerance_ppm > 0.0 {
                        self.params.intensity_tolerance_ppm
                    } else {
                        self.params.tolerance_ppm
                    },
                    &precursor.fragment_mz,
                );
                let summed = trace.dense_xic.sum_axis(Axis(0)).to_vec();
                fwhm_cycles(&summed, center - start, 2)
            })
            .collect()
    }
}

impl PeakGroupQuantification {
    fn quantify_generic<T: DIADataTrait + Sync>(
        &self,
        dia_data: &T,
        lib: &SpecLibFlat,
        candidates: &CandidateCollection,
    ) -> SpecLibFlatQuantified {
        let start_time = Instant::now();

        let quantified_precursors: Vec<PrecursorQuantified> = candidates
            .par_iter()
            .filter_map(|candidate| {
                match lib.get_precursor_by_idx_filtered(
                    candidate.precursor_idx,
                    true,
                    true,  // Filter Y1 ions by default
                    false, // Quantification uses the short ions
                    self.params.top_k_fragments,
                ) {
                    Some(precursor) => self.quantify_precursor(dia_data, &precursor, candidate),
                    None => None,
                }
            })
            .collect();

        let duration = start_time.elapsed();
        println!(
            "Peak group quantification completed in {:.2}s for {} precursors",
            duration.as_secs_f64(),
            quantified_precursors.len()
        );

        SpecLibFlatQuantified::from_precursor_quantified_vec(quantified_precursors)
    }

    fn quantify_precursor<T: DIADataTrait>(
        &self,
        dia_data: &T,
        precursor: &crate::precursor::Precursor,
        candidate: &Candidate,
    ) -> Option<PrecursorQuantified> {
        let cycle_start = candidate.cycle_start;
        let cycle_stop = candidate.cycle_stop;
        let cycle_center = candidate.cycle_center;

        let num_cycles = cycle_stop - cycle_start;

        if num_cycles == 0 || cycle_center < cycle_start || cycle_center >= cycle_stop {
            return None;
        }

        let dense_xic_mz_obs = DenseXICMZObservation::new(
            dia_data,
            precursor.mz,
            cycle_start,
            cycle_stop,
            self.params.tolerance_ppm,
            &precursor.fragment_mz,
        );

        let num_fragments = precursor.fragment_mz.len();
        let mut fragment_correlation_observed = vec![0.0f32; num_fragments];

        let _center_cycle_idx = cycle_center - cycle_start;

        // Calculate observed m/z values and mass errors for all fragments
        let (fragment_mz_observed, fragment_mass_error_observed) = calculate_fragment_mz_and_errors(
            &dense_xic_mz_obs.dense_mz,
            &dense_xic_mz_obs.dense_xic,
            &precursor.fragment_mz,
        );

        let normalized_xic = normalize_profiles(&dense_xic_mz_obs.dense_xic, 1);

        // Filter to only non-zero profiles for median calculation (same as in scoring)
        let filtered_xic = filter_non_zero(&normalized_xic);
        let median_profile = median_axis_0(&filtered_xic);

        for fragment_idx in 0..num_fragments {
            let fragment_profile = normalized_xic.row(fragment_idx);
            let correlation = calculate_correlation_safe(
                fragment_profile.as_slice().unwrap_or(&[]),
                &median_profile,
            );
            fragment_correlation_observed[fragment_idx] = correlation;
        }

        // Observed intensities: the sum over the candidate's cycles, or - with background subtraction - the sum
        // over a fixed range around the center minus the off-peak level of the fragment's own trace
        let observation_intensities = if self.params.background_subtraction {
            let outer = self.params.background_outer_cycles;
            let n_cycles = dia_data.rt_index().rt.len();
            let trace_start = cycle_center.saturating_sub(outer);
            let trace_stop = (cycle_center + outer + 1).min(n_cycles);
            let trace = DenseXICObservation::new_with_isolation_margin(
                dia_data,
                precursor.mz,
                trace_start,
                trace_stop,
                if self.params.intensity_tolerance_ppm > 0.0 {
                    self.params.intensity_tolerance_ppm
                } else {
                    self.params.tolerance_ppm
                },
                &precursor.fragment_mz,
                self.params.intensity_isolation_margin_lower,
                self.params.intensity_isolation_margin_upper,
            );
            // A fragment without any signal within `tolerance_ppm` over the candidate's cycles has no observed
            // m/z and no mass error: it stays unquantified (intensity 0, dropped below), as before. So the set of
            // quantified fragments does not depend on the window of the intensity trace.
            let seen = dense_xic_mz_obs.dense_xic.sum_axis(Axis(1));
            let tolerance = if self.params.intensity_tolerance_ppm > 0.0 {
                self.params.intensity_tolerance_ppm
            } else {
                self.params.tolerance_ppm
            };
            let center = cycle_center - trace_start;
            let net = |row: &[f32]| {
                if self.params.quant_half_width > 0.0 {
                    background_subtracted_weighted_sum(
                        row,
                        center,
                        self.params.quant_half_width,
                        self.params.background_inner_cycles,
                    )
                } else {
                    background_subtracted_sum(
                        row,
                        center,
                        self.params.quant_half_cycles,
                        self.params.background_inner_cycles,
                    )
                }
            };
            // Q1 baseline: the observations whose (widened) window ends within `intensity_isolation_flank` below
            // or above the precursor. Each side is summed over its observations and gets the same off-peak
            // subtraction, so what is left is signal that elutes with the precursor but sits outside its Q1 peak.
            let flank = self.params.intensity_isolation_flank;
            let (lower_obs, upper_obs): (Vec<usize>, Vec<usize>) = if flank > 0.0 {
                let margin_lower = self.params.intensity_isolation_margin_lower;
                let margin_upper = self.params.intensity_isolation_margin_upper;
                let side = |below: bool| {
                    (0..dia_data.num_observations())
                        .filter(|&obs_idx| {
                            let window = dia_data.isolation_window(obs_idx);
                            if below {
                                // the observation lies below the precursor
                                window[1] + margin_upper < precursor.mz
                                    && window[1] + margin_upper + flank >= precursor.mz
                            } else {
                                window[0] - margin_lower > precursor.mz
                                    && window[0] - margin_lower - flank <= precursor.mz
                            }
                        })
                        .collect::<Vec<usize>>()
                };
                (side(true), side(false))
            } else {
                (Vec::new(), Vec::new())
            };
            let n_box = trace.contributing_obs_indices.len();
            let flank_trace = |obs: &Vec<usize>| {
                if obs.is_empty() {
                    None
                } else {
                    Some(DenseXICObservation::new_for_observations(
                        dia_data,
                        obs.clone(),
                        trace_start,
                        trace_stop,
                        tolerance,
                        &precursor.fragment_mz,
                    ))
                }
            };
            let lower_trace = flank_trace(&lower_obs);
            let upper_trace = flank_trace(&upper_obs);
            trace
                .dense_xic
                .rows()
                .into_iter()
                .zip(seen.iter())
                .enumerate()
                .map(|(fragment_idx, (row, &s))| {
                    if s <= 0.0 {
                        0.0
                    } else {
                        let per_step = |t: &Option<DenseXICObservation>, n: usize| {
                            t.as_ref().map(|t| {
                                net(t.dense_xic.row(fragment_idx).as_slice().unwrap_or(&[]))
                                    / n as f32
                            })
                        };
                        net(row.as_slice().unwrap_or(&[]))
                            - n_box as f32
                                * q1_baseline_per_step(
                                    per_step(&lower_trace, lower_obs.len()),
                                    per_step(&upper_trace, upper_obs.len()),
                                )
                    }
                })
                .collect::<Vec<f32>>()
        } else {
            dense_xic_mz_obs.dense_xic.sum_axis(Axis(1)).to_vec()
        };

        let rt_observed = dia_data.rt_index().rt[cycle_center];

        let precursor_quantified = PrecursorQuantified {
            precursor_idx: precursor.precursor_idx,
            mz_library: precursor.mz_library,
            mz: precursor.mz,
            rt_library: precursor.rt_library,
            rt: precursor.rt,
            naa: precursor.naa,
            rank: candidate.rank,
            rt_observed,
            // Clone is necessary because we only have a borrowed reference (&Precursor) to the precursor,
            // but PrecursorQuantified needs to own its Vec<T> data. Since Vec<T> contains heap-allocated
            // data, we must clone to create new owned copies rather than trying to move from a borrowed value.
            fragment_mz_library: precursor.fragment_mz_library.clone(),
            fragment_mz: precursor.fragment_mz.clone(),
            fragment_intensity: observation_intensities,
            fragment_cardinality: precursor.fragment_cardinality.clone(),
            fragment_charge: precursor.fragment_charge.clone(),
            fragment_loss_type: precursor.fragment_loss_type.clone(),
            fragment_number: precursor.fragment_number.clone(),
            fragment_position: precursor.fragment_position.clone(),
            fragment_type: precursor.fragment_type.clone(),
            fragment_mz_observed,
            fragment_correlation_observed,
            fragment_mass_error_observed,
        };

        precursor_quantified.filter_fragments_by_intensity(0.0)
    }
}

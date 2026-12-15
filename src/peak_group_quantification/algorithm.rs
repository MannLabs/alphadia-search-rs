use rayon::prelude::*;
use std::time::Instant;

use crate::candidate::{Candidate, CandidateCollection};
use crate::dense_xic_observation::DenseXICMZObservation;
use crate::isotope::{isotope_eligible_fragments, MONOISOTOPIC};
use crate::mobility_refinement::{candidate_mobility_filter, refined_mobility_filter};
use crate::peak_group_scoring::utils::{
    correlation_axis_0, filter_non_zero, median_axis_0, normalize_profiles,
};
use crate::precursor::Precursor;
use crate::precursor_quantified::PrecursorQuantified;
use crate::traits::DIADataTrait;
use crate::utils::calculate_fragment_mz_and_errors;
use crate::{SpecLibFlat, SpecLibFlatQuantified};
use numpy::ndarray::Axis;

use super::QuantificationParameters;

pub(super) fn quantify_generic<T: DIADataTrait + Sync>(
    params: &QuantificationParameters,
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
                params.top_k_fragments,
            ) {
                Some(precursor) => {
                    let precursor = if params.fragment_isotopes {
                        let eligible = isotope_eligible_fragments(
                            &precursor,
                            lib.elution_group_members(precursor.precursor_idx),
                            params.tolerance_ppm,
                        );
                        precursor.with_mplus1_rows(&eligible)
                    } else {
                        precursor
                    };
                    quantify_precursor(params, dia_data, &precursor, candidate)
                }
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

/// Quantifies one candidate, with a row for every fragment row of `precursor`.
///
/// The correlation of every row is against the median profile of the monoisotopic rows, so that M+1 rows do not
/// change the reference profile.
pub(super) fn quantify_precursor<T: DIADataTrait>(
    params: &QuantificationParameters,
    dia_data: &T,
    precursor: &Precursor,
    candidate: &Candidate,
) -> Option<PrecursorQuantified> {
    let cycle_start = candidate.cycle_start;
    let cycle_stop = candidate.cycle_stop;
    let cycle_center = candidate.cycle_center;

    let num_cycles = cycle_stop - cycle_start;

    if num_cycles == 0 || cycle_center < cycle_start || cycle_center >= cycle_stop {
        return None;
    }

    let mobility = refined_mobility_filter(
        dia_data,
        precursor.mz,
        candidate_mobility_filter(
            dia_data,
            candidate,
            precursor.mobility_filter(params.mobility_tolerance),
        ),
        &precursor.fragment_mz,
        cycle_start,
        cycle_stop,
        params.tolerance_ppm,
        params.mobility_refine_tolerance,
    );
    let dense_xic_mz_obs = DenseXICMZObservation::new(
        dia_data,
        precursor.mz,
        mobility,
        cycle_start,
        cycle_stop,
        params.tolerance_ppm,
        &precursor.fragment_mz,
    );

    // Calculate observed m/z values and mass errors for all fragments
    let (fragment_mz_observed, fragment_mass_error_observed) = calculate_fragment_mz_and_errors(
        &dense_xic_mz_obs.dense_mz,
        &dense_xic_mz_obs.dense_xic,
        &precursor.fragment_mz,
    );

    let normalized_xic = normalize_profiles(&dense_xic_mz_obs.dense_xic, 1);

    // Filter to only non-zero profiles for median calculation (same as in scoring)
    let monoisotopic_rows: Vec<usize> = (0..precursor.fragment_isotope.len())
        .filter(|&i| precursor.fragment_isotope[i] == MONOISOTOPIC)
        .collect();
    let filtered_xic = filter_non_zero(&normalized_xic.select(Axis(0), &monoisotopic_rows));
    let median_profile = median_axis_0(&filtered_xic);

    let fragment_correlation_observed = correlation_axis_0(&median_profile, &normalized_xic);

    // Calculate observed intensities from the dense XIC observation (sum across cycles)
    let observation_intensities = match params.background {
        1 => edge_baseline_intensities(&dense_xic_mz_obs.dense_xic),
        2 => profile_fit_intensities(&dense_xic_mz_obs.dense_xic, &median_profile),
        3 => offset_corrected_intensities(&dense_xic_mz_obs.dense_xic, &median_profile, 1.0),
        4 => offset_corrected_intensities(&dense_xic_mz_obs.dense_xic, &median_profile, 0.5),
        5..=8 => {
            let flanks = flank_background(
                dia_data,
                precursor,
                mobility,
                cycle_start,
                cycle_stop,
                params.tolerance_ppm,
                params.background == 6 || params.background == 8,
                if params.background >= 7 { 3 } else { 1 },
            );
            let width = num_cycles as f32 * params.background_share;
            let sums = dense_xic_mz_obs.dense_xic.sum_axis(Axis(1));
            numpy::ndarray::Array1::from_iter(
                sums.iter()
                    .zip(flanks.iter())
                    .map(|(&sum, &level)| (sum - width * level).max(0.0)),
            )
        }
        _ => dense_xic_mz_obs.dense_xic.sum_axis(Axis(1)),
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
        score: candidate.score,
        cycle_start: candidate.cycle_start,
        cycle_center: candidate.cycle_center,
        cycle_stop: candidate.cycle_stop,
        // Clone is necessary because we only have a borrowed reference (&Precursor) to the precursor,
        // but PrecursorQuantified needs to own its Vec<T> data. Since Vec<T> contains heap-allocated
        // data, we must clone to create new owned copies rather than trying to move from a borrowed value.
        fragment_mz_library: precursor.fragment_mz_library.clone(),
        fragment_mz: precursor.fragment_mz.clone(),
        fragment_intensity: observation_intensities.to_vec(),
        fragment_intensity_library: precursor.fragment_intensity.clone(),
        fragment_cardinality: precursor.fragment_cardinality.clone(),
        fragment_charge: precursor.fragment_charge.clone(),
        fragment_loss_type: precursor.fragment_loss_type.clone(),
        fragment_number: precursor.fragment_number.clone(),
        fragment_position: precursor.fragment_position.clone(),
        fragment_type: precursor.fragment_type.clone(),
        fragment_isotope: precursor.fragment_isotope.clone(),
        fragment_mz_observed,
        fragment_correlation_observed,
        fragment_mass_error_observed,
    };

    precursor_quantified.filter_fragments_by_intensity(0.0)
}

/// Sum of every row above its baseline, the lower mean of its first two and its last two cycles.
fn edge_baseline_intensities(xic: &numpy::ndarray::Array2<f32>) -> numpy::ndarray::Array1<f32> {
    let n = xic.ncols();
    let k = 2.min(n);
    xic.rows()
        .into_iter()
        .map(|row| {
            let head = row.iter().take(k).sum::<f32>() / k.max(1) as f32;
            let tail = row.iter().skip(n - k).sum::<f32>() / k.max(1) as f32;
            let baseline = head.min(tail);
            row.iter().map(|&x| (x - baseline).max(0.0)).sum()
        })
        .collect()
}

/// Area of the profile part of every row: least squares of the row on `profile` with an offset.
fn profile_fit_intensities(
    xic: &numpy::ndarray::Array2<f32>,
    profile: &[f32],
) -> numpy::ndarray::Array1<f32> {
    let n = profile.len() as f32;
    if profile.len() < 3 || profile.len() != xic.ncols() {
        return xic.sum_axis(Axis(1));
    }
    let p_sum: f32 = profile.iter().sum();
    let p_mean = p_sum / n;
    let var: f32 = profile.iter().map(|&p| (p - p_mean) * (p - p_mean)).sum();
    if var <= 0.0 || p_sum <= 0.0 {
        return xic.sum_axis(Axis(1));
    }
    xic.rows()
        .into_iter()
        .map(|row| {
            let x_mean = row.sum() / n;
            let cov: f32 = row
                .iter()
                .zip(profile.iter())
                .map(|(&x, &p)| (x - x_mean) * (p - p_mean))
                .sum();
            let slope = (cov / var).max(0.0);
            (slope * p_sum).min(row.sum())
        })
        .collect()
}

/// Sum of every row minus `share` of its positive offset over the window, the offset from a least squares fit of the
/// row on `profile`.
fn offset_corrected_intensities(
    xic: &numpy::ndarray::Array2<f32>,
    profile: &[f32],
    share: f32,
) -> numpy::ndarray::Array1<f32> {
    let n = profile.len() as f32;
    if profile.len() < 3 || profile.len() != xic.ncols() {
        return xic.sum_axis(Axis(1));
    }
    let p_sum: f32 = profile.iter().sum();
    let p_mean = p_sum / n;
    let var: f32 = profile.iter().map(|&p| (p - p_mean) * (p - p_mean)).sum();
    if var <= 0.0 || p_sum <= 0.0 {
        return xic.sum_axis(Axis(1));
    }
    xic.rows()
        .into_iter()
        .map(|row| {
            let sum = row.sum();
            let x_mean = sum / n;
            let cov: f32 = row
                .iter()
                .zip(profile.iter())
                .map(|(&x, &p)| (x - x_mean) * (p - p_mean))
                .sum();
            let slope = (cov / var).max(0.0);
            let offset = (x_mean - slope * p_mean).max(0.0);
            (sum - share * n * offset).max(0.0)
        })
        .collect()
}

/// Background level per fragment row: the mean (or median) intensity per cycle of the cycles next to the peak window,
/// one window width on each side.
#[allow(clippy::too_many_arguments)]
fn flank_background<T: DIADataTrait>(
    dia_data: &T,
    precursor: &Precursor,
    mobility: crate::traits::MobilityFilter,
    cycle_start: usize,
    cycle_stop: usize,
    tolerance_ppm: f32,
    median: bool,
    widths: usize,
) -> Vec<f32> {
    let width = (cycle_stop - cycle_start) * widths;
    let num_cycles = dia_data.rt_index().rt.len();
    let lower = cycle_start.saturating_sub(width);
    let upper = (cycle_stop + width).min(num_cycles);
    let num_rows = precursor.fragment_mz.len();
    let mut values: Vec<Vec<f32>> = vec![Vec::new(); num_rows];
    for (start, stop) in [(lower, cycle_start), (cycle_stop, upper)] {
        if stop <= start {
            continue;
        }
        let obs = DenseXICMZObservation::new(
            dia_data,
            precursor.mz,
            mobility,
            start,
            stop,
            tolerance_ppm,
            &precursor.fragment_mz,
        );
        for (row, values) in obs.dense_xic.rows().into_iter().zip(values.iter_mut()) {
            values.extend(row.iter().copied());
        }
    }
    values
        .into_iter()
        .map(|mut v| {
            if v.is_empty() {
                return 0.0;
            }
            if median {
                v.sort_by(|a, b| a.total_cmp(b));
                v[v.len() / 2]
            } else {
                v.iter().sum::<f32>() / v.len() as f32
            }
        })
        .collect()
}

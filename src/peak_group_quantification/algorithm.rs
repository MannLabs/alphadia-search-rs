//! Quantification of a candidate, with each fragment row summed over the isolation windows that hold its signal
//! (see `crate::isolation`).

use numpy::ndarray::{Array1, Array2, Axis};
use rayon::prelude::*;
use std::time::Instant;

use super::QuantificationParameters;
use crate::candidate::{Candidate, CandidateCollection};
use crate::isolation::{FragmentRow, IsolatedPrecursor};
use crate::isotope::{isotope_eligible_fragments, isotope_mz, MONOISOTOPIC};
use crate::peak_group_scoring::utils::{
    correlation_axis_0, filter_non_zero, median_axis_0, normalize_profiles,
};
use crate::precursor::Precursor;
use crate::precursor_quantified::PrecursorQuantified;
use crate::speclib_flat::ShortIons;
use crate::traits::DIADataTrait;
use crate::utils::calculate_fragment_mz_and_errors;
use crate::{SpecLibFlat, SpecLibFlatQuantified};

/// Smallest expected signal of another window in the sum of a fragment row, relative to the M0 fragment signal of the
/// fully isolated precursor. A fragment row leaves out the other windows below this limit.
///
/// A window without the precursor still holds interference of about 2 % of that signal. Below this limit, a window
/// adds more interference than useful signal. This compresses fold changes.
const MIN_EXPECTED_SIGNAL: f64 = 0.2;

/// Width of each side of the peak that measures the background, in peak widths.
const BACKGROUND_SIDE_WIDTHS: usize = 3;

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
            let precursor = lib.get_precursor_by_idx_filtered(
                candidate.precursor_idx,
                ShortIons::Keep,
                params.top_k_fragments,
            )?;
            let isotope_eligible = if params.fragment_isotopes {
                isotope_eligible_fragments(
                    &precursor,
                    lib.elution_group_members(precursor.precursor_idx),
                    params.tolerance_ppm,
                )
            } else {
                vec![false; precursor.fragment_mz.len()]
            };
            quantify_precursor(params, dia_data, &precursor, &isotope_eligible, candidate)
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

/// Quantify one candidate. Each fragment gets an M0 row. Each fragment that `isotope_eligible` marks also gets an
/// M+1 row if a window expects its signal.
///
/// The XIC of a row is the sum over the own window and the other windows with an expected signal of at least
/// `MIN_EXPECTED_SIGNAL`. The library intensity of a row is the fragment intensity times the summed expected signal,
/// so the library pattern still predicts every row. Each row correlates with the median profile of the M0 rows.
pub(super) fn quantify_precursor<T: DIADataTrait>(
    params: &QuantificationParameters,
    dia_data: &T,
    precursor: &Precursor,
    isotope_eligible: &[bool],
    candidate: &Candidate,
) -> Option<PrecursorQuantified> {
    let (cycle_start, cycle_stop, cycle_center) = (
        candidate.cycle_start,
        candidate.cycle_stop,
        candidate.cycle_center,
    );
    let CandidateRows {
        isolation,
        rows,
        xic,
        mz,
    } = extract_rows(params, dia_data, precursor, isotope_eligible, candidate)?;

    let row_mz: Vec<f32> = rows.iter().map(|row| row.mz(precursor)).collect();
    let (mz_observed, mass_error) = calculate_fragment_mz_and_errors(&mz, &xic, &row_mz);
    let correlation = profile_correlation(&rows, &xic);
    let intensity = xic.sum_axis(Axis(1));

    let background = fragment_background(
        params,
        dia_data,
        precursor,
        &isolation,
        &rows,
        cycle_start,
        cycle_stop,
    );

    let of_fragment =
        |values: &[u8]| -> Vec<u8> { rows.iter().map(|row| values[row.fragment]).collect() };
    PrecursorQuantified {
        precursor_idx: precursor.precursor_idx,
        mz_library: precursor.mz_library,
        mz: precursor.mz,
        rt_library: precursor.rt_library,
        rt: precursor.rt,
        naa: precursor.naa,
        rank: candidate.rank,
        rt_observed: dia_data.rt_index().rt[cycle_center],
        score: candidate.score,
        cycle_start,
        cycle_center,
        cycle_stop,
        fragment_mz_library: rows
            .iter()
            .map(|row| {
                isotope_mz(
                    precursor.fragment_mz_library[row.fragment],
                    precursor.fragment_charge[row.fragment],
                    row.isotope,
                )
            })
            .collect(),
        fragment_mz: row_mz,
        fragment_intensity: intensity.to_vec(),
        fragment_background: background.to_vec(),
        fragment_intensity_library: rows
            .iter()
            .map(|row| (precursor.fragment_intensity[row.fragment] as f64 * row.expected) as f32)
            .collect(),
        fragment_cardinality: of_fragment(&precursor.fragment_cardinality),
        fragment_charge: of_fragment(&precursor.fragment_charge),
        fragment_loss_type: of_fragment(&precursor.fragment_loss_type),
        fragment_number: of_fragment(&precursor.fragment_number),
        fragment_position: of_fragment(&precursor.fragment_position),
        fragment_type: of_fragment(&precursor.fragment_type),
        fragment_isotope: rows.iter().map(|row| row.isotope).collect(),
        fragment_mz_observed: mz_observed,
        fragment_correlation_observed: correlation,
        fragment_mass_error_observed: mass_error,
    }
    .filter_fragments_by_intensity(0.0)
}

/// The background of a row is the mean signal next to the peak, scaled to the width of the peak. It is the lower one
/// of both sides, so that a neighbouring peak on one side does not count as background.
fn fragment_background<T: DIADataTrait>(
    params: &QuantificationParameters,
    dia_data: &T,
    precursor: &Precursor,
    isolation: &IsolatedPrecursor<T>,
    rows: &[FragmentRow],
    cycle_start: usize,
    cycle_stop: usize,
) -> Array1<f32> {
    let n_cycles = cycle_stop - cycle_start;
    let side_width = BACKGROUND_SIDE_WIDTHS * n_cycles;
    let last_cycle = dia_data.rt_index().rt.len();
    let sides = [
        (cycle_start.saturating_sub(side_width), cycle_start),
        (cycle_stop, (cycle_stop + side_width).min(last_cycle)),
    ];
    sides
        .into_iter()
        .filter(|(start, stop)| stop > start)
        .map(|(start, stop)| {
            let (side, _) =
                isolation.extract(dia_data, precursor, rows, start, stop, params.tolerance_ppm);
            side.sum_axis(Axis(1)) * (n_cycles as f32 / (stop - start) as f32)
        })
        .reduce(|left, right| Array1::from_shape_fn(left.len(), |row| left[row].min(right[row])))
        .unwrap_or_else(|| Array1::zeros(rows.len()))
}

/// The correlation of each row with the median profile of the M0 rows.
fn profile_correlation(rows: &[FragmentRow], xic: &Array2<f32>) -> Vec<f32> {
    let normalized = normalize_profiles(xic, 1);
    let monoisotopic: Vec<usize> = (0..rows.len())
        .filter(|&r| rows[r].isotope == MONOISOTOPIC)
        .collect();
    let median_profile =
        median_axis_0(&filter_non_zero(&normalized.select(Axis(0), &monoisotopic)));
    correlation_axis_0(&median_profile, &normalized)
}

/// The fragment rows of a candidate, their XICs and their observed m/z, as rows × cycles.
struct CandidateRows<T: DIADataTrait> {
    isolation: IsolatedPrecursor<T>,
    rows: Vec<FragmentRow>,
    xic: Array2<f32>,
    mz: Array2<f32>,
}

fn extract_rows<T: DIADataTrait>(
    params: &QuantificationParameters,
    dia_data: &T,
    precursor: &Precursor,
    isotope_eligible: &[bool],
    candidate: &Candidate,
) -> Option<CandidateRows<T>> {
    let (cycle_start, cycle_stop, cycle_center) = (
        candidate.cycle_start,
        candidate.cycle_stop,
        candidate.cycle_center,
    );
    if cycle_stop == cycle_start || cycle_center < cycle_start || cycle_center >= cycle_stop {
        return None;
    }
    let isolation = IsolatedPrecursor::new(
        dia_data,
        precursor.mz,
        precursor.charge,
        candidate.centred_mobility_filter(
            dia_data,
            precursor,
            precursor.mobility_filter(params.mobility_tolerance),
            params.tolerance_ppm,
        ),
    )?;
    let rows = isolation.fragment_rows(precursor, isotope_eligible, MIN_EXPECTED_SIGNAL);
    let (xic, mz) = isolation.extract(
        dia_data,
        precursor,
        &rows,
        cycle_start,
        cycle_stop,
        params.tolerance_ppm,
    );
    Some(CandidateRows {
        isolation,
        rows,
        xic,
        mz,
    })
}

/// The library and observed m/z of each M0 fragment in each cycle of the candidates, for the fragments with a profile
/// correlation above `min_correlation`.
///
/// `fragment_mz_observed` of `quantify_generic` is the intensity-weighted mean of these centroids per fragment, so it
/// spreads less than the peaks that the tolerance has to hold.
pub(super) fn fragment_centroids<T: DIADataTrait + Sync>(
    params: &QuantificationParameters,
    dia_data: &T,
    lib: &SpecLibFlat,
    candidates: &CandidateCollection,
    min_correlation: f32,
) -> Vec<(f32, f32)> {
    candidates
        .par_iter()
        .filter_map(|candidate| {
            let precursor = lib.get_precursor_by_idx_filtered(
                candidate.precursor_idx,
                ShortIons::Keep,
                params.top_k_fragments,
            )?;
            let no_isotopes = vec![false; precursor.fragment_mz.len()];
            let CandidateRows { rows, xic, mz, .. } =
                extract_rows(params, dia_data, &precursor, &no_isotopes, candidate)?;
            let correlation = profile_correlation(&rows, &xic);
            Some(
                xic.indexed_iter()
                    .filter(|&((row, _), &intensity)| {
                        intensity > 0.0 && correlation[row] > min_correlation
                    })
                    .map(|((row, cycle), _)| {
                        (
                            precursor.fragment_mz_library[rows[row].fragment],
                            mz[[row, cycle]],
                        )
                    })
                    .collect::<Vec<_>>(),
            )
        })
        .flatten_iter()
        .collect()
}

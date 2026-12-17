//! Quantification of a candidate over the isolation windows that hold its fragment signal (see `crate::isolation`).

use numpy::ndarray::Axis;

use super::QuantificationParameters;
use crate::candidate::Candidate;
use crate::isolation::{matched_filter, IsolatedPrecursor, SignalRow, OWN_WINDOW};
use crate::isotope::{isotope_mz, MONOISOTOPIC, MPLUS1};
use crate::peak_group_scoring::utils::{
    correlation_axis_0, filter_non_zero, median_axis_0, normalize_profiles,
};
use crate::precursor::Precursor;
use crate::precursor_quantified::PrecursorQuantified;
use crate::traits::DIADataTrait;
use crate::utils::calculate_fragment_mz_and_errors;

/// Quantifies one candidate with one row for the M0 peak of each fragment and one for the M+1 peak of each
/// isotope-eligible fragment, like `quantify_precursor`, over all isolation windows that record a part of the
/// precursor.
///
/// The XIC of a row is the matched-filter estimate over the windows (see `crate::isolation::matched_filter`), times
/// the summed expected signal of the windows. This keeps the row on the scale of the observed signal: with one
/// window that transmits the whole precursor, it is the XIC of that window. The library intensity of a row is the
/// library intensity of its fragment times the same sum, so that the library pattern predicts all rows. The
/// variance model of the precursor quantities reads both on this scale.
///
/// The correlation of every row is against the median profile of the monoisotopic rows.
pub(super) fn quantify<T: DIADataTrait>(
    params: &QuantificationParameters,
    dia_data: &T,
    precursor: &Precursor,
    isotope_eligible: &[bool],
    isolation: &IsolatedPrecursor<T>,
    candidate: &Candidate,
) -> Option<PrecursorQuantified> {
    let (cycle_start, cycle_stop, cycle_center) = (
        candidate.cycle_start,
        candidate.cycle_stop,
        candidate.cycle_center,
    );
    if cycle_stop == cycle_start || cycle_center < cycle_start || cycle_center >= cycle_stop {
        return None;
    }
    let window_rows = isolation.signal_rows(precursor, isotope_eligible, MPLUS1);
    let (window_xic, window_mz) = isolation.extract(
        dia_data,
        precursor,
        &window_rows,
        cycle_start,
        cycle_stop,
        params.tolerance_ppm,
    );
    let (keys, mut xic, Some(mz)) = matched_filter(
        &window_rows,
        &window_xic,
        Some(&window_mz),
        |row| (row.isotope, row.fragment),
        false,
        isolation
            .acquired(dia_data, cycle_start, cycle_stop)
            .as_ref(),
    ) else {
        unreachable!("the matched filter returns the m/z if it gets the m/z")
    };
    let rows: Vec<SignalRow> = keys
        .into_iter()
        .enumerate()
        .map(|(index, ((isotope, fragment), total))| {
            xic.row_mut(index).mapv_inplace(|v| v * total as f32);
            SignalRow {
                window: OWN_WINDOW,
                fragment,
                isotope,
                expected: total,
            }
        })
        .collect();

    let row_mz: Vec<f32> = rows.iter().map(|row| row.mz(precursor)).collect();
    let (mz_observed, mass_error) = calculate_fragment_mz_and_errors(&mz, &xic, &row_mz);
    let normalized = normalize_profiles(&xic, 1);
    let monoisotopic: Vec<usize> = (0..rows.len())
        .filter(|&r| rows[r].isotope == MONOISOTOPIC)
        .collect();
    let median_profile =
        median_axis_0(&filter_non_zero(&normalized.select(Axis(0), &monoisotopic)));
    let correlation = correlation_axis_0(&median_profile, &normalized);
    let intensity = xic.sum_axis(Axis(1));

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

//! Divides the quantified signal of shared fragments between the quantified precursors.

use rayon::prelude::*;

use super::algorithm::CandidatePeak;
use super::signal::LibraryIons;
use super::split::Split;
use crate::precursor_quantified::PrecursorQuantified;
use crate::speclib_flat::ShortIons;
use crate::traits::{DIADataTrait, DEFAULT_MOBILITY_TOLERANCE};
use crate::SpecLibFlat;

/// Scales the intensity of each fragment row to the part that `Split` leaves the precursor. The rows without signal
/// must be present, since they lower the abundance of their precursor. A precursor that would lose all signal keeps it.
pub fn split_quantified<T: DIADataTrait + Sync>(
    dia_data: &T,
    lib: &SpecLibFlat,
    precursors: &mut [PrecursorQuantified],
    fwhm_rt: f32,
    mass_tolerance: f32,
) {
    let (orders, peaks): (Vec<Vec<usize>>, Vec<CandidatePeak>) = precursors
        .par_iter()
        .map(|precursor| quantified_peak(lib, precursor))
        .unzip();
    let is_plausible = vec![true; peaks.len()];
    let split = Split::new(dia_data, peaks, &is_plausible, fwhm_rt, mass_tolerance);
    precursors
        .par_iter_mut()
        .enumerate()
        .for_each(|(c, precursor)| {
            let mut left = precursor.fragment_intensity.clone();
            for (&row, share) in orders[c].iter().zip(split.own_share(c)) {
                left[row] *= share as f32;
            }
            if left.iter().any(|&intensity| intensity > 0.0) {
                precursor.fragment_intensity = left;
            }
        });
}

/// The fragment row of each ion, and the fragment rows of `precursor` as ions by m/z.
fn quantified_peak(
    lib: &SpecLibFlat,
    precursor: &PrecursorQuantified,
) -> (Vec<usize>, CandidatePeak) {
    let mut order: Vec<usize> = (0..precursor.fragment_mz.len()).collect();
    order.sort_by(|&a, &b| precursor.fragment_mz[a].total_cmp(&precursor.fragment_mz[b]));
    let in_order = |values: &[f32]| -> Vec<f32> { order.iter().map(|&row| values[row]).collect() };
    let mobility = lib
        .get_precursor_by_idx_filtered(precursor.precursor_idx, ShortIons::Keep, 0)
        .expect("a quantified precursor is in the library")
        .mobility_filter(DEFAULT_MOBILITY_TOLERANCE);
    let peak = CandidatePeak {
        precursor_mz: precursor.mz,
        precursor_charge: lib.precursor_charge(precursor.precursor_idx).unwrap_or(1),
        mobility,
        apex_cycle: precursor.cycle_center,
        first_cycle: precursor.cycle_start,
        // the intensity of a row is the plain sum of the cycles
        elution: vec![1.0; precursor.cycle_stop - precursor.cycle_start],
        ions: LibraryIons {
            mz: in_order(&precursor.fragment_mz),
            intensity: in_order(&precursor.fragment_intensity_library),
        },
    };
    (order, peak)
}

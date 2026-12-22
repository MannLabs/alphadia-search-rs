//! Signal deconvolution. Decides which candidates have fragment signal of their own, when the signal of the better
//! candidates around them is accounted for.

mod algorithm;
mod fit;
mod signal;
#[cfg(test)]
mod tests;

use std::collections::HashMap;

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::any_dia_data::{with_dia_data, AnyDIAData};
use crate::candidate::{Candidate, CandidateCollection};
use crate::kernel::FWHM_PER_SIGMA;
use crate::speclib_flat::ShortIons;
use crate::traits::{DIADataTrait, DEFAULT_MOBILITY_TOLERANCE};
use crate::SpecLibFlat;
use algorithm::{has_own_signal, CandidatePeak};
use signal::LibraryIons;

/// Candidates in, mask out.
///
/// The description below comes from `src/signal_deconvolution/DOCS.md`. It gives the problem, the model and the
/// decision.
#[doc = include_str!("DOCS.md")]
#[pyclass]
pub struct SignalDeconvolution {
    mass_tolerance: f32,
    fwhm_rt: f32,
}

#[pymethods]
impl SignalDeconvolution {
    /// * `mass_tolerance` - the mass tolerance of the search in ppm.
    /// * `fwhm_rt` - the full width at half maximum of the elution peaks in seconds.
    #[new]
    fn new(mass_tolerance: f32, fwhm_rt: f32) -> PyResult<Self> {
        for (name, value) in [("mass_tolerance", mass_tolerance), ("fwhm_rt", fwhm_rt)] {
            if !(value.is_finite() && value > 0.0) {
                return Err(PyValueError::new_err(format!(
                    "{name} must be a positive number, got {value}"
                )));
            }
        }
        Ok(Self {
            mass_tolerance,
            fwhm_rt,
        })
    }

    /// Gives for each PSM whether its candidate has signal of its own next to the candidates of the better PSMs.
    ///
    /// `precursor_idx[i]` and `rank[i]` identify the candidate of PSM `i` in `candidates`, and a lower `proba[i]` is
    /// better. `precursor_idx` and then `rank` break a tie, so the order of the PSMs has no effect.
    ///
    /// Raises `ValueError` if the arrays have different lengths, `proba` contains NaN, a PSM is repeated or not in
    /// `candidates`, or its precursor is not in `lib` or has no charge.
    #[allow(clippy::too_many_arguments)]
    fn has_own_signal<'py>(
        &self,
        py: Python<'py>,
        dia_data: AnyDIAData<'_>,
        lib: &SpecLibFlat,
        candidates: &CandidateCollection,
        precursor_idx: PyReadonlyArray1<'_, u64>,
        rank: PyReadonlyArray1<'_, u64>,
        proba: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray1<bool>>> {
        let order = best_first(
            precursor_idx.as_slice()?,
            rank.as_slice()?,
            proba.as_slice()?,
        )
        .map_err(PyValueError::new_err)?;
        let mask = with_dia_data!(dia_data, |data| self.mask(data, lib, candidates, &order))
            .map_err(PyValueError::new_err)?;
        Ok(mask.into_pyarray(py))
    }
}

/// A PSM: its row in the arrays of the caller and the (precursor index, rank) of its candidate.
type Psm = (usize, (usize, usize));

/// The PSMs from the best to the worst.
fn best_first(precursor_idx: &[u64], rank: &[u64], proba: &[f64]) -> Result<Vec<Psm>, String> {
    if precursor_idx.len() != proba.len() || rank.len() != proba.len() {
        return Err(format!(
            "precursor_idx, rank and proba must have the same length, got {}, {} and {}",
            precursor_idx.len(),
            rank.len(),
            proba.len()
        ));
    }
    if let Some(row) = proba.iter().position(|p| p.is_nan()) {
        return Err(format!(
            "proba must not contain NaN, found one at index {row}"
        ));
    }
    let mut psms: Vec<Psm> = precursor_idx
        .iter()
        .zip(rank)
        .map(|(&precursor_idx, &rank)| (precursor_idx as usize, rank as usize))
        .enumerate()
        .collect();
    psms.sort_unstable_by(|(a, key_a), (b, key_b)| {
        proba[*a].total_cmp(&proba[*b]).then(key_a.cmp(key_b))
    });
    Ok(psms)
}

impl SignalDeconvolution {
    /// The mask in the row order of the caller, for the PSMs `best_first`.
    fn mask<T: DIADataTrait + Sync>(
        &self,
        dia_data: &T,
        lib: &SpecLibFlat,
        candidates: &CandidateCollection,
        best_first: &[Psm],
    ) -> Result<Vec<bool>, String> {
        let mut candidate_of: HashMap<(usize, usize), Option<&Candidate>> =
            best_first.iter().map(|&(_, key)| (key, None)).collect();
        if candidate_of.len() < best_first.len() {
            return Err("a candidate is given more than once".to_string());
        }
        for candidate in candidates.iter() {
            if let Some(slot) = candidate_of.get_mut(&(candidate.precursor_idx, candidate.rank)) {
                *slot = Some(candidate);
            }
        }
        let peaks = best_first
            .par_iter()
            .map(|(_, key)| {
                let candidate = candidate_of[key].ok_or_else(|| {
                    format!("precursor {} with rank {} is not a candidate", key.0, key.1)
                })?;
                self.candidate_peak(dia_data, lib, candidate)
            })
            .collect::<Result<Vec<_>, _>>()?;

        let mut mask = vec![true; best_first.len()];
        let own_signal = has_own_signal(dia_data, &peaks, self.mass_tolerance);
        for (&(row, _), own_signal) in best_first.iter().zip(own_signal) {
            mask[row] = own_signal;
        }
        Ok(mask)
    }

    fn candidate_peak<T: DIADataTrait>(
        &self,
        dia_data: &T,
        lib: &SpecLibFlat,
        candidate: &Candidate,
    ) -> Result<CandidatePeak, String> {
        let idx = candidate.precursor_idx;
        let precursor = lib
            .get_precursor_by_idx_filtered(idx, ShortIons::Keep, usize::MAX)
            .ok_or_else(|| format!("precursor {idx} is not in the spectral library"))?;
        let rt = &dia_data.rt_index().rt;
        let sigma = self.fwhm_rt / FWHM_PER_SIGMA;
        let elution: Vec<f64> = (candidate.cycle_start..candidate.cycle_stop)
            .map(|cycle| {
                let distance = f64::from((rt[cycle] - rt[candidate.cycle_center]) / sigma);
                (-0.5 * distance * distance).exp()
            })
            .collect();
        let total: f64 = elution.iter().sum();
        let precursor_charge = lib.precursor_charge(idx).filter(|&charge| charge > 0);
        Ok(CandidatePeak {
            precursor_mz: precursor.mz,
            precursor_charge: precursor_charge
                .ok_or_else(|| format!("precursor {idx} has no charge"))?,
            mobility: precursor.mobility_filter(DEFAULT_MOBILITY_TOLERANCE),
            first_cycle: candidate.cycle_start,
            elution: elution.iter().map(|weight| weight / total).collect(),
            ions: LibraryIons {
                mz: precursor.fragment_mz,
                intensity: precursor.fragment_intensity,
            },
        })
    }
}

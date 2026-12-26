//! Signal deconvolution. Divides fragment signal between the candidates that can explain it, and finds how much of the
//! evidence for a candidate is its own.

mod algorithm;
mod fit;
mod ion_index;
mod signal;
mod split;
#[cfg(test)]
mod split_tests;
#[cfg(test)]
mod tests;

use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;
use rustc_hash::FxHashMap;

use crate::any_dia_data::{with_dia_data, AnyDIAData};
use crate::candidate::{Candidate, CandidateCollection};
use crate::isolation::{IsolatedPrecursor, OWN_WINDOW};
use crate::isotope::{isotope_eligible_fragments, isotope_mz, MONOISOTOPIC, MPLUS1};
use crate::kernel::FWHM_PER_SIGMA;
use crate::precursor::Precursor;
use crate::speclib_flat::ShortIons;
use crate::traits::{DIADataTrait, MobilityFilter, DEFAULT_MOBILITY_TOLERANCE};
use crate::SpecLibFlat;
use algorithm::{own_evidence, CandidatePeak};
use signal::LibraryIons;
use split::{Split, Twins};

/// The description below comes from `src/signal_deconvolution/DOCS.md`. It gives the problem and the model.
#[doc = include_str!("DOCS.md")]
#[pyclass]
pub struct SignalDeconvolution {
    mass_tolerance: f32,
    fwhm_rt: f32,
    fwhm_mobility: Option<f32>,
}

#[pymethods]
impl SignalDeconvolution {
    /// * `mass_tolerance` - the mass tolerance of the search in ppm.
    /// * `fwhm_rt` - the full width at half maximum of the elution peaks in seconds.
    /// * `fwhm_mobility` - the full width at half maximum of the mobility peaks. `None` for data without ion mobility. For
    ///   data with ion mobility, all peptides in a quadrupole window then compete, also those at another mobility.
    #[new]
    #[pyo3(signature = (mass_tolerance, fwhm_rt, fwhm_mobility = None))]
    fn new(mass_tolerance: f32, fwhm_rt: f32, fwhm_mobility: Option<f32>) -> PyResult<Self> {
        let widths = [
            ("mass_tolerance", Some(mass_tolerance)),
            ("fwhm_rt", Some(fwhm_rt)),
            ("fwhm_mobility", fwhm_mobility),
        ];
        for (name, value) in widths {
            let Some(value) = value else { continue };
            if !(value.is_finite() && value > 0.0) {
                return Err(PyValueError::new_err(format!(
                    "{name} must be a positive number, got {value}"
                )));
            }
        }
        Ok(Self {
            mass_tolerance,
            fwhm_rt,
            fwhm_mobility,
        })
    }

    /// Gives for each PSM the share of its evidence that remains next to the candidates of the better PSMs, about 0 to 1.
    ///
    /// `precursor_idx[i]` and `rank[i]` identify the candidate of PSM `i` in `candidates`, and a lower `proba[i]` is
    /// better. `precursor_idx` and then `rank` break a tie, so the order of the PSMs has no effect.
    ///
    /// Raises `ValueError` if the arrays have different lengths, `proba` contains NaN, a PSM is repeated or not in
    /// `candidates`, or its precursor is not in `lib` or has no charge.
    #[allow(clippy::too_many_arguments)]
    fn own_evidence<'py>(
        &self,
        py: Python<'py>,
        dia_data: AnyDIAData<'_>,
        lib: &SpecLibFlat,
        candidates: &CandidateCollection,
        precursor_idx: PyReadonlyArray1<'_, u64>,
        rank: PyReadonlyArray1<'_, u64>,
        proba: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let order = best_first(
            precursor_idx.as_slice()?,
            rank.as_slice()?,
            proba.as_slice()?,
        )
        .map_err(PyValueError::new_err)?;
        let candidates = find_candidates(candidates, &order).map_err(PyValueError::new_err)?;
        let share = with_dia_data!(dia_data, |data| self
            .candidate_peaks(data, lib, &candidates, false)
            .map(|peaks| own_evidence(data, &peaks, self.mass_tolerance, self.fwhm_mobility)))
        .map_err(PyValueError::new_err)?;
        let mut in_order = vec![1.0; order.len()];
        for (&(row, _), share) in order.iter().zip(share) {
            in_order[row] = share;
        }
        Ok(in_order.into_pyarray(py))
    }

    /// Divides the signal of shared ions between the PSMs that can explain it, see `SignalSplit`.
    ///
    /// The arrays have one row per PSM, at most one PSM per precursor. `proba[i]` is the decoy probability of PSM `i`.
    /// Only the PSMs with `is_plausible[i]` claim signal of others.
    ///
    /// Raises `ValueError` as `own_evidence`.
    #[allow(clippy::too_many_arguments)]
    fn split(
        &self,
        dia_data: AnyDIAData<'_>,
        lib: &SpecLibFlat,
        candidates: &CandidateCollection,
        precursor_idx: PyReadonlyArray1<'_, u64>,
        rank: PyReadonlyArray1<'_, u64>,
        proba: PyReadonlyArray1<'_, f64>,
        is_plausible: PyReadonlyArray1<'_, bool>,
    ) -> PyResult<SignalSplit> {
        let (proba, is_plausible) = (proba.as_slice()?, is_plausible.as_slice()?);
        if is_plausible.len() != proba.len() {
            return Err(PyValueError::new_err(
                "is_plausible and proba must have the same length",
            ));
        }
        let psms = best_first(precursor_idx.as_slice()?, rank.as_slice()?, proba)
            .map_err(PyValueError::new_err)?;
        with_dia_data!(dia_data, |data| self.signal_split(
            data,
            lib,
            candidates,
            &psms,
            proba,
            is_plausible
        ))
        .map_err(PyValueError::new_err)
    }
}

/// The signal of the PSMs of a run, with the signal of shared ions divided between them.
///
/// The description below comes from `src/signal_deconvolution/SPLIT.md`.
#[doc = include_str!("SPLIT.md")]
#[pyclass]
pub struct SignalSplit {
    features: Array2<f32>,
    apex: Vec<f32>,
    twins: Vec<Twins>,
}

#[pymethods]
impl SignalSplit {
    /// The names of the columns of `features`.
    #[staticmethod]
    fn feature_names() -> Vec<&'static str> {
        let mut names = vec!["split_logit"];
        names.extend(split::FEATURE_NAMES);
        names
    }

    /// The classifier features, one row per PSM.
    fn features<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f32>> {
        self.features.clone().into_pyarray(py)
    }

    /// Whether each of the PSMs `rows` stays, and whether it can explain signal of other PSMs. `rows` holds rows of
    /// `features`, the best PSM first.
    ///
    /// Of two PSMs with different `sequence` that share most of their ions, both stay only if both have signal on their
    /// other ions. Of the PSMs with the same `form` (sequence, charge and modifications without the sites) at the same
    /// time, the best one stays.
    ///
    /// If the signal does not tell two PSMs apart, neither stays, but one of them is there. Both can thus explain signal
    /// of others, and belong to the PSMs that `SignalDeconvolution.own_evidence` gets.
    #[allow(clippy::type_complexity)]
    fn resolve<'py>(
        &self,
        py: Python<'py>,
        rows: PyReadonlyArray1<'_, u64>,
        sequence: PyReadonlyArray1<'_, u64>,
        form: PyReadonlyArray1<'_, u64>,
    ) -> PyResult<(Bound<'py, PyArray1<bool>>, Bound<'py, PyArray1<bool>>)> {
        let rows: Vec<usize> = rows.as_slice()?.iter().map(|&row| row as usize).collect();
        let (sequence, form) = (sequence.as_slice()?, form.as_slice()?);
        if sequence.len() != rows.len() || form.len() != rows.len() {
            return Err(PyValueError::new_err(
                "rows, sequence and form must have the same length",
            ));
        }
        if rows.iter().any(|&row| row >= self.apex.len()) {
            return Err(PyValueError::new_err("a row is not a row of `features`"));
        }
        let resolved = split::resolve(&self.twins, &self.apex, &rows, sequence, form);
        Ok((
            resolved.stays.into_pyarray(py),
            resolved.explains.into_pyarray(py),
        ))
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

/// The candidate of each of `psms`.
fn find_candidates<'a>(
    candidates: &'a CandidateCollection,
    psms: &[Psm],
) -> Result<Vec<&'a Candidate>, String> {
    let mut candidate_of: FxHashMap<(usize, usize), Option<&Candidate>> =
        psms.iter().map(|&(_, key)| (key, None)).collect();
    if candidate_of.len() < psms.len() {
        return Err("a candidate is given more than once".to_string());
    }
    for candidate in candidates.iter() {
        if let Some(slot) = candidate_of.get_mut(&(candidate.precursor_idx, candidate.rank)) {
            *slot = Some(candidate);
        }
    }
    (psms.iter())
        .map(|(_, key)| {
            candidate_of[key].ok_or_else(|| {
                format!("precursor {} with rank {} is not a candidate", key.0, key.1)
            })
        })
        .collect()
}

impl SignalDeconvolution {
    fn signal_split<T: DIADataTrait + Sync>(
        &self,
        dia_data: &T,
        lib: &SpecLibFlat,
        candidates: &CandidateCollection,
        psms: &[Psm],
        proba: &[f64],
        is_plausible: &[bool],
    ) -> Result<SignalSplit, String> {
        // Neighbours in time compete for the same raw peaks. If they follow each other, these peaks are still in the
        // cache of the processor.
        let mut in_window_order: Vec<_> = (psms.iter().map(|(row, _)| *row))
            .zip(find_candidates(candidates, psms)?)
            .collect();
        in_window_order.par_sort_by_cached_key(|(_, candidate)| {
            let window = lib
                .precursor_mz(candidate.precursor_idx)
                .map(|mz| dia_data.select_observations(mz, MobilityFilter::Any))
                .and_then(|observations| Some(observations.first()?.0));
            (
                window,
                candidate.cycle_start,
                candidate.precursor_idx,
                candidate.rank,
            )
        });
        let (rows, candidates): (Vec<usize>, Vec<&Candidate>) = in_window_order.into_iter().unzip();
        let peaks = self.candidate_peaks(dia_data, lib, &candidates, true)?;
        let is_plausible: Vec<bool> = rows.iter().map(|&row| is_plausible[row]).collect();
        let split = Split::new(
            dia_data,
            peaks,
            &is_plausible,
            self.fwhm_rt,
            self.fwhm_mobility,
            self.mass_tolerance,
        );
        // finite also where the probability is 0 or 1 in f64
        let logit = |p: f64| (p.max(1e-300) / (1.0 - p).max(1e-16)).ln() as f32;
        let split_features: Vec<_> = (0..rows.len())
            .into_par_iter()
            .map(|c| split.features(c))
            .collect();
        let mut twins = split.twins();
        (twins.iter_mut()).for_each(|twins| twins.pair = twins.pair.map(|c| rows[c]));
        let mut features = Array2::zeros((rows.len(), 1 + split::FEATURE_NAMES.len()));
        let mut apex = vec![0.0; rows.len()];
        for ((&row, split_features), time) in rows.iter().zip(split_features).zip(split.into_apex())
        {
            features[[row, 0]] = logit(proba[row]);
            for (k, value) in split_features.into_iter().enumerate() {
                features[[row, k + 1]] = value;
            }
            apex[row] = time;
        }
        Ok(SignalSplit {
            features,
            twins,
            apex,
        })
    }

    /// The m/z and intensity of the M0 and M+1 peaks of the fragments, of the M+1 peaks only the eligible ones. The
    /// intensity is the signal that the quadrupole window of the precursor lets through, see `crate::isolation`. None
    /// if no window isolates the precursor.
    fn isotope_ions<T: DIADataTrait>(
        &self,
        dia_data: &T,
        lib: &SpecLibFlat,
        precursor: &Precursor,
        charge: u8,
        mobility: MobilityFilter,
    ) -> Option<(Vec<f32>, Vec<f32>)> {
        let isolated = IsolatedPrecursor::new(dia_data, precursor.mz, charge, mobility)?;
        let group = lib.elution_group_members(precursor.precursor_idx);
        let eligible = isotope_eligible_fragments(precursor, group, self.mass_tolerance);
        let mut ions: Vec<(f32, f32)> = Vec::with_capacity(2 * eligible.len());
        for (f, &eligible) in eligible.iter().enumerate() {
            let (mz, charge) = (precursor.fragment_mz[f], precursor.fragment_charge[f]);
            for isotope in [MONOISOTOPIC, MPLUS1] {
                let expected = isolated.expected(OWN_WINDOW, mz, charge, isotope) as f32;
                if isotope == MONOISOTOPIC || (eligible && expected > 0.0) {
                    let intensity = precursor.fragment_intensity[f] * expected;
                    ions.push((isotope_mz(mz, charge, isotope), intensity));
                }
            }
        }
        ions.sort_by(|a, b| a.0.total_cmp(&b.0));
        Some(ions.into_iter().unzip())
    }

    /// The peaks of `candidates`. With `with_mplus1`, their ions are `isotope_ions`.
    fn candidate_peaks<T: DIADataTrait + Sync>(
        &self,
        dia_data: &T,
        lib: &SpecLibFlat,
        candidates: &[&Candidate],
        with_mplus1: bool,
    ) -> Result<Vec<CandidatePeak>, String> {
        candidates
            .par_iter()
            .map(|candidate| self.candidate_peak(dia_data, lib, candidate, with_mplus1))
            .collect()
    }

    fn candidate_peak<T: DIADataTrait>(
        &self,
        dia_data: &T,
        lib: &SpecLibFlat,
        candidate: &Candidate,
        with_mplus1: bool,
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
        let precursor_charge = lib
            .precursor_charge(idx)
            .filter(|&charge| charge > 0)
            .ok_or_else(|| format!("precursor {idx} has no charge"))?;
        let search = precursor.mobility_filter(DEFAULT_MOBILITY_TOLERANCE);
        let mobility =
            candidate.centred_mobility_filter(dia_data, &precursor, search, self.mass_tolerance);
        let isotope_ions = with_mplus1
            .then(|| self.isotope_ions(dia_data, lib, &precursor, precursor_charge, mobility))
            .flatten();
        let (mz, intensity) =
            isotope_ions.unwrap_or((precursor.fragment_mz, precursor.fragment_intensity));
        Ok(CandidatePeak {
            precursor_mz: precursor.mz,
            precursor_charge,
            mobility,
            first_cycle: candidate.cycle_start,
            apex_cycle: candidate.cycle_center,
            elution: elution.iter().map(|weight| weight / total).collect(),
            ions: LibraryIons::new(mz, intensity, dia_data.mz_index(), self.mass_tolerance),
        })
    }
}

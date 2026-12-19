//! Fragment competition. Only one candidate can own a fragment signal. This module removes a
//! candidate if a better candidate near it in retention time claims the same ions.
//!
//! Python does only the dataframe work: it makes the candidate hashes and finds the fragment
//! indexes. All calculations occur here.

mod algorithm;
#[cfg(test)]
mod tests;

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::dia_data::DIAData;

/// Arrays in, mask out.
///
/// The description below comes from `src/fragment_competition/DOCS.md`. It gives the problem,
/// the input and output arrays, and the algorithm.
#[doc = include_str!("DOCS.md")]
#[pyclass]
pub struct FragmentCompetition {
    rt_tol_seconds: f32,
    rt_tol_cycles: f32,
    mass_tol_ppm: f32,
}

#[pymethods]
impl FragmentCompetition {
    /// * `rt_tol_seconds` - two candidates compete if their retention times are closer than
    ///   this value, or than `rt_tol_cycles` DIA cycles if that is longer.
    /// * `rt_tol_cycles` - the RT tolerance in DIA cycles. One elution peak spans a few cycles,
    ///   so on a slow cycle two candidates one cycle apart can share the same signal.
    /// * `mass_tol_ppm` - two fragments are the same ion if their m/z are closer than this
    ///   value.
    #[new]
    fn new(rt_tol_seconds: f32, rt_tol_cycles: f32, mass_tol_ppm: f32) -> Self {
        Self {
            rt_tol_seconds,
            rt_tol_cycles,
            mass_tol_ppm,
        }
    }

    /// Gives a `valid` mask in the candidate order of the caller.
    ///
    /// Two candidates compete if an isolation window of `dia_data` holds both, from the
    /// monoisotopic peak to the second isotope, and the lower `proba` wins. The candidate order
    /// has no effect, so the caller does not sort the arrays. The cycle time of `dia_data` sets
    /// the RT tolerance in cycles.
    ///
    /// `fragment_mz` holds the ions of all candidates. `frag_start_idx` and `frag_stop_idx`
    /// give the range of each candidate.
    ///
    /// This method borrows the arrays and does not copy them. The arrays must therefore be
    /// C-contiguous.
    ///
    /// Raises `ValueError` if the array lengths do not agree, if a fragment range is outside
    /// `fragment_mz`, if a float input contains NaN, or if a charge is 0. Raises `TypeError` if
    /// an array is not contiguous.
    #[allow(clippy::too_many_arguments)]
    fn compete<'py>(
        &self,
        py: Python<'py>,
        precursor_mz: PyReadonlyArray1<'_, f32>,
        precursor_charge: PyReadonlyArray1<'_, u8>,
        precursor_idx: PyReadonlyArray1<'_, i64>,
        proba: PyReadonlyArray1<'_, f64>,
        rt_observed: PyReadonlyArray1<'_, f32>,
        frag_start_idx: PyReadonlyArray1<'_, i64>,
        frag_stop_idx: PyReadonlyArray1<'_, i64>,
        fragment_mz: PyReadonlyArray1<'_, f32>,
        dia_data: PyRef<'_, DIAData>,
    ) -> PyResult<Bound<'py, PyArray1<bool>>> {
        let windows: Vec<[f32; 2]> = dia_data
            .quadrupole_observations
            .iter()
            .map(|observation| observation.isolation_window)
            // an MS1 scan has no isolation window, its limits are NaN or empty
            .filter(|[lower, upper]| lower < upper)
            .collect();
        let rt_tol_seconds = algorithm::rt_tolerance(
            self.rt_tol_seconds,
            self.rt_tol_cycles,
            dia_data.rt_index.delta_t(),
        );
        let valid = algorithm::compete_for_fragments(
            precursor_mz.as_slice()?,
            precursor_charge.as_slice()?,
            precursor_idx.as_slice()?,
            proba.as_slice()?,
            rt_observed.as_slice()?,
            frag_start_idx.as_slice()?,
            frag_stop_idx.as_slice()?,
            fragment_mz.as_slice()?,
            &windows,
            rt_tol_seconds,
            self.mass_tol_ppm,
        )
        .map_err(PyValueError::new_err)?;
        Ok(valid.into_pyarray(py))
    }
}

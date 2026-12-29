//! Calibration: LOESS-based per-run calibration of m/z, RT and mobility.
//!
//! The numeric algorithm (LOESS fit/predict, deviation transform, metrics) lives
//! here in Rust. Python keeps only a thin array-passing manager and the plotting
//! code. The set of estimators and their configuration is hardcoded (see
//! [`EstimatorKind`]); Python selects one by its string identifier.

pub mod estimator;
pub mod loess;
mod sequence;

#[cfg(test)]
mod sequence_tests;
#[cfg(test)]
mod tests;

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::calibration::estimator::CalibrationEstimator as CalibrationEstimatorInner;
use crate::utils::require_c_contiguous;

/// The `(observed, calibrated, residual)` deviation arrays handed back to Python.
type DeviationArrays<'py> = (
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<f32>>,
);

/// The sequences of a matrix with one row per peptide: its ASCII letters, padded with zeros
pub fn read_sequences<'a>(matrix: &'a PyReadonlyArray2<'_, u8>) -> PyResult<Vec<&'a [u8]>> {
    require_c_contiguous(&**matrix, "sequences")?;
    let rows = matrix.as_slice()?.chunks_exact(matrix.shape()[1].max(1));
    let length = |row: &[u8]| row.iter().position(|&letter| letter == 0);
    Ok(rows
        .map(|row| &row[..length(row).unwrap_or(row.len())])
        .collect())
}

/// Python-facing calibration estimator (thin arrays-in / arrays-out interface).
///
/// The optional `sequences` hold one row per value: the ASCII letters of the peptide sequence, padded with zeros. An
/// estimator that is fitted with them also corrects the deviation that depends on the sequence. The description below
/// comes from `src/calibration/SEQUENCE.md`.
#[doc = include_str!("SEQUENCE.md")]
#[pyclass]
pub struct CalibrationEstimator {
    inner: CalibrationEstimatorInner,
}

impl CalibrationEstimator {
    /// Predicts calibrated values from `input`, for use from Rust.
    ///
    /// Returns `Err` if the estimator is not fitted or misses the sequences that it was fitted with.
    pub fn predict_values(
        &self,
        input: &[f32],
        sequences: Option<&[&[u8]]>,
    ) -> Result<Vec<f32>, String> {
        self.inner.predict(input, sequences)
    }

    /// Returns an estimator fitted on `input` and `target`, for tests.
    #[cfg(test)]
    pub(crate) fn fitted(n_kernels: usize, input: &[f32], target: &[f32]) -> Self {
        let mut inner = CalibrationEstimatorInner::new(n_kernels, None);
        inner.fit(input, target, None).unwrap();
        Self { inner }
    }
}

#[pymethods]
impl CalibrationEstimator {
    /// Create an estimator.
    ///
    /// * `n_kernels` — number of LOESS kernels.
    /// * `transform_deviation` — deviation transform factor (e.g. `1e6` for ppm),
    ///   or `None` for absolute deviations.
    #[new]
    #[pyo3(signature = (n_kernels, transform_deviation=None))]
    fn new(n_kernels: usize, transform_deviation: Option<f32>) -> Self {
        Self {
            inner: CalibrationEstimatorInner::new(n_kernels, transform_deviation),
        }
    }

    #[getter]
    fn is_fitted(&self) -> bool {
        self.inner.is_fitted()
    }

    /// Whether the last fit corrects the deviation that depends on the sequence. `predict`, `deviation` and `ci` then
    /// need the sequences.
    #[getter]
    fn corrects_sequences(&self) -> bool {
        self.inner.corrects_sequences()
    }

    /// Deviation transform factor (`1e6` for ppm) or `None` for absolute.
    #[getter]
    fn transform_deviation(&self) -> Option<f32> {
        self.inner.transform_deviation()
    }

    /// Fit on `input` (uncalibrated property) and `target` (observed property).
    /// Raises `ValueError` on degenerate input and leaves the estimator unfitted.
    #[pyo3(signature = (input, target, sequences=None))]
    fn fit(
        &mut self,
        input: Vec<f32>,
        target: Vec<f32>,
        sequences: Option<PyReadonlyArray2<'_, u8>>,
    ) -> PyResult<()> {
        let sequences = sequences.as_ref().map(read_sequences).transpose()?;
        self.inner
            .fit(&input, &target, sequences.as_deref())
            .map_err(PyValueError::new_err)
    }

    /// Predict calibrated values from `input`.
    ///
    /// Raises `ValueError` if the estimator is not fitted.
    #[pyo3(signature = (input, sequences=None))]
    fn predict<'py>(
        &self,
        py: Python<'py>,
        input: Vec<f32>,
        sequences: Option<PyReadonlyArray2<'py, u8>>,
    ) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let sequences = sequences.as_ref().map(read_sequences).transpose()?;
        let predicted = self
            .inner
            .predict(&input, sequences.as_deref())
            .map_err(PyValueError::new_err)?;
        Ok(predicted.into_pyarray(py))
    }

    /// Return `(observed, calibrated, residual)` deviation arrays for plotting.
    ///
    /// Raises `ValueError` if the estimator is not fitted or the lengths differ.
    #[pyo3(signature = (input, target, sequences=None))]
    fn deviation<'py>(
        &self,
        py: Python<'py>,
        input: Vec<f32>,
        target: Vec<f32>,
        sequences: Option<PyReadonlyArray2<'py, u8>>,
    ) -> PyResult<DeviationArrays<'py>> {
        let sequences = sequences.as_ref().map(read_sequences).transpose()?;
        let dev = self
            .inner
            .deviation(&input, &target, sequences.as_deref())
            .map_err(PyValueError::new_err)?;
        Ok((
            dev.observed.into_pyarray(py),
            dev.calibrated.into_pyarray(py),
            dev.residual.into_pyarray(py),
        ))
    }

    /// `(median_bias, median_variance)` if fitted, else `None`.
    fn metrics(&self) -> Option<(f32, f32)> {
        self.inner.metrics()
    }

    /// Residual deviation at the given confidence interval (e.g. `0.95`), `None` if
    /// the estimator is not fitted.
    ///
    /// Raises `ValueError` for a `ci` outside `[0, 1]` or mismatched lengths.
    #[pyo3(signature = (input, target, ci, sequences=None))]
    fn ci(
        &self,
        input: Vec<f32>,
        target: Vec<f32>,
        ci: f32,
        sequences: Option<PyReadonlyArray2<'_, u8>>,
    ) -> PyResult<Option<f32>> {
        let sequences = sequences.as_ref().map(read_sequences).transpose()?;
        self.inner
            .ci(&input, &target, ci, sequences.as_deref())
            .map_err(PyValueError::new_err)
    }
}

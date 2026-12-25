mod algorithm;
mod dropout;
mod ms1;
mod noise;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_censored;
#[cfg(test)]
mod tests_ms1;

use crate::peak_group_quantification::Ms1Quantity;
use crate::peak_group_scoring::feature_block::FeatureBlock;
use crate::utils::require_c_contiguous;
use algorithm::{fit, validate_correlation, validate_shapes, FitConfig};
use numpy::ndarray::Array2;
use numpy::{
    IntoPyArray, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyDictMethods};

/// gamma of the quality weights, which come with the fragment censoring correction.
const QUALITY_EXPONENT: f64 = 1.5;

#[doc = include_str!("DOCS.md")]
#[pyclass]
pub struct VarModelQuantification;

#[pymethods]
impl VarModelQuantification {
    /// The fit runs with fixed settings; its loss scale and offset shrinkage are derived from
    /// the data.
    #[new]
    fn new() -> Self {
        Self
    }

    /// The names of the MS1 values of a precursor that `fit` takes, in their order. The quantification gives them.
    #[staticmethod]
    fn ms1_columns() -> Vec<&'static str> {
        Ms1Quantity::NAMES.to_vec()
    }

    /// Gives a dict with the `(n_runs, n_precursors)` log2 `quantity` matrix and the scalars
    /// `residual_scale`, `loss_scale` and `offset_shrinkage` of the fit; with
    /// `fragment_censoring_correction` also the per-run dropout curves `detection_limit`,
    /// `dropout_width` and `dropout_plateau` (NaN for a run without missing fragments).
    ///
    /// `correlation` has the shape of `intensity` and values in [0, 1]; it is required with, and
    /// only used by, `fragment_censoring_correction`.
    ///
    /// `ms1` has the shape `(n_runs, n_precursors, 6)` with the values of `ms1_columns`. An intensity of 0 marks a
    /// missing value.
    ///
    /// This method borrows the arrays and does not copy them. The arrays must therefore be
    /// C-contiguous.
    ///
    /// Raises `ValueError` if the shapes disagree, a precursor index is out of range or an
    /// option is invalid, and `TypeError` if an array is not C-contiguous.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        intensity,
        intensity_library,
        precursor,
        n_precursors,
        correlation=None,
        *,
        fragment_censoring_correction=false,
        ms1=None,
    ))]
    fn fit(
        &self,
        py: Python<'_>,
        intensity: PyReadonlyArray2<'_, f32>,
        intensity_library: PyReadonlyArray1<'_, f32>,
        precursor: PyReadonlyArray1<'_, usize>,
        n_precursors: usize,
        correlation: Option<PyReadonlyArray2<'_, f32>>,
        fragment_censoring_correction: bool,
        ms1: Option<PyReadonlyArray3<'_, f32>>,
    ) -> PyResult<Py<PyAny>> {
        let shape = intensity.shape();
        let n_runs = shape[0];
        let precursor = precursor.as_slice()?;
        validate_shapes(
            (shape[0], shape[1]),
            intensity_library.len(),
            precursor,
            n_precursors,
        )
        .map_err(PyValueError::new_err)?;
        if fragment_censoring_correction && correlation.is_none() {
            return Err(PyValueError::new_err(
                "correlation is required with fragment_censoring_correction",
            ));
        }
        if let Some(correlation) = &correlation {
            if correlation.shape() != shape {
                return Err(PyValueError::new_err(format!(
                    "correlation has shape {:?}, intensity {:?}",
                    correlation.shape(),
                    shape
                )));
            }
            require_c_contiguous(&**correlation, "correlation")?;
        }
        require_c_contiguous(&*intensity, "intensity")?;
        let intensity = intensity.as_slice()?;
        let intensity_library = intensity_library.as_slice()?;
        let correlation = match &correlation {
            Some(correlation) => correlation.as_slice()?,
            None => &[],
        };
        validate_correlation(correlation).map_err(PyValueError::new_err)?;
        if let Some(ms1) = &ms1 {
            if ms1.shape() != [n_runs, n_precursors, ms1::N_VALUES] {
                return Err(PyValueError::new_err(format!(
                    "ms1 has shape {:?}, expected {:?}",
                    ms1.shape(),
                    [n_runs, n_precursors, ms1::N_VALUES]
                )));
            }
            require_c_contiguous(&**ms1, "ms1")?;
        }
        let ms1 = ms1.as_ref().map(|ms1| ms1.as_slice()).transpose()?;
        let result = fit(
            intensity,
            intensity_library,
            precursor,
            correlation,
            ms1,
            n_runs,
            n_precursors,
            &FitConfig {
                fragment_censoring_correction,
                quality_exponent: if fragment_censoring_correction {
                    QUALITY_EXPONENT
                } else {
                    0.0
                },
                ..FitConfig::DEFAULT
            },
        );

        let quantity = Array2::from_shape_vec((n_runs, n_precursors), result.quantity)
            .map_err(|error| PyValueError::new_err(error.to_string()))?
            .into_pyarray(py);
        let dict = PyDict::new(py);
        dict.set_item("quantity", quantity)?;
        dict.set_item("residual_scale", result.parameters.sigma)?;
        dict.set_item("loss_scale", result.parameters.tau)?;
        dict.set_item("offset_shrinkage", result.parameters.lambda)?;
        if let Some(dropout) = result.dropout {
            let per_run = |value: fn(&dropout::Curve) -> f64| -> Vec<f64> {
                dropout
                    .curves
                    .iter()
                    .map(|curve| curve.as_ref().map_or(f64::NAN, value))
                    .collect()
            };
            dict.set_item("detection_limit", per_run(|c| c.limit).into_pyarray(py))?;
            dict.set_item("dropout_width", per_run(|c| c.width).into_pyarray(py))?;
            dict.set_item("dropout_plateau", per_run(|c| c.plateau).into_pyarray(py))?;
        }
        Ok(dict.into())
    }
}

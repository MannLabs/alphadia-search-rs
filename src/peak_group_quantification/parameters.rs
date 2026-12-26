use crate::traits::{check_mobility_tolerance, DEFAULT_MOBILITY_TOLERANCE};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

#[pyclass(from_py_object)]
#[derive(Clone)]
pub struct QuantificationParameters {
    /// Mass tolerance in ppm for fragment matching
    #[pyo3(get, set)]
    pub tolerance_ppm: f32,

    /// Maximum ion mobility (1/K0) deviation, ignored for data without mobility
    #[pyo3(get)]
    pub mobility_tolerance: f32,

    /// Maximum number of fragments to use for quantification per precursor
    #[pyo3(get, set)]
    pub top_k_fragments: usize,

    /// Whether each isotope-eligible fragment gets an extra row for its M+1 peak
    #[pyo3(get, set)]
    pub fragment_isotopes: bool,

    /// Full width at half maximum of the elution peaks in seconds. If given, the signal of fragment rows that several
    /// of the candidates can explain is divided between them. None quantifies each candidate on its own.
    #[pyo3(get, set)]
    pub split_fwhm_rt: Option<f32>,

    /// Full width at half maximum of the mobility peaks, for `split_fwhm_rt`: only candidates at the same mobility share
    /// signal. None for data without ion mobility.
    #[pyo3(get, set)]
    pub split_fwhm_mobility: Option<f32>,
}

#[pymethods]
impl QuantificationParameters {
    #[new]
    pub fn new() -> Self {
        Self {
            // maximum mass error expected for fragment matching in part per million (ppm). depends on mass detector will usually be between 3 and 20ppm.
            tolerance_ppm: 7.0,
            mobility_tolerance: DEFAULT_MOBILITY_TOLERANCE,
            // maximum number of fragments to use for quantification per precursor. depends on the number of fragments in the precursor.
            // very large number to capture them all by default
            top_k_fragments: 10000,
            fragment_isotopes: true,
            split_fwhm_rt: None,
            split_fwhm_mobility: None,
        }
    }

    pub fn update(&mut self, config: &Bound<'_, PyDict>) -> PyResult<()> {
        if let Some(value) = config.get_item("tolerance_ppm")? {
            self.tolerance_ppm = value.extract::<f32>()?;
        }
        if let Some(value) = config.get_item("mobility_tolerance")? {
            self.mobility_tolerance =
                check_mobility_tolerance(value.extract::<f32>()?).map_err(PyValueError::new_err)?;
        }
        if let Some(value) = config.get_item("top_k_fragments")? {
            self.top_k_fragments = value.extract::<usize>()?;
        }
        if let Some(value) = config.get_item("fragment_isotopes")? {
            self.fragment_isotopes = value.extract::<bool>()?;
        }
        if let Some(value) = config.get_item("split_fwhm_rt")? {
            self.split_fwhm_rt = value.extract::<Option<f32>>()?;
        }
        if let Some(value) = config.get_item("split_fwhm_mobility")? {
            self.split_fwhm_mobility = value.extract::<Option<f32>>()?;
        }
        Ok(())
    }
}

impl Default for QuantificationParameters {
    fn default() -> Self {
        Self::new()
    }
}

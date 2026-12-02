use numpy::ndarray::{Array1, Array4};
use numpy::{PyArray1, PyArray4, PyReadonlyArray1, PyReadonlyArray4};
use pyo3::exceptions::PyValueError;
use pyo3::{prelude::*, Bound};
mod alpha_raw_view;
use crate::dia_data_builder::DIADataBuilder;
use crate::mz_index::MZIndex;
use crate::quadrupole_observation::QuadrupoleObservation;
use crate::rt_index::RTIndex;
use crate::window_groups::WindowGroups;
pub use alpha_raw_view::AlphaRawView;

/// DIAData structure using optimized memory layout for peptide-centric querying.
///
/// The walkthrough below — terminology, the spectrum-centric to m/z-centric transformation and a
/// traced example — is maintained in `src/dia_data/DOCS.md` and included from there.
#[doc = include_str!("DOCS.md")]
#[pyclass]
pub struct DIAData {
    pub rt_index: RTIndex,
    pub quadrupole_observations: Vec<QuadrupoleObservation>,
    pub rt_values: Array1<f32>,
    pub cycle: Array4<f32>,
    /// window group of every precursor m/z, from the isolation windows of the quadrupole observations
    pub window_groups: WindowGroups,
}

/// The delta scan index and the cycle index of each of `n_spectra` spectra: the spectra repeat a cycle of
/// `cycle_len` spectra from the first spectrum on. The last cycle may be incomplete.
fn spectrum_indices(n_spectra: usize, cycle_len: usize) -> (Array1<i64>, Array1<i64>) {
    let delta_scan_idx = (0..n_spectra).map(|i| (i % cycle_len) as i64).collect();
    let cycle_idx = (0..n_spectra).map(|i| (i / cycle_len) as i64).collect();
    (delta_scan_idx, cycle_idx)
}

impl Default for DIAData {
    fn default() -> Self {
        Self::new()
    }
}

#[pymethods]
impl DIAData {
    #[new]
    pub fn new() -> Self {
        Self {
            rt_index: RTIndex::new(),
            quadrupole_observations: Vec::new(),
            rt_values: Array1::zeros((0,)),
            cycle: Array4::zeros((0, 0, 0, 0)),
            window_groups: WindowGroups::new(&[]),
        }
    }

    /// Builds the DIA data of a raw file from its spectra and peaks.
    ///
    /// The spectra must repeat the DIA cycle `cycle` from the first spectrum on. `cycle` has the shape
    /// `(1, cycle_len, n_scans, 2)` and gives the isolation window of each spectrum in the cycle.
    #[staticmethod]
    pub fn from_arrays<'py>(
        isolation_lower_mz: PyReadonlyArray1<'py, f32>,
        isolation_upper_mz: PyReadonlyArray1<'py, f32>,
        spectrum_peak_start_idx: PyReadonlyArray1<'py, i64>,
        spectrum_peak_stop_idx: PyReadonlyArray1<'py, i64>,
        spectrum_rt: PyReadonlyArray1<'py, f32>,
        peak_mz: PyReadonlyArray1<'py, f32>,
        peak_intensity: PyReadonlyArray1<'py, f32>,
        cycle: PyReadonlyArray4<'py, f32>,
    ) -> PyResult<Self> {
        let n_spectra = spectrum_rt.len()?;
        if n_spectra == 0 {
            return Err(PyValueError::new_err(
                "the DIA data must have at least one spectrum",
            ));
        }
        for (name, len) in [
            ("isolation_lower_mz", isolation_lower_mz.len()?),
            ("isolation_upper_mz", isolation_upper_mz.len()?),
            ("spectrum_peak_start_idx", spectrum_peak_start_idx.len()?),
            ("spectrum_peak_stop_idx", spectrum_peak_stop_idx.len()?),
        ] {
            if len != n_spectra {
                return Err(PyValueError::new_err(format!(
                    "{name} has {len} entries, spectrum_rt has {n_spectra}"
                )));
            }
        }
        if peak_mz.len()? != peak_intensity.len()? {
            return Err(PyValueError::new_err(
                "peak_mz and peak_intensity must have the same length",
            ));
        }
        let cycle_len = cycle.as_array().shape()[1];
        if cycle_len == 0 {
            return Err(PyValueError::new_err(
                "the DIA cycle must have at least one spectrum",
            ));
        }
        let (spectrum_delta_scan_idx, spectrum_cycle_idx) = spectrum_indices(n_spectra, cycle_len);

        let alpha_raw_view = AlphaRawView::new(
            spectrum_delta_scan_idx.view(),
            isolation_lower_mz.as_array(),
            isolation_upper_mz.as_array(),
            spectrum_peak_start_idx.as_array(),
            spectrum_peak_stop_idx.as_array(),
            spectrum_cycle_idx.view(),
            spectrum_rt.as_array(),
            peak_mz.as_array(),
            peak_intensity.as_array(),
            cycle.as_array(),
        );

        Ok(DIADataBuilder::from_alpha_raw(&alpha_raw_view))
    }

    /// Number of spectra in a DIA cycle.
    #[getter]
    pub fn cycle_len(&self) -> usize {
        self.cycle.shape()[1]
    }

    /// RT of the first and of the last spectrum, in seconds.
    #[getter]
    pub fn rt_range(&self) -> PyResult<(f32, f32)> {
        match (self.rt_values.first(), self.rt_values.last()) {
            (Some(&first), Some(&last)) => Ok((first, last)),
            _ => Err(PyValueError::new_err("the DIA data has no spectra")),
        }
    }

    /// Lowest and highest limit of the isolation windows of the DIA cycle.
    #[getter]
    pub fn mz_range(&self) -> PyResult<(f32, f32)> {
        self.cycle
            .iter()
            .copied()
            .filter(|&mz| mz > 0.0)
            .fold(None, |range: Option<(f32, f32)>, mz| {
                Some(range.map_or((mz, mz), |(lower, upper)| (lower.min(mz), upper.max(mz))))
            })
            .ok_or_else(|| PyValueError::new_err("the DIA cycle has no isolation window"))
    }

    #[getter]
    pub fn num_observations(&self) -> usize {
        self.quadrupole_observations.len()
    }

    pub fn get_valid_observations(&self, precursor_mz: f32) -> Vec<usize> {
        let mut valid_observations = Vec::new();
        for (i, obs) in self.quadrupole_observations.iter().enumerate() {
            if obs.isolation_window[0] <= precursor_mz && obs.isolation_window[1] > precursor_mz {
                valid_observations.push(i);
            }
        }
        valid_observations
    }

    /// Returns the memory footprint of the optimized DIAData structure in bytes.
    pub fn memory_footprint_bytes(&self) -> usize {
        let mut total_size = 0;

        // Size of RTIndex (MZIndex is global and not owned by this struct)
        total_size += self.rt_index.rt.len() * std::mem::size_of::<f32>();

        // Size of quadrupole_observations Vec overhead
        total_size += std::mem::size_of::<Vec<QuadrupoleObservation>>();

        // Size of each optimized QuadrupoleObservation
        for obs in &self.quadrupole_observations {
            total_size += obs.memory_footprint_bytes();
        }

        total_size
    }

    /// Returns the memory footprint in megabytes for easier reading.
    pub fn memory_footprint_mb(&self) -> f64 {
        self.memory_footprint_bytes() as f64 / (1024.0 * 1024.0)
    }

    #[getter]
    pub fn has_mobility(&self) -> bool {
        false
    }

    #[getter]
    pub fn has_ms1(&self) -> bool {
        false
    }

    #[getter]
    pub fn mobility_values(&self) -> Vec<f32> {
        vec![1e-6, 0.0]
    }

    #[getter]
    pub fn rt_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        PyArray1::from_array(py, &self.rt_values)
    }

    #[getter]
    pub fn cycle<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray4<f32>> {
        PyArray4::from_array(py, &self.cycle)
    }
}

// Implement the DIADataTrait for DIAData
impl crate::traits::DIADataTrait for DIAData {
    type QuadrupoleObservation = crate::quadrupole_observation::QuadrupoleObservation;

    fn get_valid_observations(&self, precursor_mz: f32) -> Vec<usize> {
        self.get_valid_observations(precursor_mz)
    }

    fn mz_index(&self) -> &crate::mz_index::MZIndex {
        MZIndex::global()
    }

    fn rt_index(&self) -> &crate::rt_index::RTIndex {
        &self.rt_index
    }

    fn quadrupole_observations(&self) -> &[Self::QuadrupoleObservation] {
        &self.quadrupole_observations
    }

    fn memory_footprint_bytes(&self) -> usize {
        self.memory_footprint_bytes()
    }
}

#[cfg(test)]
mod tests;

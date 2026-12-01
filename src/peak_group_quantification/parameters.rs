use pyo3::prelude::*;
use pyo3::types::PyDict;

#[pyclass(from_py_object)]
#[derive(Clone)]
pub struct QuantificationParameters {
    /// Mass tolerance in ppm for fragment matching
    #[pyo3(get, set)]
    pub tolerance_ppm: f32,

    /// Maximum number of fragments to use for quantification per precursor
    #[pyo3(get, set)]
    pub top_k_fragments: usize,

    /// Subtract the off-peak level of every fragment trace: the fragment intensity is the sum over
    /// `cycle_center +- quant_half_cycles` minus the number of cycles summed times the median of the cycles
    /// `background_inner_cycles ..= background_outer_cycles` away from the center (both sides). Without it the
    /// intensity is the plain sum over the candidate's cycles.
    #[pyo3(get, set)]
    pub background_subtraction: bool,

    /// Half width in cycles of the range that is summed when the background is subtracted
    #[pyo3(get, set)]
    pub quant_half_cycles: usize,

    /// First cycle away from the center that counts as off-peak
    #[pyo3(get, set)]
    pub background_inner_cycles: usize,

    /// Last cycle away from the center that counts as off-peak
    #[pyo3(get, set)]
    pub background_outer_cycles: usize,

    /// Mass tolerance in ppm of the trace the fragment INTENSITY is taken from when the background is subtracted.
    /// 0 = `tolerance_ppm`. The observed m/z, the mass error and the correlation keep `tolerance_ppm`. A window
    /// narrower than the peak makes the share of a peak that is collected depend on its intensity (ZenoTOF 8600,
    /// ZT Scan, 16 ppm wide peaks: slope of mixed-species ratios 1.15 at +-8 ppm, 1.04 at +-24 ppm).
    #[pyo3(get, set)]
    pub intensity_tolerance_ppm: f32,
}

#[pymethods]
impl QuantificationParameters {
    #[new]
    pub fn new() -> Self {
        Self {
            // maximum mass error expected for fragment matching in part per million (ppm). depends on mass detector will usually be between 3 and 20ppm.
            tolerance_ppm: 7.0,
            // maximum number of fragments to use for quantification per precursor. depends on the number of fragments in the precursor.
            // very large number to capture them all by default
            top_k_fragments: 10000,
            // signal under a fragment that does not elute with the peptide compresses ratios; measured on mixed-species
            // runs of a ZenoTOF 8600 (DIA and ZT Scan), the median of the cycles 5 to 20 from the apex removes it
            background_subtraction: true,
            quant_half_cycles: 2,
            background_inner_cycles: 5,
            background_outer_cycles: 20,
            intensity_tolerance_ppm: 0.0,
        }
    }

    pub fn update(&mut self, config: &Bound<'_, PyDict>) -> PyResult<()> {
        if let Some(value) = config.get_item("tolerance_ppm")? {
            self.tolerance_ppm = value.extract::<f32>()?;
        }
        if let Some(value) = config.get_item("top_k_fragments")? {
            self.top_k_fragments = value.extract::<usize>()?;
        }
        if let Some(value) = config.get_item("background_subtraction")? {
            self.background_subtraction = value.extract::<bool>()?;
        }
        if let Some(value) = config.get_item("quant_half_cycles")? {
            self.quant_half_cycles = value.extract::<usize>()?;
        }
        if let Some(value) = config.get_item("background_inner_cycles")? {
            self.background_inner_cycles = value.extract::<usize>()?;
        }
        if let Some(value) = config.get_item("background_outer_cycles")? {
            self.background_outer_cycles = value.extract::<usize>()?;
        }
        if let Some(value) = config.get_item("intensity_tolerance_ppm")? {
            self.intensity_tolerance_ppm = value.extract::<f32>()?;
        }
        Ok(())
    }
}

impl Default for QuantificationParameters {
    fn default() -> Self {
        Self::new()
    }
}

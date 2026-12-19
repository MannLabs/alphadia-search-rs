use pyo3::prelude::*;

use crate::any_dia_data::AnyDIAData;
use crate::candidate::CandidateCollection;
use crate::peak_group_scoring::features::CandidateFeatureCollection;
use crate::SpecLibFlat;

mod algorithm;
pub mod apex_coincidence;
pub mod core;
pub mod cross_candidate;
pub mod detection;
pub mod feature_block;
pub mod feature_set;
pub mod features;
pub mod fragment_isotope;
pub mod ion_coverage;
pub mod library_agreement;
pub mod mass_evidence;
pub mod ms1;
pub mod observation;
pub mod parameters;
pub mod scan_context;
#[cfg(test)]
pub(crate) mod tests;
pub mod trace_export;
pub mod utils;
pub mod window_share;
pub use feature_set::FeatureSet;
pub use parameters::ScoringParameters;

#[pyclass]
pub struct PeakGroupScoring {
    params: ScoringParameters,
}

#[pymethods]
impl PeakGroupScoring {
    #[new]
    pub fn new(params: ScoringParameters) -> Self {
        Self { params }
    }

    pub fn score(
        &self,
        dia_data: AnyDIAData<'_>,
        lib: &SpecLibFlat,
        candidates: &CandidateCollection,
    ) -> CandidateFeatureCollection {
        match dia_data {
            AnyDIAData::Dia(ref data) => algorithm::score(&self.params, data, lib, candidates),
            AnyDIAData::Tims(ref data) => algorithm::score_generic(
                &self.params,
                &**data,
                lib,
                candidates,
                &algorithm::RunInputs::for_tims(data, &self.params),
            ),
        }
    }

    /// Research export: the fragment XICs and mass errors of `candidates` around their apex, see `trace_export`.
    pub fn export_fragment_traces(
        &self,
        py: Python,
        dia_data: AnyDIAData<'_>,
        lib: &SpecLibFlat,
        candidates: &CandidateCollection,
        half_width: usize,
        wide_half_width: usize,
        wide_tolerance: f32,
    ) -> PyResult<Py<PyAny>> {
        let window = trace_export::TraceExportWindow {
            half_width,
            wide_half_width,
            wide_tolerance,
        };
        match dia_data {
            AnyDIAData::Dia(ref data) => trace_export::export_fragment_traces(
                py,
                &self.params,
                &**data,
                lib,
                candidates,
                &window,
            ),
            AnyDIAData::Tims(ref data) => trace_export::export_fragment_traces(
                py,
                &self.params,
                &**data,
                lib,
                candidates,
                &window,
            ),
        }
    }
}

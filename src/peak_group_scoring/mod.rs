use pyo3::prelude::*;

use crate::candidate::CandidateCollection;
use crate::dia_data::DIAData;
use crate::peak_group_scoring::feature_block::FeatureBlock;
use crate::peak_group_scoring::feature_set::FeatureBlockId;
use crate::peak_group_scoring::features::{CandidateFeatureCollection, FeatureColumns};
use crate::peak_group_scoring::ms1::Ms1ApexFeatures;
use crate::peak_group_scoring::window_share::cycle_intensity_sums;
use crate::traits::DIADataTrait;
use crate::window_groups::WindowGroups;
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
pub mod ms1;
pub mod observation;
pub mod parameters;
pub mod scan_context;
#[cfg(test)]
pub(crate) mod tests;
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
        dia_data: &DIAData,
        lib: &SpecLibFlat,
        candidates: &CandidateCollection,
    ) -> CandidateFeatureCollection {
        // whole-run input of the window-share block: MS2 intensity per quadrupole observation and cycle, and the
        // window group of every precursor m/z
        let (cycle_intensities, window_groups) = if self
            .params
            .feature_set
            .has_block(FeatureBlockId::WindowShare)
        {
            let observations = dia_data.quadrupole_observations();
            let windows: Vec<[f32; 2]> = observations.iter().map(|o| o.isolation_window).collect();
            (
                observations.iter().map(cycle_intensity_sums).collect(),
                WindowGroups::new(&windows),
            )
        } else {
            (Vec::new(), WindowGroups::new(&[]))
        };
        algorithm::score_generic(
            &self.params,
            dia_data,
            lib,
            candidates,
            &cycle_intensities,
            &window_groups,
        )
    }

    /// The apex isotope statistics of each candidate for an MS1 mass calibration: the columns of
    /// `ms1::Ms1ApexFeatures` (`ms1_iso_cosine`, `ms1_n_isotopes`, `ms1_log_m0_apex`, `ms1_ppm_signed`), with
    /// `precursor_idx` and `rank`, extracted at `ms1_mass_tolerance` around the MS1 m/z that `SpecLibFlat::with_isotopes`
    /// set. All 0 for a candidate without isotopes or a run without MS1 scans.
    pub fn score_ms1_calibration(
        &self,
        py: Python,
        dia_data: &DIAData,
        lib: &SpecLibFlat,
        candidates: &CandidateCollection,
    ) -> PyResult<Py<PyAny>> {
        let scored =
            algorithm::score_ms1_calibration_generic(&self.params, dia_data, lib, candidates);

        let mut columns = FeatureColumns::new(Ms1ApexFeatures::NAMES.to_vec(), scored.len());
        for (i, (precursor_idx, rank, apex)) in scored.iter().enumerate() {
            columns.set_row(i, *precursor_idx, *rank, apex.values());
        }
        columns.into_dict(py)
    }
}

use crate::candidate::CandidateCollection;
use crate::dia_data::DIAData;
use crate::peak_group_scoring::features::CandidateFeatureCollection;
use crate::SpecLibFlat;

mod algorithm;
pub mod core;
pub mod cross_candidate;
pub mod feature_block;
pub mod feature_set;
pub mod features;
pub mod ion_coverage;
pub mod library_agreement;
pub mod observation;
mod parameters;
#[cfg(test)]
pub(crate) mod tests;
pub mod utils;
pub mod window_share;
pub use feature_set::FeatureSet;
pub(crate) use parameters::ScoringParameters;

pub(crate) fn score(
    params: &ScoringParameters,
    dia_data: &DIAData,
    lib: &SpecLibFlat,
    candidates: &CandidateCollection,
) -> CandidateFeatureCollection {
    algorithm::score(params, dia_data, lib, candidates)
}

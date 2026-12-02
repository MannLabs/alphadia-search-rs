use crate::candidate::CandidateCollection;
use crate::dia_data::DIAData;
use crate::SpecLibFlat;

mod algorithm;
mod parameters;
pub(crate) use parameters::SelectionParameters;

pub(crate) fn search(
    params: &SelectionParameters,
    dia_data: &DIAData,
    lib: &SpecLibFlat,
) -> CandidateCollection {
    algorithm::search_generic(params, dia_data, lib)
}

#[cfg(test)]
mod tests;

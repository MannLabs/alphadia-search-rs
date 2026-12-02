//! Peak group quantification operates only on candidates scored at 1% FDR.
//!
//! Avoids storing memory-intensive fragment-level properties for all possible candidates
//! (e.g., 3M precursors × 3 candidates × target+decoy = 18M candidates) by quantifying
//! only the pre-filtered high-confidence subset.

use crate::candidate::CandidateCollection;
use crate::dia_data::DIAData;
use crate::{SpecLibFlat, SpecLibFlatQuantified};

mod algorithm;
mod parameters;
#[cfg(test)]
mod tests;
pub(crate) use parameters::{QuantificationParameters, DEFAULT_QUANTIFICATION_TOP_K_FRAGMENTS};

pub(crate) fn quantify(
    params: &QuantificationParameters,
    dia_data: &DIAData,
    lib: &SpecLibFlat,
    candidates: &CandidateCollection,
) -> SpecLibFlatQuantified {
    algorithm::quantify_generic(params, dia_data, lib, candidates)
}

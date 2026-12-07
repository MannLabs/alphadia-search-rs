//! What candidate selection measures on a candidate besides its selection score.

use crate::peak_group_scoring::apex_coincidence::ApexCoincidenceFeatures;
use crate::peak_group_scoring::feature_block::FeatureBlock;

/// The values of the evidence that are not apex-coincidence features
const NUM_OWN_VALUES: usize = 5;

/// The evidence of candidate selection for one candidate.
///
/// The selection score grows with the intensity of the fragments. No value here does: a weak precursor can have
/// evidence as strong as an intense one.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SelectionEvidence {
    /// distance in seconds of the apex to the retention time of the precursor
    pub abs_delta_rt: f32,
    /// whether the fragments have signal in the apex cycle more often than chance explains
    pub apex_coincidence: ApexCoincidenceFeatures,
    /// sum of squares of ln(apex intensity / library share) around its mean, over the fragments with signal in
    /// the apex cycle: how far their intensities are from the library pattern
    pub library_ratio_ss: f32,
    /// ln(1 + summed MS2 intensity of the isolation windows of the precursor in the apex cycle)
    pub log_window_intensity: f32,
    /// fragments without signal in the apex cycle whose M+1 m/z has signal there
    pub num_mplus1_only: f32,
    /// library-share weighted sum of -ln(share of the flank cycles of a fragment that reach its apex intensity)
    pub intensity_surprise: f32,
}

impl SelectionEvidence {
    /// Number of values of the evidence
    pub const NUM_VALUES: usize = NUM_OWN_VALUES + ApexCoincidenceFeatures::NAMES.len();

    /// The evidence as one value per measure: `abs_delta_rt`, the apex-coincidence features in their order, then
    /// the other values in the order of the fields.
    pub fn values(&self) -> [f32; Self::NUM_VALUES] {
        let mut values = [self.abs_delta_rt; Self::NUM_VALUES];
        let num_coincidence = ApexCoincidenceFeatures::NAMES.len();
        values[1..1 + num_coincidence].copy_from_slice(&self.apex_coincidence.values());
        values[1 + num_coincidence..].copy_from_slice(&[
            self.library_ratio_ss,
            self.log_window_intensity,
            self.num_mplus1_only,
            self.intensity_surprise,
        ]);
        values
    }
}

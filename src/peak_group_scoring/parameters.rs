use crate::peak_group_scoring::feature_set::FeatureSet;

#[derive(Clone, Debug)]
pub struct ScoringParameters {
    /// Fragment mass tolerance in ppm.
    pub mass_tolerance: f32,
    /// Maximum number of fragments per precursor.
    pub top_k_fragments: usize,
    pub feature_set: FeatureSet,
}

impl Default for ScoringParameters {
    fn default() -> Self {
        Self {
            mass_tolerance: 7.0,
            top_k_fragments: 100,
            feature_set: FeatureSet::Full,
        }
    }
}

#[derive(Clone, Debug)]
pub struct QuantificationParameters {
    /// Fragment mass tolerance in ppm.
    pub tolerance_ppm: f32,
    /// Maximum number of fragments per precursor.
    pub top_k_fragments: usize,
}

/// Quantifies all fragments of a precursor unless the caller limits them.
pub const DEFAULT_QUANTIFICATION_TOP_K_FRAGMENTS: usize = 10000;

impl Default for QuantificationParameters {
    fn default() -> Self {
        Self {
            tolerance_ppm: 7.0,
            top_k_fragments: DEFAULT_QUANTIFICATION_TOP_K_FRAGMENTS,
        }
    }
}

#[derive(Clone, Debug)]
pub struct SelectionParameters {
    /// FWHM of the RT gaussian kernel in seconds.
    pub fwhm_rt: f32,
    /// Size of the dense gaussian kernel in cycles.
    pub kernel_size: usize,
    /// Length of the peak in cycles from the apex: a peak length of 5 means the apex plus/minus 5 cycles.
    pub peak_length: usize,
    /// Fragment mass tolerance in ppm.
    pub mass_tolerance: f32,
    /// Retention time tolerance in seconds.
    pub rt_tolerance: f32,
    /// Maximum number of peak group candidates per precursor.
    pub candidate_count: usize,
    /// Maximum number of fragments per precursor.
    pub top_k_fragments: usize,
    /// Student-t prior on the deviation of a peak from the predicted retention time, as (scale, df): scale is the
    /// width in seconds, df the degrees of freedom. Its log density, zero at the predicted RT, is added to the
    /// selection score.
    pub rt_prior: Option<(f32, f32)>,
    /// If set, selection keeps only the peak groups with a score above this value.
    pub score_cutoff: Option<f32>,
}

impl Default for SelectionParameters {
    fn default() -> Self {
        Self {
            fwhm_rt: 3.0,
            kernel_size: 20,
            peak_length: 5,
            mass_tolerance: 7.0,
            rt_tolerance: 200.0,
            candidate_count: 3,
            top_k_fragments: 12,
            rt_prior: None,
            score_cutoff: None,
        }
    }
}

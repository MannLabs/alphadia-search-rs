use crate::traits::{DIADataTrait, QuadrupoleObservationTrait};
use numpy::ndarray::Array2;

/// Encapsulates a dense XIC matrix with metadata about its construction
pub struct DenseXICObservation {
    /// Dense XIC matrix: [fragment_index, cycle_index] -> intensity
    pub dense_xic: Array2<f32>,

    /// Indices of observations that contributed to this dense XIC
    #[allow(dead_code)] // Metadata for debugging/analysis
    pub contributing_obs_indices: Vec<usize>,

    /// Cycle range metadata
    #[allow(dead_code)] // Metadata for debugging/analysis
    pub cycle_start_idx: usize,
    #[allow(dead_code)] // Metadata for debugging/analysis
    pub cycle_stop_idx: usize,

    /// Mass tolerance used for extraction
    #[allow(dead_code)] // Metadata for debugging/analysis
    pub mass_tolerance: f32,
}

impl DenseXICObservation {
    /// Create a new DenseXICObservation from DIA data and parameters
    ///
    /// This constructor pattern allows for zero-cost abstractions and full
    /// compiler optimization through monomorphization.
    #[inline]
    pub fn new<T: DIADataTrait>(
        dia_data: &T,
        precursor_mz: f32,
        cycle_start_idx: usize,
        cycle_stop_idx: usize,
        mass_tolerance: f32,
        fragment_mz: &[f32], // Use slice for better performance
    ) -> Self {
        Self::new_with_isolation_margin(
            dia_data,
            precursor_mz,
            cycle_start_idx,
            cycle_stop_idx,
            mass_tolerance,
            fragment_mz,
            0.0,
            0.0,
        )
    }

    /// The same with every isolation window widened by `margin_lower` below and `margin_upper` above (m/z):
    /// an observation contributes when the precursor lies within its widened window. For the fragment intensity
    /// of scanning-quadrupole data, where the windows of the search hold only the half-maximum range of the
    /// transmission and the rest of a precursor's signal sits in the neighbouring Q1 steps.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn new_with_isolation_margin<T: DIADataTrait>(
        dia_data: &T,
        precursor_mz: f32,
        cycle_start_idx: usize,
        cycle_stop_idx: usize,
        mass_tolerance: f32,
        fragment_mz: &[f32],
        margin_lower: f32,
        margin_upper: f32,
    ) -> Self {
        let valid_obs_idxs = if margin_lower == 0.0 && margin_upper == 0.0 {
            dia_data.get_valid_observations(precursor_mz)
        } else {
            (0..dia_data.num_observations())
                .filter(|&obs_idx| {
                    let window = dia_data.isolation_window(obs_idx);
                    window[0] - margin_lower <= precursor_mz
                        && window[1] + margin_upper >= precursor_mz
                })
                .collect()
        };
        Self::new_for_observations(
            dia_data,
            valid_obs_idxs,
            cycle_start_idx,
            cycle_stop_idx,
            mass_tolerance,
            fragment_mz,
        )
    }

    /// The dense XIC summed over the given observations, whatever their isolation windows.
    #[inline]
    pub fn new_for_observations<T: DIADataTrait>(
        dia_data: &T,
        valid_obs_idxs: Vec<usize>,
        cycle_start_idx: usize,
        cycle_stop_idx: usize,
        mass_tolerance: f32,
        fragment_mz: &[f32],
    ) -> Self {
        let mut dense_xic = Array2::zeros((fragment_mz.len(), cycle_stop_idx - cycle_start_idx));

        for &obs_idx in &valid_obs_idxs {
            let obs = &dia_data.quadrupole_observations()[obs_idx];

            for (f_idx, &f_mz) in fragment_mz.iter().enumerate() {
                obs.fill_xic_slice(
                    dia_data.mz_index(),
                    &mut dense_xic.row_mut(f_idx),
                    cycle_start_idx,
                    cycle_stop_idx,
                    mass_tolerance,
                    f_mz,
                );
            }
        }

        Self {
            dense_xic,
            contributing_obs_indices: valid_obs_idxs,
            cycle_start_idx,
            cycle_stop_idx,
            mass_tolerance,
        }
    }
}

/// The evidence matrix of a candidate: [fragment_index, cycle_index] -> evidence (nats) of the peaks that the dense
/// XIC sums. All zeros when the data carry no evidence.
pub fn dense_evidence<T: DIADataTrait>(
    dia_data: &T,
    precursor_mz: f32,
    cycle_start_idx: usize,
    cycle_stop_idx: usize,
    mass_tolerance: f32,
    fragment_mz: &[f32],
) -> Array2<f32> {
    let mut dense = Array2::zeros((fragment_mz.len(), cycle_stop_idx - cycle_start_idx));
    for &obs_idx in &dia_data.get_valid_observations(precursor_mz) {
        let obs = &dia_data.quadrupole_observations()[obs_idx];
        for (f_idx, &f_mz) in fragment_mz.iter().enumerate() {
            obs.fill_evidence_slice(
                dia_data.mz_index(),
                &mut dense.row_mut(f_idx),
                cycle_start_idx,
                cycle_stop_idx,
                mass_tolerance,
                f_mz,
            );
        }
    }
    dense
}

/// Intensity of each fragment summed over the cycles, as the MEAN over the given observations (0 without any).
pub fn mean_fragment_intensity<T: DIADataTrait>(
    dia_data: &T,
    obs_idxs: &[usize],
    cycle_start_idx: usize,
    cycle_stop_idx: usize,
    mass_tolerance: f32,
    fragment_mz: &[f32],
) -> Vec<f32> {
    if obs_idxs.is_empty() {
        return vec![0.0; fragment_mz.len()];
    }
    let mut dense: Array2<f32> = Array2::zeros((fragment_mz.len(), cycle_stop_idx - cycle_start_idx));
    for &obs_idx in obs_idxs {
        let obs = &dia_data.quadrupole_observations()[obs_idx];
        for (f_idx, &f_mz) in fragment_mz.iter().enumerate() {
            obs.fill_xic_slice(
                dia_data.mz_index(),
                &mut dense.row_mut(f_idx),
                cycle_start_idx,
                cycle_stop_idx,
                mass_tolerance,
                f_mz,
            );
        }
    }
    let n = obs_idxs.len() as f32;
    dense.rows().into_iter().map(|r| r.sum() / n).collect()
}

/// Encapsulates dense XIC and m/z matrices with metadata about their construction
#[allow(dead_code)]
pub struct DenseXICMZObservation {
    /// Dense XIC matrix: [fragment_index, cycle_index] -> intensity
    pub dense_xic: Array2<f32>,

    /// Dense m/z matrix: [fragment_index, cycle_index] -> m/z
    pub dense_mz: Array2<f32>,

    /// Indices of observations that contributed to this dense XIC
    #[allow(dead_code)] // Metadata for debugging/analysis
    pub contributing_obs_indices: Vec<usize>,

    /// Cycle range metadata
    #[allow(dead_code)] // Metadata for debugging/analysis
    pub cycle_start_idx: usize,
    #[allow(dead_code)] // Metadata for debugging/analysis
    pub cycle_stop_idx: usize,

    /// Mass tolerance used for extraction
    #[allow(dead_code)] // Metadata for debugging/analysis
    pub mass_tolerance: f32,
}

impl DenseXICMZObservation {
    /// Create a new DenseXICMZObservation from DIA data and parameters
    ///
    /// This constructor pattern allows for zero-cost abstractions and full
    /// compiler optimization through monomorphization.
    #[inline]
    #[allow(dead_code)]
    pub fn new<T: DIADataTrait>(
        dia_data: &T,
        precursor_mz: f32,
        cycle_start_idx: usize,
        cycle_stop_idx: usize,
        mass_tolerance: f32,
        fragment_mz: &[f32], // Use slice for better performance
    ) -> Self {
        let n_fragments = fragment_mz.len();
        let n_cycles = cycle_stop_idx - cycle_start_idx;
        let mut dense_xic = Array2::zeros((n_fragments, n_cycles));
        let mut dense_mz = Array2::zeros((n_fragments, n_cycles));

        let valid_obs_idxs = dia_data.get_valid_observations(precursor_mz);

        for &obs_idx in &valid_obs_idxs {
            let obs = &dia_data.quadrupole_observations()[obs_idx];

            for (f_idx, &f_mz) in fragment_mz.iter().enumerate() {
                obs.fill_xic_and_mz_slice(
                    dia_data.mz_index(),
                    &mut dense_xic.row_mut(f_idx),
                    &mut dense_mz.row_mut(f_idx),
                    cycle_start_idx,
                    cycle_stop_idx,
                    mass_tolerance,
                    f_mz,
                );
            }
        }

        Self {
            dense_xic,
            dense_mz,
            contributing_obs_indices: valid_obs_idxs,
            cycle_start_idx,
            cycle_stop_idx,
            mass_tolerance,
        }
    }
}

#[cfg(test)]
mod tests;

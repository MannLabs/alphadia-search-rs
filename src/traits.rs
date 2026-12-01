use crate::mz_index::MZIndex;
use crate::rt_index::RTIndex;
use numpy::ndarray::ArrayViewMut1;

/// Trait for DIA data structures that support peak group scoring
pub trait DIADataTrait {
    type QuadrupoleObservation: QuadrupoleObservationTrait;

    fn get_valid_observations(&self, precursor_mz: f32) -> Vec<usize>;
    fn mz_index(&self) -> &MZIndex;
    fn rt_index(&self) -> &RTIndex;
    fn quadrupole_observations(&self) -> &[Self::QuadrupoleObservation];

    // Common functionality that both implementations have
    fn num_observations(&self) -> usize {
        self.quadrupole_observations().len()
    }

    fn memory_footprint_bytes(&self) -> usize;

    /// Observations of the MS1 survey scans, which carry no isolation window (alpharaw stores [-1, -1]).
    fn ms1_observations(&self) -> Vec<usize> {
        self.quadrupole_observations()
            .iter()
            .enumerate()
            .filter(|(_, obs)| obs.isolation_window()[1] < 0.0)
            .map(|(idx, _)| idx)
            .collect()
    }

    /// Position of an observation within the DIA cycle as a fraction of the cycle (0..1): by default its index over the
    /// number of observations per cycle.
    fn cycle_position(&self, obs_idx: usize) -> f32 {
        obs_idx as f32 / self.quadrupole_observations().len().max(1) as f32
    }

    fn memory_footprint_mb(&self) -> f64 {
        self.memory_footprint_bytes() as f64 / (1024.0 * 1024.0)
    }
}

/// Trait for quadrupole observation types that support XIC slice filling
pub trait QuadrupoleObservationTrait {
    fn isolation_window(&self) -> [f32; 2];
    /// The m/z index of the first peak of `cycle_idx` within the mass tolerance of `mz`, or `None` without a peak
    fn first_peak_in_cycle(
        &self,
        mz_index: &MZIndex,
        cycle_idx: usize,
        mass_tolerance: f32,
        mz: f32,
    ) -> Option<usize>;

    fn fill_xic_slice(
        &self,
        mz_index: &MZIndex,
        dense_xic: &mut ArrayViewMut1<f32>,
        cycle_start_idx: usize,
        cycle_stop_idx: usize,
        mass_tolerance: f32,
        mz: f32,
    );

    fn fill_xic_and_mz_slice(
        &self,
        mz_index: &MZIndex,
        dense_xic: &mut ArrayViewMut1<f32>,
        dense_mz: &mut ArrayViewMut1<f32>,
        cycle_start_idx: usize,
        cycle_stop_idx: usize,
        mass_tolerance: f32,
        mz: f32,
    );
}

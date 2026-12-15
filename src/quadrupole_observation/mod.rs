use crate::constants::PPM;
use crate::mz_index::MZIndex;
use crate::traits::QuadrupoleObservationTrait;
use numpy::ndarray::ArrayViewMut1;
use std::ops::Range;

mod slice_starts;
pub use slice_starts::SliceStarts;

#[cfg(test)]
mod tests;

/// Number of peaks of one m/z index up to which the first peak of a cycle range is searched from the start
const MAX_PEAKS_FOR_LINEAR_SEARCH: usize = 16;

/// Adds a peak of `intensity` at `mz` to the XIC value `xic`, and updates `mean_mz` to the intensity-weighted mean m/z
/// of the peaks added to `xic`.
#[inline(always)]
pub fn add_peak_with_mz(xic: &mut f32, mean_mz: &mut f32, intensity: f32, mz: f32) {
    *xic += intensity;
    // A peak without intensity must not move the mean, and the first peak with intensity replaces the 0 placeholder.
    if intensity > 0.0 {
        let previous_intensity = *xic - intensity;
        *mean_mz = if previous_intensity == 0.0 {
            mz
        } else {
            (*mean_mz * previous_intensity + mz * intensity) / *xic
        };
    }
}

/// Optimized QuadrupoleObservation structure
///
/// Instead of millions of objects with individual Vec allocations,
/// this uses consolidated arrays with index-based slicing.
#[derive(Debug, Clone)]
pub struct QuadrupoleObservation {
    pub isolation_window: [f32; 2],
    pub num_cycles: usize,

    /// Start of the peaks of each mz_index bin in `cycle_indices` and `intensities`, see `SliceStarts`
    pub slice_starts: SliceStarts,

    /// All cycle indices concatenated from all slices
    pub cycle_indices: Vec<u16>,

    /// All intensities concatenated from all slices
    pub intensities: Vec<f32>,
}

impl QuadrupoleObservation {
    /// Create a new empty observation with exact pre-allocation
    pub fn new_with_capacity(
        isolation_window: [f32; 2],
        num_cycles: usize,
        mz_index_len: usize,
        total_peaks: usize,
        num_occupied_bins: usize,
    ) -> Self {
        let mut slice_starts = SliceStarts::with_capacity(mz_index_len + 1, num_occupied_bins);
        slice_starts.push(0); // First slice starts at 0

        Self {
            isolation_window,
            num_cycles,
            slice_starts,
            cycle_indices: Vec::with_capacity(total_peaks),
            intensities: Vec::with_capacity(total_peaks),
        }
    }

    /// Get the cycle indices and intensities for a specific mz_index
    pub fn get_slice_data(&self, mz_idx: usize) -> (&[u16], &[f32]) {
        let peaks = self.slice_starts.range(mz_idx);
        (&self.cycle_indices[peaks.clone()], &self.intensities[peaks])
    }

    /// Add peak data for a specific mz_index (used during building)
    pub fn add_peak_data(&mut self, cycle_idx: u16, intensity: f32) {
        self.cycle_indices.push(cycle_idx);
        self.intensities.push(intensity);
    }

    /// Finalize a slice by recording its end position
    pub fn finalize_slice(&mut self) {
        self.slice_starts.push(self.cycle_indices.len() as u32);
    }

    /// Calls `add_peak(cycle - cycle_start_idx, intensity, mz_idx)` for every peak of the m/z indices `mz_indices`
    /// in the cycles from `cycle_start_idx` to `cycle_stop_idx` (exclusive).
    #[inline(always)]
    pub fn for_each_peak(
        &self,
        mz_indices: Range<usize>,
        cycle_start_idx: usize,
        cycle_stop_idx: usize,
        mut add_peak: impl FnMut(usize, f32, usize),
    ) {
        let cycle_start = cycle_start_idx as u16;
        for mz_idx in mz_indices {
            let peaks = self.slice_starts.range(mz_idx);
            let (start, stop) = (peaks.start, peaks.end);
            let cycle_indices = &self.cycle_indices[start..stop];
            // Most m/z indices have few peaks, for which a search from the start is the fastest.
            let first = if cycle_indices.len() <= MAX_PEAKS_FOR_LINEAR_SEARCH {
                cycle_indices
                    .iter()
                    .position(|&cycle| cycle >= cycle_start)
                    .unwrap_or(cycle_indices.len())
            } else {
                cycle_indices.partition_point(|&cycle| cycle < cycle_start)
            };
            for (&cycle, &intensity) in cycle_indices[first..]
                .iter()
                .zip(&self.intensities[start + first..stop])
            {
                let cycle = cycle as usize;
                if cycle >= cycle_stop_idx {
                    break;
                }
                add_peak(cycle - cycle_start_idx, intensity, mz_idx);
            }
        }
    }

    /// For each cycle in `cycle_start_idx..cycle_stop_idx`, the m/z of the peak closest to `mz` within
    /// `mass_tolerance` (ppm), into `closest_mz`; 0 where the cycle has no peak. Unlike the intensity-weighted m/z of
    /// `add_peak_with_mz`, another peak in the tolerance does not shift it. The m/z is that of the peak's
    /// `mz_index` bin.
    pub fn fill_closest_mz_slice(
        &self,
        mz_index: &MZIndex,
        closest_mz: &mut ArrayViewMut1<f32>,
        cycle_start_idx: usize,
        cycle_stop_idx: usize,
        mass_tolerance: f32,
        mz: f32,
    ) {
        self.for_each_peak(
            mz_index.tolerance_range(mz, mass_tolerance),
            cycle_start_idx,
            cycle_stop_idx,
            |cycle, intensity, mz_idx| {
                let actual_mz = mz_index.mz[mz_idx];
                let current = &mut closest_mz[cycle];
                if intensity > 0.0
                    && (*current == 0.0 || (actual_mz - mz).abs() < (*current - mz).abs())
                {
                    *current = actual_mz;
                }
            },
        );
    }

    /// Calculate memory footprint of this optimized observation
    pub fn memory_footprint_bytes(&self) -> usize {
        let mut total_size = 0;

        // Fixed size components
        total_size += std::mem::size_of::<[f32; 2]>(); // isolation_window
        total_size += std::mem::size_of::<usize>(); // num_cycles

        total_size += std::mem::size_of::<SliceStarts>(); // slice_starts
        total_size += std::mem::size_of::<Vec<u16>>(); // cycle_indices
        total_size += std::mem::size_of::<Vec<f32>>(); // intensities

        // Actual data
        total_size += self.slice_starts.memory_footprint_bytes();
        total_size += self.cycle_indices.len() * std::mem::size_of::<u16>();
        total_size += self.intensities.len() * std::mem::size_of::<f32>();

        total_size
    }
}

impl QuadrupoleObservationTrait for QuadrupoleObservation {
    type ScanFilter = ();

    fn isolation_window(&self) -> Option<([f32; 2], ())> {
        Some((self.isolation_window, ()))
    }

    fn closest_peak_in_cycle(
        &self,
        mz_index: &MZIndex,
        _scan_filter: &(),
        cycle_idx: usize,
        mass_tolerance: f32,
        mz: f32,
    ) -> Option<usize> {
        let delta_mz = mz * mass_tolerance * PPM;
        mz_index
            .mz_range_indices(mz - delta_mz, mz + delta_mz)
            .filter(|&mz_idx| {
                self.get_slice_data(mz_idx)
                    .0
                    .binary_search(&(cycle_idx as u16))
                    .is_ok()
            })
            .min_by(|&a, &b| {
                (mz_index.mz[a] - mz)
                    .abs()
                    .total_cmp(&(mz_index.mz[b] - mz).abs())
            })
    }

    #[inline(always)]
    fn for_each_peak(
        &self,
        _scan_filter: &(),
        mz_indices: Range<usize>,
        cycle_start_idx: usize,
        cycle_stop_idx: usize,
        add_peak: impl FnMut(usize, f32, usize),
    ) {
        self.for_each_peak(mz_indices, cycle_start_idx, cycle_stop_idx, add_peak)
    }
}

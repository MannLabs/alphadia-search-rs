use crate::utils::prefetch;
use numpy::ndarray::Array1;
use once_cell::sync::Lazy;
use std::ops::Range;

pub const RESOLUTION_PPM: f32 = 1.0;
pub const MZ_START: f32 = 150.0;
pub const MZ_END: f32 = 2000.0;

pub fn ppm_index(resolution_ppm: f32, mz_start: f32, mz_end: f32) -> Array1<f32> {
    let mz_start_safe = mz_start.max(50.0);

    // Estimate final size based on geometric series: n ≈ ln(mz_end/mz_start) / ln(1 + resolution_ppm/1e6)
    let growth_factor = 1.0 + (resolution_ppm / 1e6);
    let estimated_size = ((mz_end / mz_start_safe).ln() / growth_factor.ln()) as usize + 1;

    let mut index: Vec<f32> = Vec::with_capacity(estimated_size);
    index.push(mz_start_safe);
    let mut current_mz = mz_start_safe;

    while current_mz < mz_end {
        current_mz += current_mz * (resolution_ppm / 1e6);
        index.push(current_mz);
    }

    Array1::from_vec(index)
}

static GLOBAL_MZ_INDEX: Lazy<MZIndex> = Lazy::new(MZIndex::new);

/// Coarse cells per Th. A cell holds at most about 50 m/z values, so the search in a cell stays in a few cache lines.
const COARSE_CELLS_PER_TH: f32 = 128.0;

#[derive(Clone)]
pub struct MZIndex {
    pub mz: Array1<f32>,
    /// `coarse[c]` is the first index whose m/z is at least the lower edge of coarse cell `c`. The cells have the
    /// same width and start at the first m/z. The last entry is the number of m/z values.
    coarse: Vec<u32>,
}

impl Default for MZIndex {
    fn default() -> Self {
        Self::new()
    }
}

impl MZIndex {
    pub fn new() -> Self {
        Self::from_mz(ppm_index(RESOLUTION_PPM, MZ_START, MZ_END))
    }

    /// The index of the ascending m/z values `mz`.
    pub fn from_mz(mz: Array1<f32>) -> Self {
        let (first, last) = match (mz.first(), mz.last()) {
            (Some(&first), Some(&last)) => (first, last),
            _ => (0.0, 0.0),
        };
        let num_cells = ((last - first) * COARSE_CELLS_PER_TH) as usize + 1;
        let mut coarse = Vec::with_capacity(num_cells + 1);
        let mut idx = 0;
        for cell in 0..num_cells {
            let lower_edge = first + cell as f32 / COARSE_CELLS_PER_TH;
            while idx < mz.len() && mz[idx] < lower_edge {
                idx += 1;
            }
            coarse.push(idx as u32);
        }
        coarse.push(mz.len() as u32);
        Self { mz, coarse }
    }

    /// The indices in `mz` that the search for `mz` covers, None if `mz` is not above the first m/z value.
    fn search_range(&self, mz: f32) -> Option<Range<usize>> {
        let first = *self.mz.first()?;
        if mz.is_nan() || mz <= first {
            return None;
        }
        let last_cell = self.coarse.len() - 2;
        let cell = (((mz - first) * COARSE_CELLS_PER_TH) as usize).min(last_cell);
        // The cell of `mz` can be one off because of rounding, so the search also covers both neighbours.
        Some(
            self.coarse[cell.saturating_sub(1)] as usize
                ..self.coarse[(cell + 2).min(last_cell + 1)] as usize,
        )
    }

    /// The first index whose m/z is at least `mz`, or the number of m/z values if there is none.
    pub fn lower_bound(&self, mz: f32) -> usize {
        let Some(range) = self.search_range(mz) else {
            return 0;
        };
        let values = self.mz.as_slice().expect("the m/z values are contiguous");
        range.start + values[range].partition_point(|&value| value < mz)
    }

    /// `tolerance_range` of every m/z of `mz`. The lookups of all m/z overlap, so this is faster than one call of
    /// `tolerance_range` per m/z.
    pub fn tolerance_ranges(&self, mz: &[f32], mass_tolerance: f32) -> Vec<Range<usize>> {
        let lower_mz = |mz: f32| mz - mz * mass_tolerance * 1e-6;
        if let Some(&first) = self.mz.first() {
            let last_cell = self.coarse.len() - 2;
            for &mz in mz {
                let cell = ((lower_mz(mz) - first).max(0.0) * COARSE_CELLS_PER_TH) as usize;
                prefetch(&self.coarse[cell.min(last_cell)]);
            }
            for &mz in mz {
                if let Some(range) = self.search_range(lower_mz(mz)) {
                    prefetch(&self.mz[range.start.min(self.mz.len() - 1)]);
                }
            }
        }
        mz.iter()
            .map(|&mz| self.tolerance_range(mz, mass_tolerance))
            .collect()
    }

    pub fn global() -> &'static MZIndex {
        &GLOBAL_MZ_INDEX
    }

    pub fn len(&self) -> usize {
        self.mz.len()
    }

    pub fn find_closest_index(&self, mz: f32) -> usize {
        let mut left = 0;
        let mut right = self.mz.len();

        while left < right {
            let mid = left + (right - left) / 2;

            if self.mz[mid] == mz {
                return mid;
            }

            if self.mz[mid] < mz {
                left = mid + 1;
            } else {
                right = mid;
            }
        }

        // After the loop, left is the insertion point
        // We need to check which of the adjacent indices is closer
        if left == 0 {
            return 0;
        }
        if left == self.mz.len() {
            return self.mz.len() - 1;
        }

        let left_diff = (self.mz[left] - mz).abs();
        let right_diff = (self.mz[left - 1] - mz).abs();

        if left_diff < right_diff {
            left
        } else {
            left - 1
        }
    }

    /// The indices of the m/z values in the range [lower_mz, upper_mz].
    pub fn mz_range_indices(&self, lower_mz: f32, upper_mz: f32) -> Range<usize> {
        let start_idx = self.lower_bound(lower_mz);
        let mut end_idx = start_idx;
        while end_idx < self.mz.len() && self.mz[end_idx] <= upper_mz {
            end_idx += 1;
        }
        start_idx..end_idx
    }

    /// The indices of the m/z values within `mass_tolerance` (ppm) of `mz`.
    pub fn tolerance_range(&self, mz: f32, mass_tolerance: f32) -> Range<usize> {
        let delta_mz = mz * mass_tolerance * 1e-6;
        self.mz_range_indices(mz - delta_mz, mz + delta_mz)
    }
}

#[cfg(test)]
mod tests;

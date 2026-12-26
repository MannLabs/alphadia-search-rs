//! The observed ions around one candidate as a `MixedSpectrum`.

use std::ops::Range;

use super::fit::MixedSpectrum;
use crate::mz_index::MZIndex;
use crate::traits::{DIADataTrait, QuadrupoleObservationTrait, ScanFilterOf};

/// The library ions of one candidate, ordered by m/z.
#[derive(Debug, Clone, Default)]
pub struct LibraryIons {
    /// Search m/z
    pub mz: Vec<f32>,
    /// Library intensity
    pub intensity: Vec<f32>,
    /// The m/z indices within the mass tolerance of each ion. An ion is read in the windows of all peptides that it
    /// competes with, and the search for its indices takes longer than to read its few peaks.
    mz_indices: Vec<Range<usize>>,
}

impl LibraryIons {
    /// `mass_tolerance` is the mass tolerance of the search in ppm.
    pub fn new(mz: Vec<f32>, intensity: Vec<f32>, mz_index: &MZIndex, mass_tolerance: f32) -> Self {
        let mz_indices = (mz
            .iter()
            .map(|&mz| mz_index.tolerance_range(mz, mass_tolerance)))
        .collect();
        Self {
            mz,
            intensity,
            mz_indices,
        }
    }
}

/// The raw signal that a candidate was extracted from.
pub struct PeakWindow<'a, T: DIADataTrait> {
    pub dia_data: &'a T,
    /// The quadrupole observations that isolated the candidate
    pub observations: Vec<(usize, ScanFilterOf<T>)>,
    pub first_cycle: usize,
    /// Weight of each cycle from `first_cycle` on
    pub elution: &'a [f64],
}

impl<T: DIADataTrait> PeakWindow<'_, T> {
    /// The ions of all `columns` with their observed intensity in the window.
    ///
    /// Two ions are one row only if they pick up the same raw peak: then the spectra compete for its intensity. An ion
    /// without a peak is a row with intensity 0, which counts against each spectrum that predicts it.
    pub fn mixed_spectrum(&self, columns: &[&LibraryIons]) -> MixedSpectrum {
        let mut ions: Vec<(f32, usize, usize)> = columns
            .iter()
            .enumerate()
            .flat_map(|(k, ions)| (ions.mz.iter().enumerate()).map(move |(i, &mz)| (mz, k, i)))
            .collect();
        ions.sort_by(|a, b| a.0.total_cmp(&b.0));

        let mut observed: Vec<f64> = Vec::with_capacity(ions.len());
        let mut library: Vec<(usize, usize, f64)> = Vec::with_capacity(ions.len());
        // The m/z indices below this one belong to the rows before. The tolerance ranges of the sorted ions are sorted
        // too, so an ion can only share peaks with the last row.
        let mut read_until = 0;
        for (_, k, i) in ions {
            let range = &columns[k].mz_indices[i];
            let common = range.start..read_until.clamp(range.start, range.end);
            let is_shared = !observed.is_empty() && self.intensity(common.clone()) > 0.0;
            if !is_shared {
                observed.push(0.0);
            }
            let row = observed.len() - 1;
            observed[row] += self.intensity(common.end..range.end);
            library.push((row, k, f64::from(columns[k].intensity[i])));
            read_until = read_until.max(range.end);
        }
        MixedSpectrum::new(observed, &library, columns.len())
    }

    /// Intensity of the raw peaks of the m/z indices `mz_indices`, weighted by the elution of the candidate.
    fn intensity(&self, mz_indices: Range<usize>) -> f64 {
        let mut sum = 0.0;
        self.for_each_peak(mz_indices, |cycle, intensity| {
            sum += self.elution[cycle] * f64::from(intensity);
        });
        sum
    }

    /// The observed intensity of each of `ions`, weighted by the elution of the candidate, and the intensities of their
    /// raw peaks.
    pub fn intensities(&self, ions: &LibraryIons) -> (Vec<f64>, Vec<f32>) {
        let mut raw = Vec::new();
        let mut intensity_of = |mz_indices: &Range<usize>| {
            let mut sum = 0.0;
            self.for_each_peak(mz_indices.clone(), |cycle, intensity| {
                sum += self.elution[cycle] * f64::from(intensity);
                raw.push(intensity);
            });
            sum
        };
        let weighted = ions.mz_indices.iter().map(&mut intensity_of).collect();
        (weighted, raw)
    }

    fn for_each_peak(&self, mz_indices: Range<usize>, mut add_peak: impl FnMut(usize, f32)) {
        if mz_indices.is_empty() {
            return;
        }
        for (observation, scan_filter) in &self.observations {
            self.dia_data.quadrupole_observations()[*observation].for_each_peak(
                scan_filter,
                mz_indices.clone(),
                self.first_cycle,
                self.first_cycle + self.elution.len(),
                |cycle, intensity, _| add_peak(cycle, intensity),
            );
        }
    }
}

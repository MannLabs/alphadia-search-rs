//! Finds how much of the signal of each candidate is its own. `DOCS.md` gives the model and an example.

use std::collections::HashMap;

use rayon::prelude::*;

use super::fit::NoiseModel;
use super::signal::{LibraryIons, PeakWindow};
use crate::isotope::{isotope_mz, IsotopeOffset};
use crate::kernel::FWHM_PER_SIGMA;
use crate::traits::{DIADataTrait, MobilityFilter};

/// The quadrupole isolates the isotopes of a precursor too, so its fragments are also in the windows that hold its
/// first isotopes.
const LAST_ISOTOPE: IsotopeOffset = 2;
/// The detection limit is this percentile of the raw peaks that the candidates pick up. The faintest peaks of a run are
/// at its detection limit, and the percentile does not depend on a single peak.
const DETECTION_LIMIT_PERCENTILE: f64 = 0.05;
/// A competitor has at least this share of its signal in the mobility window of the candidate.
const MIN_MOBILITY_OVERLAP: f64 = 0.01;
const PPM: f32 = 1e-6;

/// One candidate: its precursor, the cycles of its peak and its library ions.
#[derive(Debug, Clone)]
pub struct CandidatePeak {
    pub precursor_mz: f32,
    pub precursor_charge: u8,
    pub mobility: MobilityFilter,
    pub apex_cycle: usize,
    /// Weight of each cycle of the peak, from the first cycle on
    pub first_cycle: usize,
    pub elution: Vec<f64>,
    pub ions: LibraryIons,
}

impl CandidatePeak {
    pub fn cycle_stop(&self) -> usize {
        self.first_cycle + self.elution.len()
    }

    pub fn window<'a, T: DIADataTrait>(
        &'a self,
        dia_data: &'a T,
        mass_tolerance: f32,
    ) -> PeakWindow<'a, T> {
        PeakWindow {
            dia_data,
            observations: dia_data.select_observations(self.precursor_mz, self.mobility),
            first_cycle: self.first_cycle,
            elution: &self.elution,
            mass_tolerance,
        }
    }
}

/// Gives for each candidate the share of its evidence that remains next to the better candidates.
///
/// `peaks` has the best candidate first. Each candidate is tested against all better candidates, so the shares do not
/// depend on each other. A better candidate that is dropped itself has almost no abundance in the joint fit next to the
/// candidates that explain its signal.
pub fn own_evidence<T: DIADataTrait + Sync>(
    dia_data: &T,
    peaks: &[CandidatePeak],
    mass_tolerance: f32,
    fwhm_mobility: Option<f32>,
) -> Vec<f64> {
    let noise = NoiseModel::new(detection_limit(dia_data, peaks, mass_tolerance));
    let index = CompetitorIndex::new(dia_data, peaks, LAST_ISOTOPE, fwhm_mobility);
    (0..peaks.len())
        .into_par_iter()
        .map(|c| {
            let competitors = index.better_competitors(dia_data, peaks, c, mass_tolerance);
            if competitors.is_empty() {
                return 1.0;
            }
            let columns: Vec<&LibraryIons> = std::iter::once(c)
                .chain(competitors)
                .map(|k| &peaks[k].ions)
                .collect();
            peaks[c]
                .window(dia_data, mass_tolerance)
                .mixed_spectrum(&columns)
                .own_evidence(&noise)
        })
        .collect()
}

/// Intensity below which an ion is not observed, from the raw peaks at the library ions of the candidates.
pub fn detection_limit<T: DIADataTrait + Sync>(
    dia_data: &T,
    peaks: &[CandidatePeak],
    mass_tolerance: f32,
) -> f64 {
    let mut intensities: Vec<f32> = peaks
        .par_iter()
        .flat_map_iter(|peak| {
            peak.window(dia_data, mass_tolerance)
                .raw_intensities(&peak.ions)
        })
        .collect();
    if intensities.is_empty() {
        return 0.0;
    }
    let rank = ((intensities.len() - 1) as f64 * DETECTION_LIMIT_PERCENTILE) as usize;
    let (_, limit, _) = intensities.select_nth_unstable_by(rank, f32::total_cmp);
    f64::from(*limit)
}

/// Finds the candidates whose fragments are in the same spectra.
pub struct CompetitorIndex {
    /// The candidates of each quadrupole observation as (first cycle, candidate), sorted. A candidate is in each
    /// observation that isolates one of its isotopes up to the last one of the index.
    members: HashMap<usize, Vec<(usize, usize)>>,
    /// Largest number of cycles of a peak
    longest_peak: usize,
    fwhm_mobility: Option<f32>,
}

impl CompetitorIndex {
    pub fn new<T: DIADataTrait>(
        dia_data: &T,
        peaks: &[CandidatePeak],
        last_isotope: IsotopeOffset,
        fwhm_mobility: Option<f32>,
    ) -> Self {
        let mut members: HashMap<usize, Vec<(usize, usize)>> = HashMap::new();
        for (c, peak) in peaks.iter().enumerate() {
            let mut observations: Vec<usize> = (0..=last_isotope)
                .map(|isotope| isotope_mz(peak.precursor_mz, peak.precursor_charge, isotope))
                .flat_map(|mz| dia_data.select_observations(mz, peak.mobility))
                .map(|(observation, _)| observation)
                .collect();
            observations.sort_unstable();
            observations.dedup();
            for observation in observations {
                let candidates = members.entry(observation).or_default();
                candidates.push((peak.first_cycle, c));
            }
        }
        members.values_mut().for_each(|m| m.sort_unstable());
        Self {
            members,
            longest_peak: peaks.iter().map(|p| p.elution.len()).max().unwrap_or(0),
            fwhm_mobility,
        }
    }

    /// The candidates before `c` that can explain its signal: they overlap with it, and an ion of each can pick up the
    /// same raw peak.
    fn better_competitors<T: DIADataTrait>(
        &self,
        dia_data: &T,
        peaks: &[CandidatePeak],
        c: usize,
        mass_tolerance: f32,
    ) -> Vec<usize> {
        let mut competitors = self.overlapping(dia_data, peaks, c);
        competitors.retain(|&other| {
            other < c && share_an_ion(&peaks[c].ions.mz, &peaks[other].ions.mz, mass_tolerance)
        });
        competitors
    }

    /// The other candidates whose fragments are in an observation that `c` is read from and whose peaks overlap with
    /// its peak in time, in ascending order.
    pub fn overlapping<T: DIADataTrait>(
        &self,
        dia_data: &T,
        peaks: &[CandidatePeak],
        c: usize,
    ) -> Vec<usize> {
        let peak = &peaks[c];
        let mut others = Vec::new();
        for (observation, _) in dia_data.select_observations(peak.precursor_mz, peak.mobility) {
            let Some(candidates) = self.members.get(&observation) else {
                continue;
            };
            let start = candidates
                .partition_point(|&(first, _)| first + self.longest_peak <= peak.first_cycle);
            let stop = candidates.partition_point(|&(first, _)| first < peak.cycle_stop());
            let in_time = candidates[start..stop].iter().map(|&(_, other)| other);
            others.extend(in_time.filter(|&other| {
                other != c
                    && peaks[other].cycle_stop() > peak.first_cycle
                    && mobility_overlap(peak.mobility, peaks[other].mobility, self.fwhm_mobility)
                        >= MIN_MOBILITY_OVERLAP
            }));
        }
        others.sort_unstable();
        others.dedup();
        others
    }
}

/// The signal of a peptide with the mobility window `of` in the mobility window `window`, relative to that in its own
/// window. Its mobility peak is a Gaussian at the centre of its window. 1 without ion mobility or `fwhm_mobility`.
pub fn mobility_overlap(
    window: MobilityFilter,
    of: MobilityFilter,
    fwhm_mobility: Option<f32>,
) -> f64 {
    let (
        MobilityFilter::Window {
            mobility,
            tolerance,
        },
        MobilityFilter::Window {
            mobility: centre,
            tolerance: own_tolerance,
        },
        Some(fwhm),
    ) = (window, of, fwhm_mobility)
    else {
        return 1.0;
    };
    let sigma = f64::from(fwhm / FWHM_PER_SIGMA);
    let distance = f64::from(mobility - centre);
    let below = |x: f64| 0.5 * (1.0 + libm::erf(x / (sigma * std::f64::consts::SQRT_2)));
    let share =
        |centre: f64, half_width: f64| below(centre + half_width) - below(centre - half_width);
    (share(distance, f64::from(tolerance)) / share(0.0, f64::from(own_tolerance))).min(1.0)
}

/// Whether the tolerance ranges of an ion of each list overlap, so that both ions can pick up the same raw peak. Both
/// lists are sorted.
fn share_an_ion(a: &[f32], b: &[f32], mass_tolerance: f32) -> bool {
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        let difference = a[i] - b[j];
        if difference.abs() <= 2.0 * mass_tolerance * PPM * a[i].max(b[j]) {
            return true;
        }
        if difference < 0.0 {
            i += 1;
        } else {
            j += 1;
        }
    }
    false
}

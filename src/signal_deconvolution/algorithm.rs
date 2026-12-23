//! Decides which candidates have signal of their own. `DOCS.md` gives the model and an example.

use std::collections::HashMap;

use rayon::prelude::*;

use super::fit::NoiseModel;
use super::signal::{LibraryIons, PeakWindow};
use crate::isotope::{isotope_mz, IsotopeOffset};
use crate::traits::{DIADataTrait, MobilityFilter};

/// The quadrupole isolates the isotopes of a precursor too, so its fragments are also in the windows that hold its
/// first isotopes.
const LAST_ISOTOPE: IsotopeOffset = 2;
/// A candidate keeps its signal if more than half of the evidence for it remains next to the better candidates: most of
/// its evidence is its own.
const MIN_OWN_EVIDENCE: f64 = 0.5;
/// The detection limit is this percentile of the raw peaks that the candidates pick up. The faintest peaks of a run are
/// at its detection limit, and the percentile does not depend on a single peak.
const DETECTION_LIMIT_PERCENTILE: f64 = 0.05;
const PPM: f32 = 1e-6;

/// One candidate: its precursor, the cycles of its peak and its library ions.
#[derive(Debug, Clone)]
pub struct CandidatePeak {
    pub precursor_mz: f32,
    pub precursor_charge: u8,
    pub mobility: MobilityFilter,
    /// Weight of each cycle of the peak, from the first cycle on
    pub first_cycle: usize,
    pub elution: Vec<f64>,
    pub ions: LibraryIons,
}

impl CandidatePeak {
    pub fn cycle_stop(&self) -> usize {
        self.first_cycle + self.elution.len()
    }

    fn window<'a, T: DIADataTrait>(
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

/// Gives for each candidate whether most of the evidence for it is its own.
///
/// `peaks` has the best candidate first. Each candidate is tested against all better candidates, so the decisions do
/// not depend on each other. A better candidate that is dropped itself has almost no abundance in the joint fit next to
/// the candidates that explain its signal.
pub fn has_own_signal<T: DIADataTrait + Sync>(
    dia_data: &T,
    peaks: &[CandidatePeak],
    mass_tolerance: f32,
) -> Vec<bool> {
    own_evidence(dia_data, peaks, mass_tolerance)
        .into_iter()
        .map(|own_evidence| own_evidence > MIN_OWN_EVIDENCE)
        .collect()
}

/// Gives for each candidate the share of its evidence that remains next to the better candidates, see `has_own_signal`.
pub fn own_evidence<T: DIADataTrait + Sync>(
    dia_data: &T,
    peaks: &[CandidatePeak],
    mass_tolerance: f32,
) -> Vec<f64> {
    let noise = NoiseModel::new(detection_limit(dia_data, peaks, mass_tolerance));
    let index = CompetitorIndex::new(dia_data, peaks);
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
struct CompetitorIndex {
    /// The candidates of each quadrupole observation as (first cycle, candidate), sorted. A candidate is in each
    /// observation that isolates one of its first isotopes.
    members: HashMap<usize, Vec<(usize, usize)>>,
    /// Largest number of cycles of a peak
    longest_peak: usize,
}

impl CompetitorIndex {
    fn new<T: DIADataTrait>(dia_data: &T, peaks: &[CandidatePeak]) -> Self {
        let mut members: HashMap<usize, Vec<(usize, usize)>> = HashMap::new();
        for (c, peak) in peaks.iter().enumerate() {
            let mut observations: Vec<usize> = (0..=LAST_ISOTOPE)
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
        }
    }

    /// The candidates before `c` that can explain its signal: their fragments are in an observation that `c` is read
    /// from, the peaks overlap in time, and an ion of each can pick up the same raw peak.
    fn better_competitors<T: DIADataTrait>(
        &self,
        dia_data: &T,
        peaks: &[CandidatePeak],
        c: usize,
        mass_tolerance: f32,
    ) -> Vec<usize> {
        let peak = &peaks[c];
        let mut competitors = Vec::new();
        for (observation, _) in dia_data.select_observations(peak.precursor_mz, peak.mobility) {
            let Some(candidates) = self.members.get(&observation) else {
                continue;
            };
            let start = candidates
                .partition_point(|&(first, _)| first + self.longest_peak <= peak.first_cycle);
            let stop = candidates.partition_point(|&(first, _)| first < peak.cycle_stop());
            let overlapping = candidates[start..stop].iter().map(|&(_, other)| other);
            competitors.extend(overlapping.filter(|&other| {
                other < c
                    && peaks[other].cycle_stop() > peak.first_cycle
                    && share_an_ion(&peak.ions.mz, &peaks[other].ions.mz, mass_tolerance)
            }));
        }
        competitors.sort_unstable();
        competitors.dedup();
        competitors
    }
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

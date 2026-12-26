//! Finds how much of the signal of each candidate is its own. `DOCS.md` gives the model and an example.

use rayon::prelude::*;

use super::fit::NoiseModel;
use super::ion_index::IonIndex;
use super::signal::{LibraryIons, PeakWindow};
use crate::isotope::IsotopeOffset;
use crate::kernel::FWHM_PER_SIGMA;
use crate::traits::{DIADataTrait, MobilityFilter};

/// The quadrupole isolates the isotopes of a precursor too, so its fragments are also in the windows that hold its
/// first isotopes.
const LAST_ISOTOPE: IsotopeOffset = 2;
/// The detection limit is this percentile of the raw peaks that the candidates pick up. The faintest peaks of a run are
/// at its detection limit, and the percentile does not depend on a single peak.
const DETECTION_LIMIT_PERCENTILE: f64 = 0.05;
/// First bits of an intensity that give its bin in the search for the percentile
const BIN_BITS: u32 = 16;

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

    pub fn window<'a, T: DIADataTrait>(&'a self, dia_data: &'a T) -> PeakWindow<'a, T> {
        PeakWindow {
            dia_data,
            observations: dia_data.select_observations(self.precursor_mz, self.mobility),
            first_cycle: self.first_cycle,
            elution: &self.elution,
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
    let noise = NoiseModel::new(observed_ions(dia_data, peaks).1);
    let index = IonIndex::new(dia_data, peaks, LAST_ISOTOPE, fwhm_mobility, |c| {
        0..peaks[c].ions.mz.len()
    });
    (0..peaks.len())
        .into_par_iter()
        .map(|c| {
            // the tolerance ranges of both ions overlap, so both can pick up the same raw peak
            let matches = index.matches(dia_data, peaks, c, 2.0 * mass_tolerance);
            let mut competitors: Vec<usize> = (matches.iter())
                .map(|found| found.other)
                .filter(|&other| other < c)
                .collect();
            competitors.dedup();
            if competitors.is_empty() {
                return 1.0;
            }
            let columns: Vec<&LibraryIons> = std::iter::once(c)
                .chain(competitors)
                .map(|k| &peaks[k].ions)
                .collect();
            peaks[c]
                .window(dia_data)
                .mixed_spectrum(&columns)
                .own_evidence(&noise)
        })
        .collect()
}

/// The observed intensity of each ion of each candidate, and the intensity below which an ion is not observed.
pub fn observed_ions<T: DIADataTrait + Sync>(
    dia_data: &T,
    peaks: &[CandidatePeak],
) -> (Vec<Vec<f64>>, f64) {
    let (observed, raw): (Vec<Vec<f64>>, Vec<Vec<f32>>) = peaks
        .par_iter()
        .map(|peak| peak.window(dia_data).intensities(&peak.ions))
        .unzip();
    (observed, detection_limit(&raw))
}

/// The percentile `DETECTION_LIMIT_PERCENTILE` of all intensities, 0 without any.
pub fn detection_limit(raw: &[Vec<f32>]) -> f64 {
    // The bits of positive floats have the order of the floats, so the first bits give the bin with the percentile.
    let bin = |intensity: f32| (intensity.to_bits() >> (u32::BITS - BIN_BITS)) as usize;
    let sizes = raw
        .par_iter()
        .with_min_len(raw.len() / rayon::current_num_threads() + 1)
        .fold(
            || vec![0usize; 1 << BIN_BITS],
            |mut sizes, intensities| {
                intensities.iter().for_each(|&x| sizes[bin(x)] += 1);
                sizes
            },
        )
        .reduce_with(|a, b| a.iter().zip(&b).map(|(a, b)| a + b).collect())
        .unwrap_or_default();
    let count: usize = sizes.iter().sum();
    if count == 0 {
        return 0.0;
    }
    let mut rank = ((count - 1) as f64 * DETECTION_LIMIT_PERCENTILE) as usize;
    let mut limit_bin = 0;
    while rank >= sizes[limit_bin] {
        rank -= sizes[limit_bin];
        limit_bin += 1;
    }
    let mut in_bin: Vec<f32> = raw
        .par_iter()
        .flat_map_iter(|intensities| intensities.iter().copied())
        .filter(|&intensity| bin(intensity) == limit_bin)
        .collect();
    let (_, limit, _) = in_bin.select_nth_unstable_by(rank, f32::total_cmp);
    f64::from(*limit)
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

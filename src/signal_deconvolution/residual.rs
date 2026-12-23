//! The run without the signal that known peptides explain, for the scoring of all other candidates.

use rayon::prelude::*;

use super::algorithm::CandidatePeak;
use super::fit::{MixedSpectrum, NoiseModel};
use crate::dia_data::DIAData;
use crate::isotope::{isotope_mz, IsotopeOffset};
use crate::mz_index::MZIndex;
use crate::quadrupole_observation::QuadrupoleObservation;
use crate::traits::DIADataTrait;

/// The quadrupole isolates the isotopes of a precursor too, so its fragments are also in the windows that hold them.
const LAST_ISOTOPE: IsotopeOffset = 2;

/// `dia_data` without the MS2 signal of the peptides `known`. The MS1 scans stay as they are.
///
/// Every spectrum is fitted on its own: the abundances of the known peptides that elute in its cycle minimise the cost
/// of `MixedSpectrum`. An ion then keeps the intensity above `margin` times the fitted one, and its peaks keep their
/// proportions. Peaks without intensity are left out.
pub fn residual_run(
    dia_data: &DIAData,
    known: &[CandidatePeak],
    mass_tolerance: f32,
    detection_limit: f64,
    margin: f64,
) -> DIAData {
    let noise = NoiseModel::new(detection_limit);
    let mut members: Vec<Vec<usize>> = vec![Vec::new(); dia_data.quadrupole_observations.len()];
    for (k, peak) in known.iter().enumerate() {
        let mut observations: Vec<usize> = (0..=LAST_ISOTOPE)
            .map(|isotope| isotope_mz(peak.precursor_mz, peak.precursor_charge, isotope))
            .flat_map(|mz| dia_data.select_observations(mz, peak.mobility))
            .map(|(observation, ())| observation)
            .collect();
        observations.sort_unstable();
        observations.dedup();
        for observation in observations {
            members[observation].push(k);
        }
    }
    let quadrupole_observations = dia_data
        .quadrupole_observations
        .par_iter()
        .zip(&members)
        .map(|(observation, members)| {
            residual_observation(
                observation,
                dia_data.mz_index(),
                known,
                members,
                mass_tolerance,
                &noise,
                margin,
            )
        })
        .collect();
    DIAData {
        rt_index: dia_data.rt_index.clone(),
        quadrupole_observations,
        rt_values: dia_data.rt_values.clone(),
        cycle: dia_data.cycle.clone(),
        ms1: dia_data.ms1.clone(),
    }
}

fn residual_observation(
    observation: &QuadrupoleObservation,
    mz_index: &MZIndex,
    known: &[CandidatePeak],
    members: &[usize],
    mass_tolerance: f32,
    noise: &NoiseModel,
    margin: f64,
) -> QuadrupoleObservation {
    let mut in_cycle: Vec<Vec<usize>> = vec![Vec::new(); observation.num_cycles];
    for &k in members {
        let peak = &known[k];
        let stop = peak.cycle_stop().min(observation.num_cycles);
        for cycle_members in &mut in_cycle[peak.first_cycle.min(stop)..stop] {
            cycle_members.push(k);
        }
    }
    let mut intensities = observation.intensities.clone();
    for (cycle, cycle_members) in in_cycle.iter().enumerate() {
        if cycle_members.is_empty() {
            continue;
        }
        let spectrum = CycleSpectrum::new(
            observation,
            mz_index,
            known,
            cycle_members,
            cycle,
            mass_tolerance,
        );
        for (peaks, observed, fitted) in spectrum.fitted_rows(noise) {
            if observed > 0.0 {
                let kept = ((observed - margin * fitted) / observed).max(0.0) as f32;
                for peak in peaks {
                    intensities[peak] *= kept;
                }
            }
        }
    }
    without_empty_peaks(observation, &intensities)
}

/// The ions of the known peptides in one spectrum. A row is one ion signal with the positions of its raw peaks.
struct CycleSpectrum {
    row_peaks: Vec<Vec<usize>>,
    observed: Vec<f64>,
    library: Vec<f64>,
    num_columns: usize,
}

impl CycleSpectrum {
    fn new(
        observation: &QuadrupoleObservation,
        mz_index: &MZIndex,
        known: &[CandidatePeak],
        members: &[usize],
        cycle: usize,
        mass_tolerance: f32,
    ) -> Self {
        let mut ions: Vec<(f32, f32, usize)> = members
            .iter()
            .enumerate()
            .flat_map(|(column, &k)| {
                let ions = &known[k].ions;
                let mz_and_intensity = ions.mz.iter().zip(&ions.intensity);
                mz_and_intensity.map(move |(&mz, &intensity)| (mz, intensity, column))
            })
            .collect();
        ions.sort_by(|a, b| a.0.total_cmp(&b.0));

        let num_columns = members.len();
        let mut row_peaks: Vec<Vec<usize>> = Vec::with_capacity(ions.len());
        let mut observed: Vec<f64> = Vec::with_capacity(ions.len());
        let mut library: Vec<f64> = Vec::with_capacity(ions.len() * num_columns);
        // The raw peaks are sorted by m/z, so an ion shares a peak with the rows before only if it starts at or before
        // the last peak they use.
        let mut next_free = 0;
        for (mz, intensity, column) in ions {
            let peaks =
                observation.peaks_in_cycle(mz_index.tolerance_range(mz, mass_tolerance), cycle);
            let is_shared = peaks.first().is_some_and(|&first| first < next_free);
            if !is_shared {
                row_peaks.push(Vec::new());
                observed.push(0.0);
                library.resize(library.len() + num_columns, 0.0);
            }
            // A row without signal can follow the row whose peak is shared, so the shared row is the last with a peak.
            let row = if is_shared {
                row_peaks
                    .iter()
                    .rposition(|peaks| !peaks.is_empty())
                    .expect("a shared peak belongs to a row")
            } else {
                row_peaks.len() - 1
            };
            library[row * num_columns + column] += f64::from(intensity);
            for peak in peaks {
                if peak >= next_free {
                    row_peaks[row].push(peak);
                    observed[row] += f64::from(observation.intensities[peak]);
                    next_free = peak + 1;
                }
            }
        }
        Self {
            row_peaks,
            observed,
            library,
            num_columns,
        }
    }

    /// The raw peaks, the observed and the fitted intensity of each row.
    fn fitted_rows(self, noise: &NoiseModel) -> impl Iterator<Item = (Vec<usize>, f64, f64)> {
        let fitted = MixedSpectrum::new(self.observed.clone(), self.library, self.num_columns)
            .fitted_intensities(noise);
        self.row_peaks
            .into_iter()
            .zip(self.observed)
            .zip(fitted)
            .map(|((peaks, observed), fitted)| (peaks, observed, fitted))
    }
}

/// `observation` with the given `intensities`, without the peaks that have none.
fn without_empty_peaks(
    observation: &QuadrupoleObservation,
    intensities: &[f32],
) -> QuadrupoleObservation {
    let num_indices = observation.slice_starts.len() - 1;
    let num_peaks = intensities.iter().filter(|&&x| x > 0.0).count();
    let mut residual = QuadrupoleObservation::new_with_capacity(
        observation.isolation_window,
        observation.num_cycles,
        num_indices,
        num_peaks,
    );
    for limits in observation.slice_starts.windows(2) {
        for peak in limits[0] as usize..limits[1] as usize {
            if intensities[peak] > 0.0 {
                residual.add_peak_data(observation.cycle_indices[peak], intensities[peak]);
            }
        }
        residual.finalize_slice();
    }
    residual
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::signal_deconvolution::signal::LibraryIons;
    use crate::traits::MobilityFilter;

    const TOLERANCE: f32 = 10.0;

    fn peptide(ions: &[(f32, f32)], cycles: std::ops::Range<usize>) -> CandidatePeak {
        CandidatePeak {
            precursor_mz: 500.0,
            precursor_charge: 2,
            mobility: MobilityFilter::Any,
            first_cycle: cycles.start,
            elution: vec![1.0; cycles.len()],
            ions: LibraryIons {
                mz: ions.iter().map(|ion| ion.0).collect(),
                intensity: ions.iter().map(|ion| ion.1).collect(),
            },
        }
    }

    fn total_at(run: &DIAData, mz: f32, cycle: usize) -> f32 {
        let observation = &run.quadrupole_observations[0];
        observation
            .peaks_in_cycle(run.mz_index().tolerance_range(mz, TOLERANCE), cycle)
            .iter()
            .map(|&peak| observation.intensities[peak])
            .sum()
    }

    #[test]
    fn test_removes_known_signal_and_keeps_the_rest() {
        // the known peptide has the ions 300, 400, 600 at 1000, 2000, 3000; 400 holds 5000 of another peptide too
        let spectrum = vec![
            (300.0, 1000.0),
            (400.0, 7000.0),
            (600.0, 3000.0),
            (700.0, 5000.0),
        ];
        let run = DIAData::from_spectra(
            &[[499.0, 502.0]],
            &[
                (1.0, spectrum.clone()),
                (2.0, spectrum.clone()),
                (3.0, spectrum),
            ],
        );
        let known = [peptide(&[(300.0, 1.0), (400.0, 2.0), (600.0, 3.0)], 0..2)];
        let residual = residual_run(&run, &known, TOLERANCE, 10.0, 1.0);
        for cycle in 0..2 {
            assert!(total_at(&residual, 300.0, cycle) < 200.0);
            assert!(total_at(&residual, 600.0, cycle) < 600.0);
            let shared = total_at(&residual, 400.0, cycle);
            assert!((4000.0..5500.0).contains(&shared), "shared ion {shared}");
            assert_eq!(total_at(&residual, 700.0, cycle), 5000.0);
        }
        // the peptide does not elute in the last cycle
        for (mz, intensity) in [(300.0, 1000.0), (400.0, 7000.0), (600.0, 3000.0)] {
            assert_eq!(total_at(&residual, mz, 2), intensity);
        }
    }

    #[test]
    fn test_without_known_peptides_nothing_changes() {
        let run = DIAData::from_spectra(&[[499.0, 502.0]], &[(1.0, vec![(300.0, 1000.0)])]);
        let residual = residual_run(&run, &[], TOLERANCE, 10.0, 1.0);
        assert_eq!(
            residual.quadrupole_observations[0].intensities,
            run.quadrupole_observations[0].intensities
        );
        assert_eq!(
            residual.quadrupole_observations[0].slice_starts,
            run.quadrupole_observations[0].slice_starts
        );
    }
}

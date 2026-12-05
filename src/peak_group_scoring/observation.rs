//! What the feature blocks read of one candidate: its fragment XICs and their agreement with the median profile.
//!
//! The candidates of one precursor share a `PrecursorContext`. One `PeakGroupObservation` holds the buffers for one
//! candidate after the other, so that a scored candidate needs no new memory.

use std::ops::Range;

use numpy::ndarray::{ArrayView1, ArrayView2};

use crate::candidate::Candidate;
use crate::isotope::{isotope_mz, MMINUS1, MPLUS1};
use crate::peak_group_scoring::fragment_isotope::counts_for_isotope_features;
use crate::peak_group_scoring::ion_coverage::IonCoverageLibrary;
use crate::peak_group_scoring::utils::calculate_correlation_safe;
use crate::precursor::Precursor;
use crate::traits::{DIADataTrait, QuadrupoleObservationTrait};
use crate::utils::create_ranked_mask;

/// Number of fragments of highest library intensity that `num_over_0_rank_0_5` counts
const NUM_TOP_LIBRARY_FRAGMENTS: usize = 6;
/// Cycles on each side of the center cycle whose mean intensity normalizes an XIC
const CENTER_DILATIONS: usize = 1;

/// What the candidates of one precursor share: the scored fragments and where their peaks are in the raw data.
pub struct PrecursorContext {
    pub precursor: Precursor,
    /// isotope eligibility of each fragment (see `isotope_eligible_fragments`), None without isotope XICs
    pub isotope_eligible: Option<Vec<bool>>,
    /// the quadrupole observations the XICs are extracted from: all whose isolation window contains the precursor
    /// m/z, so more than one where isolation windows overlap
    pub quadrupole_observation_indices: Vec<usize>,
    /// what the ion-coverage block reads of the library intensities
    pub ion_coverage_library: IonCoverageLibrary,
    /// the 6 fragments of highest library intensity
    pub is_top_library_fragment: Vec<bool>,
    /// m/z indices of the monoisotopic peak of each fragment
    monoisotopic_mz_indices: Vec<Range<usize>>,
    /// m/z indices of the M+1 peak of each isotope-eligible fragment, empty for the other fragments
    mplus1_mz_indices: Vec<Range<usize>>,
    /// tolerance of the XICs in ppm
    mass_tolerance: f32,
}

impl PrecursorContext {
    /// The context of `precursor`.
    ///
    /// With `isotope_eligible` (one value per fragment), the observations also hold the M+1 and M-1 XICs of the
    /// fragments, and the M+1 XIC of each eligible fragment adds to its fragment XIC. The M+1 peak carries a large
    /// part of a fragment's signal, so weak fragments give more signal.
    pub fn new<T: DIADataTrait>(
        dia_data: &T,
        precursor: Precursor,
        isotope_eligible: Option<Vec<bool>>,
        mass_tolerance: f32,
        top_k_fragments: usize,
    ) -> Self {
        let num_fragments = precursor.fragment_mz.len();
        let is_eligible = |i: usize| {
            isotope_eligible
                .as_ref()
                .is_some_and(|eligible| eligible[i])
        };
        let mplus1_mz = (0..num_fragments).filter(|&i| is_eligible(i)).map(|i| {
            isotope_mz(
                precursor.fragment_mz[i],
                precursor.fragment_charge[i],
                MPLUS1,
            )
        });
        let peak_mz: Vec<f32> = precursor
            .fragment_mz
            .iter()
            .copied()
            .chain(mplus1_mz)
            .collect();
        let mut peak_mz_indices = dia_data
            .mz_index()
            .tolerance_ranges(&peak_mz, mass_tolerance);

        let quadrupole_observation_indices = dia_data.get_valid_observations(precursor.mz);
        for &obs_idx in &quadrupole_observation_indices {
            dia_data.quadrupole_observations()[obs_idx].prefetch_peaks(&peak_mz_indices);
        }

        let mut mplus1_peaks = peak_mz_indices.split_off(num_fragments).into_iter();
        let mplus1_mz_indices = (0..num_fragments)
            .map(|i| match is_eligible(i) {
                true => mplus1_peaks
                    .next()
                    .expect("one M+1 peak per eligible fragment"),
                false => 0..0,
            })
            .collect();
        Self {
            ion_coverage_library: IonCoverageLibrary::new(
                &precursor.fragment_intensity,
                &precursor.fragment_type,
                &precursor.fragment_number,
                &precursor.fragment_charge,
                top_k_fragments,
            ),
            is_top_library_fragment: create_ranked_mask(
                &precursor.fragment_intensity,
                0,
                NUM_TOP_LIBRARY_FRAGMENTS,
            ),
            quadrupole_observation_indices,
            monoisotopic_mz_indices: peak_mz_indices,
            mplus1_mz_indices,
            mass_tolerance,
            isotope_eligible,
            precursor,
        }
    }
}

/// The isotope XICs of a candidate's fragments: fragments x cycles each.
pub struct IsotopeXics<'a> {
    /// isotope eligibility of each fragment (see `isotope_eligible_fragments`)
    pub eligible: &'a [bool],
    /// M+1 XICs of the isotope-eligible fragments, zero in the other rows
    pub mplus1: ArrayView2<'a, f32>,
    /// M-1 XICs of the isotope-eligible fragments that co-elute and have a monoisotopic signal, zero in the other
    /// rows. Only the M-1 XICs of these fragments count in the isotope features.
    pub mminus1: ArrayView2<'a, f32>,
    /// monoisotopic fragment XICs
    pub monoisotopic: ArrayView2<'a, f32>,
    /// monoisotopic intensity per fragment, summed over the candidate's cycles
    pub monoisotopic_intensities: &'a [f32],
}

/// The observation of one candidate. `observe` replaces it with the observation of the next candidate.
#[derive(Default)]
pub struct PeakGroupObservation {
    num_fragments: usize,
    num_cycles: usize,
    has_isotope_xics: bool,
    /// fragment XICs, row by row. With isotope XICs, the M+1 XIC of each isotope-eligible fragment is added to its
    /// monoisotopic XIC.
    xic: Vec<f32>,
    /// the XICs of the isotope peaks, row by row. An observation without isotope XICs does not set them.
    monoisotopic_xic: Vec<f32>,
    mplus1_xic: Vec<f32>,
    mminus1_xic: Vec<f32>,
    /// each XIC divided by its mean intensity around the center cycle, row by row
    normalized_xic: Vec<f32>,
    /// the values of one cycle of `normalized_xic`, in ascending order
    sorted_cycle: Vec<f32>,
    /// the fragments with an M-1 XIC and the m/z of their M-1 peaks
    mminus1_rows: Vec<usize>,
    mminus1_mz: Vec<f32>,
    /// median of the normalized XICs
    pub median_profile: Vec<f32>,
    /// median of the normalized XICs with signal
    pub median_profile_filtered: Vec<f32>,
    /// number of fragment XICs with signal
    pub num_profiles_filtered: usize,
    /// correlation of each normalized XIC with `median_profile_filtered`
    pub correlations: Vec<f32>,
    /// observed intensity per fragment, summed over the candidate's cycles
    pub observation_intensities: Vec<f32>,
    /// observed intensity > 0 per fragment
    pub matched_mask: Vec<bool>,
    /// monoisotopic intensity per fragment, summed over the candidate's cycles
    pub monoisotopic_intensities: Vec<f32>,
    /// monoisotopic intensity > 0 per fragment
    pub has_mass_error: Vec<bool>,
    /// intensity-weighted mean mass error of the monoisotopic peaks of each fragment in ppm, 0 without signal
    pub mass_errors: Vec<f32>,
}

impl PeakGroupObservation {
    /// Observes `candidate`, a candidate of the precursor of `context`.
    pub fn observe<T: DIADataTrait>(
        &mut self,
        dia_data: &T,
        context: &PrecursorContext,
        candidate: &Candidate,
    ) {
        let precursor = &context.precursor;
        self.num_fragments = precursor.fragment_mz.len();
        self.num_cycles = candidate.cycle_stop - candidate.cycle_start;
        self.has_isotope_xics = context.isotope_eligible.is_some();
        let size = self.num_fragments * self.num_cycles;

        self.extract_monoisotopic(dia_data, context, candidate);
        if self.has_isotope_xics {
            reset(&mut self.mplus1_xic, size);
            extract_rows(
                dia_data,
                context,
                candidate,
                &context.mplus1_mz_indices,
                &mut self.mplus1_xic,
            );
            self.monoisotopic_xic.clear();
            self.monoisotopic_xic.extend_from_slice(&self.xic);
            for (summed, &mplus1) in self.xic.iter_mut().zip(&self.mplus1_xic) {
                *summed += mplus1;
            }
        }

        self.set_profiles();

        if let Some(eligible) = &context.isotope_eligible {
            reset(&mut self.mminus1_xic, size);
            // Few fragments of a candidate get an M-1 XIC, so their m/z indices are not held in the context.
            self.mminus1_rows.clear();
            self.mminus1_mz.clear();
            for i in 0..self.num_fragments {
                if counts_for_isotope_features(
                    eligible[i],
                    self.correlations[i],
                    self.monoisotopic_intensities[i],
                ) {
                    self.mminus1_rows.push(i);
                    self.mminus1_mz.push(isotope_mz(
                        precursor.fragment_mz[i],
                        precursor.fragment_charge[i],
                        MMINUS1,
                    ));
                }
            }
            let mminus1_mz_indices = dia_data
                .mz_index()
                .tolerance_ranges(&self.mminus1_mz, context.mass_tolerance);
            for &obs_idx in &context.quadrupole_observation_indices {
                dia_data.quadrupole_observations()[obs_idx].prefetch_peaks(&mminus1_mz_indices);
            }
            let num_cycles = self.num_cycles;
            for (&i, mz_indices) in self.mminus1_rows.iter().zip(mminus1_mz_indices) {
                extract_row(
                    dia_data,
                    context,
                    candidate,
                    mz_indices,
                    &mut self.mminus1_xic[i * num_cycles..(i + 1) * num_cycles],
                );
            }
        }
    }

    /// The fragment XICs: fragments x cycles. With isotope XICs, the M+1 XIC of each isotope-eligible fragment is
    /// added to its monoisotopic XIC.
    pub fn xic(&self) -> ArrayView2<'_, f32> {
        self.view(&self.xic)
    }

    /// The isotope XICs of the candidate that `isotope_eligible` marks, None if the observation has no isotope XICs.
    pub fn isotope_xics<'a>(&'a self, isotope_eligible: &'a [bool]) -> Option<IsotopeXics<'a>> {
        self.has_isotope_xics.then(|| IsotopeXics {
            eligible: isotope_eligible,
            mplus1: self.view(&self.mplus1_xic),
            mminus1: self.view(&self.mminus1_xic),
            monoisotopic: self.view(&self.monoisotopic_xic),
            monoisotopic_intensities: &self.monoisotopic_intensities,
        })
    }

    fn view<'a>(&self, xic: &'a [f32]) -> ArrayView2<'a, f32> {
        ArrayView2::from_shape((self.num_fragments, self.num_cycles), xic)
            .expect("an XIC has one value per fragment and cycle")
    }

    /// Extracts the monoisotopic XICs into `xic` and sets the monoisotopic intensities and the mass errors.
    fn extract_monoisotopic<T: DIADataTrait>(
        &mut self,
        dia_data: &T,
        context: &PrecursorContext,
        candidate: &Candidate,
    ) {
        let num_cycles = self.num_cycles;
        let mz_values = dia_data.mz_index().mz.as_slice().expect("contiguous m/z");
        reset(&mut self.xic, self.num_fragments * num_cycles);
        self.monoisotopic_intensities.clear();
        self.has_mass_error.clear();
        self.mass_errors.clear();

        for (i, mz_indices) in context.monoisotopic_mz_indices.iter().enumerate() {
            let fragment_mz = context.precursor.fragment_mz[i];
            let row = &mut self.xic[i * num_cycles..(i + 1) * num_cycles];
            // The offset from the fragment m/z is exact in f32, the m/z itself is not.
            let mut weighted_offset = 0.0f32;
            for &obs_idx in &context.quadrupole_observation_indices {
                dia_data.quadrupole_observations()[obs_idx].for_each_peak(
                    mz_indices.clone(),
                    candidate.cycle_start,
                    candidate.cycle_stop,
                    |cycle, intensity, mz_idx| {
                        row[cycle] += intensity;
                        weighted_offset += intensity * (mz_values[mz_idx] - fragment_mz);
                    },
                );
            }
            let intensity = ArrayView1::from(&*row).sum();
            self.monoisotopic_intensities.push(intensity);
            self.has_mass_error.push(intensity > 0.0);
            self.mass_errors.push(if intensity > 0.0 {
                weighted_offset / intensity / fragment_mz * 1e6
            } else {
                0.0
            });
        }
    }

    /// Sets the median profiles, the correlations and the observed intensities from `xic`.
    fn set_profiles(&mut self) {
        let (num_fragments, num_cycles) = (self.num_fragments, self.num_cycles);
        let center = num_cycles / 2;
        let center_cycles = center.saturating_sub(CENTER_DILATIONS)
            ..(center + CENTER_DILATIONS + 1).min(num_cycles);

        reset(&mut self.normalized_xic, num_fragments * num_cycles);
        self.observation_intensities.clear();
        self.matched_mask.clear();
        self.num_profiles_filtered = 0;
        for i in 0..num_fragments {
            let row = &self.xic[i * num_cycles..(i + 1) * num_cycles];
            let intensity = ArrayView1::from(row).sum();
            self.observation_intensities.push(intensity);
            self.matched_mask.push(intensity > 0.0);

            let center_intensity = if center_cycles.is_empty() {
                0.0
            } else {
                row[center_cycles.clone()].iter().sum::<f32>() / center_cycles.len() as f32
            };
            if center_intensity > 0.0 {
                self.num_profiles_filtered += 1;
                for (normalized, &value) in self.normalized_xic
                    [i * num_cycles..(i + 1) * num_cycles]
                    .iter_mut()
                    .zip(row)
                {
                    *normalized = value / center_intensity;
                }
            }
        }

        // A normalized XIC without signal is 0 in every cycle and no value is below 0. Thus the sorted values of a
        // cycle start with the values of the XICs without signal, and the rest are the values of the XICs with signal.
        let num_without_signal = num_fragments - self.num_profiles_filtered;
        self.median_profile.clear();
        self.median_profile_filtered.clear();
        for cycle in 0..num_cycles {
            self.sorted_cycle.clear();
            self.sorted_cycle
                .extend((0..num_fragments).map(|i| self.normalized_xic[i * num_cycles + cycle]));
            self.sorted_cycle.sort_unstable_by(f32::total_cmp);
            self.median_profile
                .push(median_of_sorted(&self.sorted_cycle));
            self.median_profile_filtered
                .push(median_of_sorted(&self.sorted_cycle[num_without_signal..]));
        }

        self.correlations.clear();
        for i in 0..num_fragments {
            self.correlations.push(calculate_correlation_safe(
                &self.median_profile_filtered,
                &self.normalized_xic[i * num_cycles..(i + 1) * num_cycles],
            ));
        }
    }
}

/// Sets `values` to `len` zeros.
fn reset(values: &mut Vec<f32>, len: usize) {
    values.clear();
    values.resize(len, 0.0);
}

/// Median of ascending `values`, 0 without values.
fn median_of_sorted(values: &[f32]) -> f32 {
    let mid = values.len() / 2;
    if values.is_empty() {
        0.0
    } else if values.len().is_multiple_of(2) {
        (values[mid - 1] + values[mid]) / 2.0
    } else {
        values[mid]
    }
}

/// Adds the XIC of the m/z indices `mz_indices` in the cycles of `candidate` to `row`.
fn extract_row<T: DIADataTrait>(
    dia_data: &T,
    context: &PrecursorContext,
    candidate: &Candidate,
    mz_indices: Range<usize>,
    row: &mut [f32],
) {
    if mz_indices.is_empty() {
        return;
    }
    for &obs_idx in &context.quadrupole_observation_indices {
        dia_data.quadrupole_observations()[obs_idx].for_each_peak(
            mz_indices.clone(),
            candidate.cycle_start,
            candidate.cycle_stop,
            |cycle, intensity, _| row[cycle] += intensity,
        );
    }
}

/// Adds the XIC of each fragment's m/z indices in the cycles of `candidate` to its row of `xic`.
fn extract_rows<T: DIADataTrait>(
    dia_data: &T,
    context: &PrecursorContext,
    candidate: &Candidate,
    mz_indices: &[Range<usize>],
    xic: &mut [f32],
) {
    let num_cycles = candidate.cycle_stop - candidate.cycle_start;
    for (i, mz_indices) in mz_indices.iter().enumerate() {
        extract_row(
            dia_data,
            context,
            candidate,
            mz_indices.clone(),
            &mut xic[i * num_cycles..(i + 1) * num_cycles],
        );
    }
}

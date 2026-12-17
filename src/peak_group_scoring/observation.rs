//! What the feature blocks read of one candidate: its fragment XICs and their agreement with the median profile,
//! and the MS1, detection and context slices of the blocks that need them. Everything is extracted here, once per
//! candidate; the blocks read the observation only.
//!
//! The candidates of one precursor share a `PrecursorContext`. One `PeakGroupObservation` holds the buffers for one
//! candidate after the other, so that the fragment XICs of a scored candidate need no new memory.

use std::ops::Range;

use numpy::ndarray::{s, Array2, ArrayView1, ArrayView2};

use crate::candidate::Candidate;
use crate::dia_data::Ms1Data;
use crate::isolation::{
    matched_filter, IsolatedPrecursor, IsolationWindows, SignalRow, Transmission, OWN_WINDOW,
};
use crate::isotope::{isotope_mz, MMINUS1, MONOISOTOPIC, MPLUS1};
use crate::mz_index::MZIndex;
use crate::packed_observation::{add_peak_with_mz, PackedObservation};
use crate::peak_group_scoring::apex_coincidence::{cycle_range, fwhm_cycles, half_width};
use crate::peak_group_scoring::detection::shadow::shadow_mz;
use crate::peak_group_scoring::detection::window;
use crate::peak_group_scoring::feature_set::FeatureBlockId;
use crate::peak_group_scoring::fragment_isotope::counts_for_isotope_features;
use crate::peak_group_scoring::ion_coverage::IonCoverageLibrary;
use crate::peak_group_scoring::ms1::accuracy::ACCURATE_PPM;
use crate::peak_group_scoring::ms1::{isotope_trace_mz, ISOTOPES_BELOW};
use crate::peak_group_scoring::utils::calculate_correlation_safe;
use crate::peak_group_scoring::ScoringParameters;
use crate::precursor::{Precursor, PrecursorIsotopes};
use crate::rt_index::RTIndex;
use crate::tims_dia_data::{TimsDIAData, TimsQuadrupoleObservation};
use crate::traits::{
    DIADataTrait, MobilityFilter, QuadrupoleObservationTrait, SelectedObservation,
};
use crate::utils::create_ranked_mask;

/// Number of fragments of highest library intensity that `num_over_0_rank_0_5` counts
const NUM_TOP_LIBRARY_FRAGMENTS: usize = 6;
/// Cycles on each side of the center cycle whose mean intensity normalizes an XIC
const CENTER_DILATIONS: usize = 1;

/// What the candidates of one precursor share: the scored fragments and where their peaks are in the raw data.
pub struct PrecursorContext<'a, T: DIADataTrait> {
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
    /// each of `quadrupole_observation_indices` with its scan restriction for the precursor's mobility
    observations: Vec<SelectedObservation<T>>,
    /// m/z indices of the monoisotopic peak of each fragment
    monoisotopic_mz_indices: Vec<Range<usize>>,
    /// m/z indices of the M+1 peak of each isotope-eligible fragment, empty for the other fragments
    mplus1_mz_indices: Vec<Range<usize>>,
    /// tolerance of the XICs in ppm
    mass_tolerance: f32,
    /// None without the isolation windows or if the precursor charge is unknown: then only the own window is scored
    isolation: Option<PrecursorIsolation<'a, T>>,
}

/// The isolation of the precursor of a `PrecursorContext` and what its candidates share of it.
struct PrecursorIsolation<'a, T: DIADataTrait> {
    isolated: IsolatedPrecursor<'a, T>,
    /// the signal rows of the fragments (see `IsolatedPrecursor::signal_rows`)
    rows: Vec<SignalRow>,
    /// whether the observations of the own window are those of the context, so that the XICs of the own window
    /// extracted for the candidate are not extracted again
    own_window_extracted: bool,
    /// the weight of each quadrupole observation in the summed fragment XICs (see
    /// `IsolatedPrecursor::observation_weights`), for the window share
    observation_weights: Vec<(usize, f32)>,
    /// expected M+1 / M0 ratio of each fragment in the scans of the own window, empty without isotope XICs
    own_window_mplus1_ratio: Vec<f32>,
}

impl<'a, T: DIADataTrait> PrecursorContext<'a, T> {
    /// The context of `precursor`, with the mass tolerance, mobility tolerance and number of scored fragments of
    /// `params`.
    ///
    /// With `isotope_eligible` (one value per fragment), the observations also hold the M+1 and M-1 XICs of the
    /// fragments, and the M+1 XIC of each eligible fragment adds to its fragment XIC. The M+1 peak carries a large
    /// part of a fragment's signal, so weak fragments give more signal.
    ///
    /// With `isolation_windows`, each fragment XIC of a candidate's cycles is the matched-filter estimate over all
    /// isolation windows and isotope peaks of the fragment (see `crate::isolation`), in units of the monoisotopic
    /// signal of the fully transmitted precursor, so that it compares directly with the library intensity. The
    /// isotope features still read the XICs of the own window, with the expected M+1 ratio of the own window, and so
    /// do the detection and apex-coincidence blocks.
    pub fn new(
        dia_data: &T,
        precursor: Precursor,
        isotope_eligible: Option<Vec<bool>>,
        params: &ScoringParameters,
        isolation_windows: Option<&'a IsolationWindows<T>>,
    ) -> Self {
        let mass_tolerance = params.mass_tolerance;
        let mz_index = dia_data.mz_index();
        let monoisotopic_mz_indices = precursor
            .fragment_mz
            .iter()
            .map(|&mz| mz_index.tolerance_range(mz, mass_tolerance))
            .collect();
        let mplus1_mz_indices = (0..precursor.fragment_mz.len())
            .map(|i| {
                match isotope_eligible
                    .as_ref()
                    .is_some_and(|eligible| eligible[i])
                {
                    true => mz_index.tolerance_range(
                        isotope_mz(
                            precursor.fragment_mz[i],
                            precursor.fragment_charge[i],
                            MPLUS1,
                        ),
                        mass_tolerance,
                    ),
                    false => 0..0,
                }
            })
            .collect();
        let observations = dia_data.select_observations(
            precursor.mz,
            precursor.mobility_filter(params.mobility_tolerance),
        );
        let isolation = isolation_windows
            .and_then(|windows| {
                windows.isolate(precursor.mz, precursor.charge, &Transmission::default())
            })
            .map(|isolated| {
                let (eligible, max_isotope) = isotope_eligible
                    .as_deref()
                    .map_or((&[][..], MONOISOTOPIC), |eligible| (eligible, MPLUS1));
                let rows = isolated.signal_rows(&precursor, eligible, max_isotope);
                let own_window_mplus1_ratio = match isotope_eligible {
                    Some(_) => (0..precursor.fragment_mz.len())
                        .map(|i| {
                            isolated.own_window_mplus1_ratio(
                                precursor.fragment_mz[i],
                                precursor.fragment_charge[i],
                            )
                        })
                        .collect(),
                    None => Vec::new(),
                };
                PrecursorIsolation {
                    own_window_extracted: observations == isolated.windows[OWN_WINDOW].observations,
                    observation_weights: isolated
                        .observation_weights(&rows, precursor.fragment_mz.len()),
                    own_window_mplus1_ratio,
                    rows,
                    isolated,
                }
            });
        Self {
            ion_coverage_library: IonCoverageLibrary::new(
                &precursor.fragment_intensity,
                &precursor.fragment_type,
                &precursor.fragment_number,
                &precursor.fragment_charge,
                params.top_k_fragments,
            ),
            is_top_library_fragment: create_ranked_mask(
                &precursor.fragment_intensity,
                0,
                NUM_TOP_LIBRARY_FRAGMENTS,
            ),
            quadrupole_observation_indices: observations.iter().map(|&(idx, _)| idx).collect(),
            observations,
            monoisotopic_mz_indices,
            mplus1_mz_indices,
            mass_tolerance,
            isotope_eligible,
            isolation,
            precursor,
        }
    }

    /// The quadrupole observations of the precursor, each with its scan restriction.
    pub fn observations(&self) -> &[SelectedObservation<T>] {
        &self.observations
    }

    /// With the isolation windows: the weight of each quadrupole observation in the summed fragment XICs (see
    /// `IsolatedPrecursor::observation_weights`), for the window share.
    pub fn observation_weights(&self) -> Option<&[(usize, f32)]> {
        self.isolation
            .as_ref()
            .map(|isolation| isolation.observation_weights.as_slice())
    }

    /// Calls `add_peak(cycle - cycle_start, intensity, mz_idx)` for every peak of the m/z indices `mz_indices` in the
    /// cycles `cycle_start..cycle_stop`, in all quadrupole observations of the precursor.
    fn for_each_peak(
        &self,
        dia_data: &T,
        cycle_start: usize,
        cycle_stop: usize,
        mz_indices: &Range<usize>,
        mut add_peak: impl FnMut(usize, f32, usize),
    ) {
        for (obs_idx, scan_filter) in &self.observations {
            dia_data.quadrupole_observations()[*obs_idx].for_each_peak(
                scan_filter,
                mz_indices.clone(),
                cycle_start,
                cycle_stop,
                &mut add_peak,
            );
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
    /// expected M+1 / M0 ratio per fragment in the scans of the XICs; None: the ratio of the fragment alone
    pub mplus1_ratio: Option<&'a [f32]>,
}

/// The fragment XICs of a candidate over a cycle range around it.
pub struct ContextXic {
    /// fragment XICs: fragments x cycles, summed like `PeakGroupObservation::xic`
    pub dense_xic: Array2<f32>,
    /// the cycle of the first column
    pub cycle_start: usize,
}

/// The observation of one candidate. `observe` replaces it with the observation of the next candidate.
#[derive(Default)]
pub struct PeakGroupObservation {
    num_fragments: usize,
    num_cycles: usize,
    has_isotope_xics: bool,
    /// the cycles the XICs are extracted over: the candidate's cycles and the cycles of the detection and context
    /// slices
    window_start: usize,
    window_cycles: usize,
    /// monoisotopic fragment XICs over the window, row by row
    window_xic: Vec<f32>,
    /// M+1 XICs of the isotope-eligible fragments over the window, row by row. An observation without isotope XICs
    /// does not set them.
    window_mplus1_xic: Vec<f32>,
    /// fragment XICs, row by row (see `xic`)
    xic: Vec<f32>,
    /// monoisotopic fragment XICs, row by row. Only an observation with isotope XICs or the isolation windows sets
    /// them.
    monoisotopic_xic: Vec<f32>,
    /// the XICs of the isotope peaks, row by row. An observation without isotope XICs does not set them.
    mplus1_xic: Vec<f32>,
    mminus1_xic: Vec<f32>,
    /// each XIC divided by its mean intensity around the center cycle, row by row
    normalized_xic: Vec<f32>,
    /// the values of one cycle of `normalized_xic`, in ascending order
    sorted_cycle: Vec<f32>,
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
    /// MS1 slice: only with the MS1 or the MS1 apex block in the feature set, and only with MS1 scans and library
    /// isotopes
    pub ms1: Option<Ms1Observation>,
    /// detection slice: only with the detection block in the feature set
    pub detection: Option<DetectionObservation>,
    /// fragment XICs over the cycles of the apex-coincidence block (`apex_coincidence::cycle_range`): only with that
    /// block in the feature set
    pub context_xic: Option<ContextXic>,
}

impl PeakGroupObservation {
    /// Observes `candidate`, a candidate of the precursor of `context`, for the blocks of `params.feature_set`.
    ///
    /// With the detection block, the fragment XICs are extracted over the detection window (`detection::window`,
    /// which holds the candidate's cycles) too, and the candidate's cycles are copied out of it, so the other blocks
    /// see the same XICs as without it; the detection block reads the monoisotopic XICs of the window. With the MS1
    /// or the MS1 apex block, the MS1 slice is extracted from the MS1 scans `ms1` (None: the run has none, or the
    /// library no isotopes) if the precursor has isotopes; the accurate-mass traces only with the MS1 block. With the
    /// apex-coincidence block, the extraction also covers `apex_coincidence::cycle_range` for `params.fwhm_rt`, and
    /// the observation holds the summed fragment XICs of the own window over it.
    pub fn observe<T: DIADataTrait>(
        &mut self,
        dia_data: &T,
        context: &PrecursorContext<T>,
        candidate: &Candidate,
        params: &ScoringParameters,
        ms1: Option<Ms1Source>,
    ) {
        let feature_set = params.feature_set;
        let run_cycles = dia_data.rt_index().rt.len();
        let with_candidate = |(start, stop): (usize, usize)| {
            (
                start.min(candidate.cycle_start),
                stop.max(candidate.cycle_stop),
            )
        };
        let detection_cycles = feature_set
            .has_block(FeatureBlockId::Detection)
            .then(|| with_candidate(window(candidate.cycle_center, run_cycles)));
        let context_cycles = feature_set
            .has_block(FeatureBlockId::ApexCoincidence)
            .then(|| {
                let fwhm_cycles = fwhm_cycles(params.fwhm_rt, dia_data.rt_index().delta_t());
                cycle_range(candidate.cycle_center, half_width(fwhm_cycles), run_cycles)
            });
        let (start, stop) = [detection_cycles, context_cycles]
            .into_iter()
            .flatten()
            .fold(
                (candidate.cycle_start, candidate.cycle_stop),
                |range, other| (range.0.min(other.0), range.1.max(other.1)),
            );

        let precursor = &context.precursor;
        self.num_fragments = precursor.fragment_mz.len();
        self.num_cycles = candidate.cycle_stop - candidate.cycle_start;
        self.window_start = start;
        self.window_cycles = stop - start;
        self.has_isotope_xics = context.isotope_eligible.is_some();
        let size = self.num_fragments * self.num_cycles;
        let candidate_offset = candidate.cycle_start - start;

        self.extract_monoisotopic(dia_data, context, candidate_offset);
        copy_columns(
            &self.window_xic,
            self.window_cycles,
            candidate_offset..candidate_offset + self.num_cycles,
            &mut self.xic,
        );
        if self.has_isotope_xics {
            reset(
                &mut self.window_mplus1_xic,
                self.num_fragments * self.window_cycles,
            );
            for (i, mz_indices) in context.mplus1_mz_indices.iter().enumerate() {
                let row = row_mut(&mut self.window_mplus1_xic, i, self.window_cycles);
                context.for_each_peak(dia_data, start, stop, mz_indices, |cycle, intensity, _| {
                    row[cycle] += intensity
                });
            }
            copy_columns(
                &self.window_mplus1_xic,
                self.window_cycles,
                candidate_offset..candidate_offset + self.num_cycles,
                &mut self.mplus1_xic,
            );
        }
        if self.has_isotope_xics || context.isolation.is_some() {
            self.monoisotopic_xic.clear();
            self.monoisotopic_xic.extend_from_slice(&self.xic);
        }
        match &context.isolation {
            Some(isolation) => {
                let monoisotopic = self.view(&self.monoisotopic_xic);
                let mplus1 = self.has_isotope_xics.then(|| self.view(&self.mplus1_xic));
                let estimate = isolated_xic(
                    dia_data,
                    context,
                    candidate,
                    isolation,
                    monoisotopic,
                    mplus1,
                );
                self.xic.clear();
                self.xic.extend(estimate.iter());
            }
            None if self.has_isotope_xics => {
                for (summed, &mplus1) in self.xic.iter_mut().zip(&self.mplus1_xic) {
                    *summed += mplus1;
                }
            }
            None => {}
        }

        self.set_profiles();

        if let Some(eligible) = &context.isotope_eligible {
            reset(&mut self.mminus1_xic, size);
            // Few fragments of a candidate get an M-1 XIC, so their m/z indices are not held in the context.
            for i in 0..self.num_fragments {
                if !counts_for_isotope_features(
                    eligible[i],
                    self.correlations[i],
                    self.monoisotopic_intensities[i],
                ) {
                    continue;
                }
                let mz_indices = dia_data.mz_index().tolerance_range(
                    isotope_mz(
                        precursor.fragment_mz[i],
                        precursor.fragment_charge[i],
                        MMINUS1,
                    ),
                    context.mass_tolerance,
                );
                let row = row_mut(&mut self.mminus1_xic, i, self.num_cycles);
                context.for_each_peak(
                    dia_data,
                    candidate.cycle_start,
                    candidate.cycle_stop,
                    &mz_indices,
                    |cycle, intensity, _| row[cycle] += intensity,
                );
            }
        }

        self.context_xic = context_cycles.map(|(context_start, context_stop)| {
            let columns = s![.., context_start - start..context_stop - start];
            let monoisotopic = self.window_view(&self.window_xic).slice_move(columns);
            ContextXic {
                dense_xic: if self.has_isotope_xics {
                    &monoisotopic + &self.window_view(&self.window_mplus1_xic).slice(columns)
                } else {
                    monoisotopic.to_owned()
                },
                cycle_start: context_start,
            }
        });

        self.detection = detection_cycles.map(|(detection_start, detection_stop)| {
            // the extraction can be wider for the other blocks; the detection block reads its own window only
            DetectionObservation {
                dense_xic: self
                    .window_view(&self.window_xic)
                    .slice(s![.., detection_start - start..detection_stop - start])
                    .to_owned(),
                apex_col: candidate.cycle_center - detection_start,
                shadow_xic: shadow_xic(dia_data, context, candidate),
            }
        });

        let has_ms1_block = feature_set.has_block(FeatureBlockId::Ms1);
        let has_ms1_apex_block = feature_set.has_block(FeatureBlockId::Ms1Apex);
        self.ms1 = if has_ms1_block || has_ms1_apex_block {
            ms1.zip(precursor.isotopes.as_ref()).map(|(ms1, isotopes)| {
                Ms1Observation::new(
                    ms1,
                    precursor.mz,
                    isotopes,
                    candidate,
                    dia_data.rt_index(),
                    params.ms1_mass_tolerance,
                    precursor.mobility_filter(params.mobility_tolerance),
                    has_ms1_block,
                    has_ms1_apex_block,
                )
            })
        } else {
            None
        };
    }

    /// The fragment XICs: fragments x cycles. With isotope XICs, the M+1 XIC of each isotope-eligible fragment is
    /// added to its monoisotopic XIC. With the isolation windows of the context, the matched-filter estimate of each
    /// fragment (see `PrecursorContext::new`).
    pub fn xic(&self) -> ArrayView2<'_, f32> {
        self.view(&self.xic)
    }

    /// The isotope XICs of the candidate, None if the observation has no isotope XICs. `context` is the context of
    /// the observed candidate.
    pub fn isotope_xics<'a, T: DIADataTrait>(
        &'a self,
        context: &'a PrecursorContext<T>,
    ) -> Option<IsotopeXics<'a>> {
        let eligible = context.isotope_eligible.as_deref()?;
        self.has_isotope_xics.then(|| IsotopeXics {
            eligible,
            mplus1: self.view(&self.mplus1_xic),
            mminus1: self.view(&self.mminus1_xic),
            monoisotopic: self.view(&self.monoisotopic_xic),
            monoisotopic_intensities: &self.monoisotopic_intensities,
            mplus1_ratio: context
                .isolation
                .as_ref()
                .map(|isolation| isolation.own_window_mplus1_ratio.as_slice()),
        })
    }

    fn view<'a>(&self, xic: &'a [f32]) -> ArrayView2<'a, f32> {
        ArrayView2::from_shape((self.num_fragments, self.num_cycles), xic)
            .expect("an XIC has one value per fragment and cycle")
    }

    fn window_view<'a>(&self, xic: &'a [f32]) -> ArrayView2<'a, f32> {
        ArrayView2::from_shape((self.num_fragments, self.window_cycles), xic)
            .expect("a window XIC has one value per fragment and window cycle")
    }

    /// Extracts the monoisotopic XICs over the window into `window_xic` and sets the monoisotopic intensities and the
    /// mass errors of the candidate's cycles, which start at the window column `candidate_offset`.
    fn extract_monoisotopic<T: DIADataTrait>(
        &mut self,
        dia_data: &T,
        context: &PrecursorContext<T>,
        candidate_offset: usize,
    ) {
        let window_cycles = self.window_cycles;
        let candidate_columns = candidate_offset..candidate_offset + self.num_cycles;
        let mz_values = dia_data.mz_index().mz.as_slice().expect("contiguous m/z");
        reset(&mut self.window_xic, self.num_fragments * window_cycles);
        self.monoisotopic_intensities.clear();
        self.has_mass_error.clear();
        self.mass_errors.clear();

        for (i, mz_indices) in context.monoisotopic_mz_indices.iter().enumerate() {
            let fragment_mz = context.precursor.fragment_mz[i];
            let row = row_mut(&mut self.window_xic, i, window_cycles);
            // The offset from the fragment m/z is exact in f32, the m/z itself is not.
            let mut weighted_offset = 0.0f32;
            context.for_each_peak(
                dia_data,
                self.window_start,
                self.window_start + window_cycles,
                mz_indices,
                |cycle, intensity, mz_idx| {
                    row[cycle] += intensity;
                    if candidate_columns.contains(&cycle) {
                        weighted_offset += intensity * (mz_values[mz_idx] - fragment_mz);
                    }
                },
            );
            let intensity = ArrayView1::from(&row[candidate_columns.clone()]).sum();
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

/// Sets `columns_of` to the `columns` of every row of `xic`, an XIC with `num_columns` columns stored row by row.
fn copy_columns(xic: &[f32], num_columns: usize, columns: Range<usize>, columns_of: &mut Vec<f32>) {
    columns_of.clear();
    if num_columns == 0 {
        return;
    }
    for row in xic.chunks_exact(num_columns) {
        columns_of.extend_from_slice(&row[columns.clone()]);
    }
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

/// The row `i` of an XIC with `num_cycles` cycles, stored row by row.
fn row_mut(xic: &mut [f32], i: usize, num_cycles: usize) -> &mut [f32] {
    &mut xic[i * num_cycles..(i + 1) * num_cycles]
}

/// The MS1 slice of one candidate: its isotope XICs over the MS1 scans within the candidate's RT range, from the
/// start of its first cycle up to the start of the cycle after its last. The blocks read the precursor's isotopes from
/// the precursor, not from here.
#[derive(Default)]
pub struct Ms1Observation {
    /// retention time of each MS1 scan of the slice
    pub scan_rt: Vec<f32>,
    /// isotope XICs M-1 .. M+(n-1) (`isotope_trace_mz`) at the MS1 mass tolerance: [isotope, scan]
    pub dense_xic: Array2<f32>,
    /// observed m/z of `dense_xic`: [isotope, scan]
    pub dense_mz: Array2<f32>,
    /// M0 and M+1 at ACCURATE_PPM: [2, scan]; empty with fewer than two library isotopes or without the MS1 block,
    /// which alone reads it
    pub dense_xic_accurate: Array2<f32>,
    /// m/z of the peak closest to M0 at the MS1 mass tolerance in each scan, 0 without a peak: [scan]; empty without
    /// the MS1 apex block, which alone reads it
    pub m0_closest_mz: Vec<f32>,
}

/// The MS1 scans of a run: the MS1 spectra on their own time axis, or the MS1 frames of a timsTOF run, one per
/// cycle, of which only the scans in the precursor's mobility window count.
#[derive(Clone, Copy)]
pub enum Ms1Source<'a> {
    Spectra(&'a Ms1Data),
    Tims(&'a TimsDIAData),
}

/// The MS1 peaks of one candidate's slice.
enum Ms1Peaks<'a> {
    Spectra(&'a PackedObservation),
    Tims(&'a TimsQuadrupoleObservation, Vec<bool>),
}

impl Ms1Peaks<'_> {
    /// `QuadrupoleObservationTrait::for_each_peak` of the slice, with the scan mask on timsTOF data.
    #[inline]
    fn for_each_peak(
        &self,
        mz_indices: Range<usize>,
        start: usize,
        stop: usize,
        add_peak: impl FnMut(usize, f32, usize),
    ) {
        match self {
            Ms1Peaks::Spectra(obs) => QuadrupoleObservationTrait::for_each_peak(
                *obs,
                &(),
                mz_indices,
                start,
                stop,
                add_peak,
            ),
            Ms1Peaks::Tims(obs, mask) => QuadrupoleObservationTrait::for_each_peak(
                *obs, mask, mz_indices, start, stop, add_peak,
            ),
        }
    }
}

impl Ms1Observation {
    /// The isotope XICs of a precursor at `mono_mz` with `isotopes` over the MS1 scans of `candidate`'s cycles
    /// (`rt_index`: the RT of every cycle of the run and the end of the last one), at `ms1_mass_tolerance`; on
    /// timsTOF data, only from the scans within `mobility`. With `accurate`, also M0 and M+1 at ACCURATE_PPM; with
    /// `closest`, also the m/z of the peak closest to M0 in each scan.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        ms1: Ms1Source,
        mono_mz: f32,
        isotopes: &PrecursorIsotopes,
        candidate: &Candidate,
        rt_index: &RTIndex,
        ms1_mass_tolerance: f32,
        mobility: MobilityFilter,
        accurate: bool,
        closest: bool,
    ) -> Self {
        let (peaks, scan_start_idx, scan_stop_idx, all_scan_rt) = match ms1 {
            Ms1Source::Spectra(ms1) => {
                let rt_start = rt_index.rt[candidate.cycle_start];
                // the end of the last cycle, so that the MS1 scans of trailing padding are not read
                let rt_stop = rt_index.cycle_start_rt(candidate.cycle_stop);
                let (start, stop) = ms1.scan_range(rt_start, rt_stop);
                let peaks = Ms1Peaks::Spectra(&ms1.quadrupole_observation);
                (peaks, start, stop, &ms1.rt_values)
            }
            Ms1Source::Tims(tims) => {
                let peaks =
                    Ms1Peaks::Tims(tims.ms1_observation(), tims.mobility_scan_mask(mobility));
                (
                    peaks,
                    candidate.cycle_start,
                    candidate.cycle_stop,
                    &rt_index.rt,
                )
            }
        };
        let n_scans = scan_stop_idx - scan_start_idx;
        let mz_index = MZIndex::global();

        let traces = isotope_trace_mz(mono_mz, isotopes.charge, isotopes.abundance.len());
        let mut dense_xic = Array2::zeros((traces.len(), n_scans));
        let mut dense_mz = Array2::zeros((traces.len(), n_scans));
        for (k, &mz) in traces.iter().enumerate() {
            peaks.for_each_peak(
                mz_index.tolerance_range(mz, ms1_mass_tolerance),
                scan_start_idx,
                scan_stop_idx,
                |scan, intensity, mz_idx| {
                    add_peak_with_mz(
                        &mut dense_xic[[k, scan]],
                        &mut dense_mz[[k, scan]],
                        intensity,
                        mz_index.mz[mz_idx],
                    )
                },
            );
        }

        let accurate_mz = &traces[ISOTOPES_BELOW..(ISOTOPES_BELOW + 2).min(traces.len())];
        let mut dense_xic_accurate = Array2::zeros((0, n_scans));
        if accurate && accurate_mz.len() == 2 {
            dense_xic_accurate = Array2::zeros((2, n_scans));
            for (k, &mz) in accurate_mz.iter().enumerate() {
                peaks.for_each_peak(
                    mz_index.tolerance_range(mz, ACCURATE_PPM),
                    scan_start_idx,
                    scan_stop_idx,
                    |scan, intensity, _| dense_xic_accurate[[k, scan]] += intensity,
                );
            }
        }

        let mut m0_closest_mz = Vec::new();
        if closest {
            let m0_mz = traces[ISOTOPES_BELOW];
            let mut closest_mz = vec![0.0f32; n_scans];
            // Unlike the intensity-weighted m/z of `add_peak_with_mz`, another peak in the tolerance must not shift
            // the closest m/z.
            peaks.for_each_peak(
                mz_index.tolerance_range(m0_mz, ms1_mass_tolerance),
                scan_start_idx,
                scan_stop_idx,
                |scan, intensity, mz_idx| {
                    let actual_mz = mz_index.mz[mz_idx];
                    let current = &mut closest_mz[scan];
                    if intensity > 0.0
                        && (*current == 0.0 || (actual_mz - m0_mz).abs() < (*current - m0_mz).abs())
                    {
                        *current = actual_mz;
                    }
                },
            );
            m0_closest_mz = closest_mz;
        }

        Self {
            scan_rt: all_scan_rt
                .as_slice()
                .expect("an owned Array1 is contiguous")[scan_start_idx..scan_stop_idx]
                .to_vec(),
            dense_xic,
            dense_mz,
            dense_xic_accurate,
            m0_closest_mz,
        }
    }
}

/// The detection slice of one candidate, extracted with its fragment XICs when the feature set has the detection
/// block.
pub struct DetectionObservation {
    /// monoisotopic fragment XICs over `FLANK_MAX` cycles on both sides of the selection apex (`detection::window`),
    /// at least over the candidate's cycles: fragments x cycles
    pub dense_xic: Array2<f32>,
    /// column of the selection apex in `dense_xic`
    pub apex_col: usize,
    /// XICs one 1+ and one 2+ isotope spacing below each fragment (`shadow_mz`) over the candidate's cycles
    pub shadow_xic: Array2<f32>,
}

/// The shadow XICs of `DetectionObservation`.
fn shadow_xic<T: DIADataTrait>(
    dia_data: &T,
    context: &PrecursorContext<T>,
    candidate: &Candidate,
) -> Array2<f32> {
    let traces = shadow_mz(&context.precursor.fragment_mz);
    let mut xic = Array2::zeros((traces.len(), candidate.cycle_stop - candidate.cycle_start));
    for (trace, &mz) in traces.iter().enumerate() {
        let mut row = xic.row_mut(trace);
        context.for_each_peak(
            dia_data,
            candidate.cycle_start,
            candidate.cycle_stop,
            &dia_data
                .mz_index()
                .tolerance_range(mz, context.mass_tolerance),
            |cycle, intensity, _| row[cycle] += intensity,
        );
    }
    xic
}

/// The matched-filter estimate of each fragment over the isolation windows and isotope peaks of the candidate's
/// cycles (see `crate::isolation`). `monoisotopic` and `mplus1` are the XICs of the own window already extracted for
/// the candidate; if the observations of the context are those of the own window, its rows are not extracted again.
fn isolated_xic<'x, T: DIADataTrait>(
    dia_data: &T,
    context: &PrecursorContext<T>,
    candidate: &Candidate,
    isolation: &PrecursorIsolation<T>,
    monoisotopic: ArrayView2<'x, f32>,
    mplus1: Option<ArrayView2<'x, f32>>,
) -> Array2<f32> {
    let rows = &isolation.rows;
    let mut xic = Array2::zeros((rows.len(), monoisotopic.ncols()));
    if isolation.own_window_extracted {
        for (index, row) in rows.iter().enumerate() {
            let source = match (row.window, row.isotope) {
                (OWN_WINDOW, MONOISOTOPIC) => Some(&monoisotopic),
                (OWN_WINDOW, _) => mplus1.as_ref(),
                _ => None,
            };
            if let Some(source) = source {
                xic.row_mut(index).assign(&source.row(row.fragment));
            }
        }
    }
    isolation.isolated.fill_xics(
        dia_data,
        &context.precursor,
        rows,
        (candidate.cycle_start, candidate.cycle_stop),
        context.mass_tolerance,
        &mut xic,
        None,
        |window| !(isolation.own_window_extracted && window == OWN_WINDOW),
    );
    let acquired =
        isolation
            .isolated
            .acquired(dia_data, candidate.cycle_start, candidate.cycle_stop);
    let (_, estimate, _) = matched_filter(
        rows,
        &xic,
        None,
        |row| row.fragment,
        true,
        acquired.as_ref(),
    );
    estimate
}

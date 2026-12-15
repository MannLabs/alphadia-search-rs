use rayon::prelude::*;
use std::time::Instant;

use crate::candidate::{Candidate, CandidateCollection};
use crate::dia_data::DIAData;
use crate::isolation::IsolationWindows;
use crate::isotope::isotope_eligible_fragments;
use crate::peak_group_scoring::apex_coincidence::{
    calculate_apex_coincidence_features, flank_min_distance, fwhm_cycles,
};
use crate::peak_group_scoring::core::calculate_core_features;
use crate::peak_group_scoring::cross_candidate::{
    has_cross_candidate_blocks, set_cross_candidate_features, CrossCandidateInput,
};
use crate::peak_group_scoring::detection::{calculate_detection_features, is_background_sample};
use crate::peak_group_scoring::feature_set::FeatureBlockId;
use crate::peak_group_scoring::features::{CandidateFeature, CandidateFeatureCollection};
use crate::peak_group_scoring::fragment_isotope::calculate_fragment_isotope_features;
use crate::peak_group_scoring::ion_coverage::calculate_ion_coverage_features;
use crate::peak_group_scoring::library_agreement::calculate_library_agreement_features;
use crate::peak_group_scoring::ms1::{
    calculate_ms1_apex_features, calculate_ms1_features, fragment_position, Ms1ApexFeatures,
    Ms1Features,
};
use crate::peak_group_scoring::observation::{Ms1Source, PeakGroupObservation, PrecursorContext};
use crate::peak_group_scoring::scan_context::{distinct_peaks, Peak};
use crate::peak_group_scoring::utils::calculate_fwhm_rt;
use crate::peak_group_scoring::window_share::{
    window_share_entry, window_share_entry_weighted, WindowShareRunInputs,
};
use crate::speclib_flat::ShortIons;
use crate::tims_dia_data::TimsDIAData;
use crate::traits::{DIADataTrait, QuadrupoleObservationTrait};
use crate::SpecLibFlat;

use super::ScoringParameters;

/// Whole-run inputs of the blocks, computed once before the candidates are scored; empty for the blocks that the
/// feature set does not have.
#[derive(Default)]
pub struct RunInputs<'a> {
    /// window-share block: None without the block
    pub window_share: Option<WindowShareRunInputs>,
    /// MS1 and MS1 apex block: the MS1 scans; None without these blocks, without MS1 scans or if the library has no
    /// isotopes, so that the blocks cost nothing then and every candidate gets 0
    pub ms1: Option<Ms1Source<'a>>,
    /// MS1 block: position of each quadrupole observation within the DIA cycle (fraction of the cycle), where the
    /// fine features place the fragment profile; empty without the block
    pub observation_positions: Vec<f32>,
}

impl<'a> RunInputs<'a> {
    pub fn new(dia_data: &'a DIAData, lib: &SpecLibFlat, params: &ScoringParameters) -> Self {
        let feature_set = params.feature_set;
        // the scan-context block reads the window-share entry of each candidate too
        let window_share = (feature_set.has_block(FeatureBlockId::WindowShare)
            || feature_set.has_block(FeatureBlockId::ScanContext))
        .then(|| WindowShareRunInputs::new(dia_data.quadrupole_observations()));
        let has_ms1_block = feature_set.has_block(FeatureBlockId::Ms1);
        let reads_ms1 = has_ms1_block || feature_set.has_block(FeatureBlockId::Ms1Apex);
        let ms1 = dia_data
            .ms1
            .as_ref()
            .filter(|_| reads_ms1 && lib.has_isotopes())
            .map(Ms1Source::Spectra);
        let observation_positions = if has_ms1_block {
            observation_positions(dia_data)
        } else {
            Vec::new()
        };
        Self {
            window_share,
            ms1,
            observation_positions,
        }
    }
}

impl<'a> RunInputs<'a> {
    /// The whole-run inputs of timsTOF data: its MS1 frames and the position of each window group in the cycle,
    /// after the MS1 frame. It has no window share.
    pub fn for_tims(
        dia_data: &'a TimsDIAData,
        lib: &SpecLibFlat,
        params: &ScoringParameters,
    ) -> Self {
        let feature_set = params.feature_set;
        let has_ms1_block = feature_set.has_block(FeatureBlockId::Ms1);
        let reads_ms1 = has_ms1_block || feature_set.has_block(FeatureBlockId::Ms1Apex);
        let ms1 = (reads_ms1 && lib.has_isotopes() && dia_data.has_ms1())
            .then_some(Ms1Source::Tims(dia_data));
        let num_slots = dia_data.cycle_len() as f32;
        let observation_positions = if has_ms1_block {
            (0..dia_data.num_observations())
                .map(|group| (group + 1) as f32 / num_slots)
                .collect()
        } else {
            Vec::new()
        };
        Self {
            window_share: None,
            ms1,
            observation_positions,
        }
    }
}

/// Position of each quadrupole observation within the DIA cycle: its slot over the number of slots.
fn observation_positions(dia_data: &DIAData) -> Vec<f32> {
    let num_slots = dia_data.cycle.shape()[1].max(1) as f32;
    dia_data
        .observation_slots
        .iter()
        .map(|&slot| slot as f32 / num_slots)
        .collect()
}

/// Scores the candidates of `dia_data` with the blocks of `params.feature_set`, after computing the whole-run inputs
/// of the blocks that need them.
pub(super) fn score(
    params: &ScoringParameters,
    dia_data: &DIAData,
    lib: &SpecLibFlat,
    candidates: &CandidateCollection,
) -> CandidateFeatureCollection {
    let run = RunInputs::new(dia_data, lib, params);
    score_generic(params, dia_data, lib, candidates, &run)
}

/// Generic scoring function that works with any type implementing DIADataTrait
pub(super) fn score_generic<T: DIADataTrait + Sync>(
    params: &ScoringParameters,
    dia_data: &T,
    lib: &SpecLibFlat,
    candidates: &CandidateCollection,
    run: &RunInputs,
) -> CandidateFeatureCollection {
    let start_time = Instant::now();
    let num_candidates = candidates.len();

    let isolation_windows = IsolationWindows::if_enabled(params.isolation_windows, dia_data);

    // Each rayon job scores a contiguous run of candidates with one scorer, so that consecutive candidates of one
    // precursor share the precursor's context. Every candidate has one result, so the results are written in place.
    // Each candidate's feature has the cross-candidate fields at 0, and the input holds what fills them.
    let scored = candidates.par_iter().enumerate().map_init(
        || CandidateScorer::new(params, dia_data, lib, isolation_windows.as_ref(), run),
        |scorer, (position, candidate)| {
            scorer.score(candidate, is_background_sample(position, num_candidates))
        },
    );
    let mut scored_candidates: Vec<CandidateFeature> = Vec::new();
    if has_cross_candidate_blocks(params.feature_set) {
        // peak memory: one CrossCandidateInput per candidate
        let mut cross_candidate_inputs = Vec::new();
        scored.unzip_into_vecs(&mut scored_candidates, &mut cross_candidate_inputs);
        set_cross_candidate_features(
            params.feature_set,
            params.top_k_fragments,
            &mut scored_candidates,
            cross_candidate_inputs,
        );
    } else {
        // no block reads the inputs (calibration rounds), so they are not held for all candidates
        scored
            .map(|(feature, _)| feature)
            .collect_into_vec(&mut scored_candidates);
    }

    let feature_collection =
        CandidateFeatureCollection::from_vec(params.feature_set, scored_candidates);

    let end_time = Instant::now();
    let duration = end_time.duration_since(start_time);

    let candidates_per_second = candidates.len() as f32 / duration.as_secs_f32();
    println!(
        "Scored {} candidates with the {:?} feature set at {:.2} candidates/second",
        candidates.len(),
        params.feature_set,
        candidates_per_second
    );

    feature_collection
}

/// Scores the candidates of one thread. It holds the observation buffers and the context of the last precursor, which
/// the next candidate uses if it is of the same precursor.
struct CandidateScorer<'a, T: DIADataTrait> {
    params: &'a ScoringParameters,
    dia_data: &'a T,
    lib: &'a SpecLibFlat,
    isolation_windows: Option<&'a IsolationWindows<T>>,
    run: &'a RunInputs<'a>,
    context: Option<PrecursorContext<'a, T>>,
    observation: PeakGroupObservation,
}

impl<'a, T: DIADataTrait> CandidateScorer<'a, T> {
    fn new(
        params: &'a ScoringParameters,
        dia_data: &'a T,
        lib: &'a SpecLibFlat,
        isolation_windows: Option<&'a IsolationWindows<T>>,
        run: &'a RunInputs<'a>,
    ) -> Self {
        Self {
            params,
            dia_data,
            lib,
            isolation_windows,
            run,
            context: None,
            observation: PeakGroupObservation::default(),
        }
    }

    /// Sets the context to the precursor `precursor_idx` unless it already holds it. Every candidate comes from the
    /// selection on this library, so its precursor is in the library.
    fn load_context(&mut self, precursor_idx: usize) {
        let params = self.params;
        if self
            .context
            .as_ref()
            .is_some_and(|context| context.precursor.precursor_idx == precursor_idx)
        {
            return;
        }
        // The precursor of the last context gives its memory to the next precursor.
        let mut precursor = self
            .context
            .take()
            .map(|context| context.precursor)
            .unwrap_or_default();
        let is_in_library = self.lib.fill_precursor_by_idx_filtered(
            precursor_idx,
            ShortIons::Keep,
            params.top_k_fragments,
            &mut precursor,
        );
        assert!(
            is_in_library,
            "the precursor of every candidate is in the library"
        );
        let isotope_eligible = params.feature_set.sums_fragment_isotopes().then(|| {
            isotope_eligible_fragments(
                &precursor,
                self.lib.elution_group_members(precursor.precursor_idx),
                params.mass_tolerance,
            )
        });
        self.context = Some(PrecursorContext::new(
            self.dia_data,
            precursor,
            isotope_eligible,
            params,
            self.isolation_windows,
        ));
    }

    /// Scores one candidate with the blocks of the feature set. The cross-candidate fields stay 0. The returned
    /// input holds what `set_cross_candidate_features` needs to fill them. `background_sample` marks the candidates
    /// whose detection evidence keeps the flank hit intensities for the run-wide background.
    fn score(
        &mut self,
        candidate: &Candidate,
        background_sample: bool,
    ) -> (CandidateFeature, CrossCandidateInput) {
        self.load_context(candidate.precursor_idx);
        let context = self
            .context
            .as_ref()
            .expect("load_context sets the context");
        score_candidate_generic(
            self.params,
            self.dia_data,
            context,
            candidate,
            &mut self.observation,
            self.run,
            background_sample,
        )
    }
}

/// The values of an owned 1-dimensional array as a slice.
fn rt_slice(rt: &numpy::ndarray::Array1<f32>) -> &[f32] {
    rt.as_slice().expect("an owned Array1 is contiguous")
}

/// Scores one candidate of the precursor of `context` with the blocks of the feature set, all from one
/// `PeakGroupObservation`. `observation` holds the observation of the candidate afterwards. The cross-candidate fields
/// stay 0; the returned input holds what `set_cross_candidate_features` needs to fill them. `run` holds the whole-run
/// inputs (`run.window_share` also with the scan-context block alone); `background_sample` marks the candidates whose
/// detection evidence keeps the flank hit intensities for the run-wide background.
fn score_candidate_generic<T: DIADataTrait>(
    params: &ScoringParameters,
    dia_data: &T,
    context: &PrecursorContext<T>,
    candidate: &Candidate,
    observation: &mut PeakGroupObservation,
    run: &RunInputs,
    background_sample: bool,
) -> (CandidateFeature, CrossCandidateInput) {
    let feature_set = params.feature_set;
    let precursor = &context.precursor;
    observation.observe(dia_data, context, candidate, params, run.ms1);
    let observation = &*observation;

    // read by the core and the MS1 block, so computed once before the blocks
    let fwhm_rt = calculate_fwhm_rt(
        &observation.median_profile_filtered,
        candidate.cycle_start,
        &dia_data.rt_index().rt,
    );
    let core = calculate_core_features(
        observation,
        context,
        candidate,
        &dia_data.rt_index().rt,
        fwhm_rt,
    );

    let mut cross_candidate_input = CrossCandidateInput::default();

    let ion_coverage = if feature_set.has_block(FeatureBlockId::IonCoverage) {
        let (ion_coverage, ion_evidence) = calculate_ion_coverage_features(
            &context.ion_coverage_library,
            &precursor.fragment_intensity,
            &observation.observation_intensities,
            &observation.correlations,
            &precursor.fragment_type,
            &precursor.fragment_number,
            &precursor.fragment_charge,
            precursor.naa,
        );
        cross_candidate_input.ion_evidence = ion_evidence;
        Some(ion_coverage)
    } else {
        None
    };

    let library_agreement = feature_set
        .has_block(FeatureBlockId::LibraryAgreement)
        .then(|| {
            calculate_library_agreement_features(
                &observation.xic(),
                &observation.median_profile_filtered,
                &precursor.fragment_intensity,
                &observation.observation_intensities,
                &observation.correlations,
                &precursor.fragment_type,
            )
        });

    let fragment_isotope = context
        .isotope_eligible
        .as_deref()
        .and_then(|_| observation.isotope_xics(context))
        .map(|isotopes| {
            calculate_fragment_isotope_features(&isotopes, precursor, &observation.correlations)
        });

    if let Some(window_share_run) = &run.window_share {
        cross_candidate_input.window_share = match context.observation_weights() {
            Some(weights) => window_share_entry_weighted(
                &observation.xic(),
                &observation.median_profile_filtered,
                candidate.cycle_start,
                candidate.cycle_center,
                weights,
                &window_share_run.cycle_intensities,
                window_share_run.window_groups.group_of(precursor.mz),
            ),
            None => window_share_entry(
                &observation.xic(),
                &observation.median_profile_filtered,
                candidate.cycle_start,
                candidate.cycle_center,
                &context.quadrupole_observation_indices,
                &window_share_run.cycle_intensities,
                window_share_run.window_groups.group_of(precursor.mz),
            ),
        };
    }
    if feature_set.has_block(FeatureBlockId::ScanContext) {
        cross_candidate_input.matched_peaks = matched_peaks(
            params,
            dia_data,
            context,
            cross_candidate_input.window_share.apex_cycle as usize,
        );
    }

    let apex_coincidence = observation.context_xic.as_ref().map(|context| {
        calculate_apex_coincidence_features(
            &context.dense_xic,
            candidate.cycle_center - context.cycle_start,
            &precursor.fragment_intensity,
            flank_min_distance(fwhm_cycles(params.fwhm_rt, dia_data.rt_index().delta_t())),
        )
    });

    // the MS1 slice with the precursor's isotopes, read by the MS1 and the MS1 apex block; None without MS1 data
    let ms1_slice = observation.ms1.as_ref().zip(precursor.isotopes.as_ref());
    let cycle_rt =
        || &rt_slice(&dia_data.rt_index().rt)[candidate.cycle_start..candidate.cycle_stop];
    let ms1 = feature_set.has_block(FeatureBlockId::Ms1).then(|| {
        ms1_slice.map_or_else(Ms1Features::default, |(slice, isotopes)| {
            calculate_ms1_features(
                &slice.dense_xic,
                &slice.dense_mz,
                &slice.dense_xic_accurate,
                &slice.scan_rt,
                cycle_rt(),
                &isotopes.abundance,
                &observation.median_profile_filtered,
                candidate.cycle_center.saturating_sub(candidate.cycle_start),
                fragment_position(
                    &context.quadrupole_observation_indices,
                    &run.observation_positions,
                ),
                fwhm_rt,
            )
        })
    });
    let ms1_apex = feature_set.has_block(FeatureBlockId::Ms1Apex).then(|| {
        ms1_slice.map_or_else(Ms1ApexFeatures::default, |(slice, isotopes)| {
            calculate_ms1_apex_features(
                &slice.dense_xic,
                &slice.dense_mz,
                &slice.m0_closest_mz,
                &slice.scan_rt,
                cycle_rt(),
                precursor.mz,
                &isotopes.abundance,
                &observation.median_profile_filtered,
            )
        })
    });

    let detection = observation.detection.as_ref().map(|detection| {
        let (features, evidence) = calculate_detection_features(
            &detection.dense_xic,
            detection.apex_col,
            &detection.shadow_xic,
            &observation.xic().to_owned(),
            &observation.median_profile_filtered,
            &observation.correlations,
            &precursor.fragment_intensity,
            &precursor.fragment_mz,
            candidate.score,
            background_sample,
        );
        cross_candidate_input.detection = evidence;
        features
    });

    let feature = CandidateFeature {
        precursor_idx: candidate.precursor_idx,
        rank: candidate.rank,
        core,
        ion_coverage,
        library_agreement,
        // set with the whole block by set_cross_candidate_features
        window_share: None,
        fragment_isotope,
        ms1,
        // faint terms set by set_cross_candidate_features
        detection,
        ms1_apex,
        apex_coincidence,
        // set with the whole block by set_cross_candidate_features
        scan_context: None,
    };
    (feature, cross_candidate_input)
}

/// The distinct peaks that the fragments match in the cycle `apex_cycle` of the quadrupole observations that
/// isolated the precursor of `context`. A fragment matches its closest peak in the first observation that has one.
fn matched_peaks<T: DIADataTrait>(
    params: &ScoringParameters,
    dia_data: &T,
    context: &PrecursorContext<T>,
    apex_cycle: usize,
) -> Vec<Peak> {
    let matched_peak = |mz: f32| {
        context
            .observations()
            .iter()
            .find_map(|&(observation, ref scan_filter)| {
                dia_data.quadrupole_observations()[observation]
                    .closest_peak_in_cycle(
                        dia_data.mz_index(),
                        scan_filter,
                        apex_cycle,
                        params.mass_tolerance,
                        mz,
                    )
                    .map(|mz_idx| Peak::new(observation, apex_cycle, mz_idx))
            })
    };
    distinct_peaks(
        context
            .precursor
            .fragment_mz
            .iter()
            .filter_map(|&mz| matched_peak(mz)),
    )
}

use rayon::prelude::*;
use std::time::Instant;

use crate::candidate::{Candidate, CandidateCollection};
use crate::dia_data::DIAData;
use crate::isotope::isotope_eligible_fragments;
use crate::peak_group_scoring::core::calculate_core_features;
use crate::peak_group_scoring::cross_candidate::{
    has_cross_candidate_blocks, set_cross_candidate_features, CrossCandidateInput,
};
use crate::peak_group_scoring::feature_set::FeatureBlockId;
use crate::peak_group_scoring::features::{CandidateFeature, CandidateFeatureCollection};
use crate::peak_group_scoring::fragment_isotope::calculate_fragment_isotope_features;
use crate::peak_group_scoring::ion_coverage::calculate_ion_coverage_features;
use crate::peak_group_scoring::library_agreement::calculate_library_agreement_features;
use crate::peak_group_scoring::observation::{PeakGroupObservation, PrecursorContext};
use crate::peak_group_scoring::window_share::{window_share_entry, WindowShareRunInputs};
use crate::traits::DIADataTrait;
use crate::SpecLibFlat;

use super::ScoringParameters;

/// Scores the candidates of `dia_data` with the blocks of `params.feature_set`, after computing the whole-run inputs
/// of the blocks that need them.
pub(super) fn score(
    params: &ScoringParameters,
    dia_data: &DIAData,
    lib: &SpecLibFlat,
    candidates: &CandidateCollection,
) -> CandidateFeatureCollection {
    // whole-run inputs of the window-share block, only if the feature set has it
    let window_share_run_inputs = params
        .feature_set
        .has_block(FeatureBlockId::WindowShare)
        .then(|| WindowShareRunInputs::new(dia_data.quadrupole_observations()));
    score_generic(
        params,
        dia_data,
        lib,
        candidates,
        window_share_run_inputs.as_ref(),
    )
}

/// Generic scoring function that works with any type implementing DIADataTrait
pub(super) fn score_generic<T: DIADataTrait + Sync>(
    params: &ScoringParameters,
    dia_data: &T,
    lib: &SpecLibFlat,
    candidates: &CandidateCollection,
    window_share_run_inputs: Option<&WindowShareRunInputs>,
) -> CandidateFeatureCollection {
    let start_time = Instant::now();

    let has_cross_candidate_blocks = has_cross_candidate_blocks(params.feature_set);

    // A candidate without a library precursor cannot be scored. All other candidates keep their order.
    let is_in_library = |candidate: &Candidate| lib.has_precursor(candidate.precursor_idx);
    let candidates_in_library: Option<Vec<Candidate>> = (!candidates.par_iter().all(is_in_library))
        .then(|| {
            eprintln!("Warning: Candidates without a library precursor are skipped.");
            candidates
                .iter()
                .filter(|c| is_in_library(c))
                .cloned()
                .collect()
        });
    let candidates = candidates_in_library
        .as_deref()
        .unwrap_or(candidates.as_slice());

    // Each thread scores its candidates in order with one scorer, so that consecutive candidates of one precursor
    // share the precursor's context. Every candidate has one result, so the results are written in place.
    let scored = candidates.par_iter().map_init(
        || CandidateScorer::new(params, dia_data, lib, window_share_run_inputs),
        |scorer, candidate| scorer.score(candidate),
    );
    let mut scored_candidates: Vec<CandidateFeature> = Vec::new();
    if has_cross_candidate_blocks {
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
    window_share_run_inputs: Option<&'a WindowShareRunInputs>,
    context: Option<PrecursorContext>,
    observation: PeakGroupObservation,
}

impl<'a, T: DIADataTrait> CandidateScorer<'a, T> {
    fn new(
        params: &'a ScoringParameters,
        dia_data: &'a T,
        lib: &'a SpecLibFlat,
        window_share_run_inputs: Option<&'a WindowShareRunInputs>,
    ) -> Self {
        Self {
            params,
            dia_data,
            lib,
            window_share_run_inputs,
            context: None,
            observation: PeakGroupObservation::default(),
        }
    }

    /// The context of the precursor `precursor_idx`, which must be in the library.
    fn context_of(&mut self, precursor_idx: usize) -> &PrecursorContext {
        let params = self.params;
        if self
            .context
            .as_ref()
            .is_none_or(|context| context.precursor.precursor_idx != precursor_idx)
        {
            // The precursor of the last context gives its memory to the next precursor.
            let mut precursor = self
                .context
                .take()
                .map(|context| context.precursor)
                .unwrap_or_default();
            let is_in_library = self.lib.fill_precursor_by_idx_filtered(
                precursor_idx,
                true,  // Always filter non-zero intensities for scoring
                true,  // Filter Y1 ions by default
                false, // Scoring uses the short ions
                params.top_k_fragments,
                &mut precursor,
            );
            assert!(
                is_in_library,
                "the candidates without a library precursor are skipped"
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
                params.mass_tolerance,
                params.top_k_fragments,
            ));
        }
        self.context.as_ref().expect("the context was set")
    }

    /// Scores one candidate with the blocks of the feature set. The cross-candidate fields stay 0. The returned
    /// input holds what `set_cross_candidate_features` needs to fill them.
    fn score(&mut self, candidate: &Candidate) -> (CandidateFeature, CrossCandidateInput) {
        self.context_of(candidate.precursor_idx);
        let context = self.context.as_ref().expect("the context was set");
        score_candidate_generic(
            self.params,
            self.dia_data,
            context,
            candidate,
            &mut self.observation,
            self.window_share_run_inputs,
        )
    }
}

/// Scores one candidate of the precursor of `context` with the blocks of the feature set. `observation` holds the
/// observation of the candidate afterwards. The cross-candidate fields stay 0. The returned input holds what
/// `set_cross_candidate_features` needs to fill them. `window_share_run_inputs` is None without the window-share
/// block.
fn score_candidate_generic<T: DIADataTrait>(
    params: &ScoringParameters,
    dia_data: &T,
    context: &PrecursorContext,
    candidate: &Candidate,
    observation: &mut PeakGroupObservation,
    window_share_run_inputs: Option<&WindowShareRunInputs>,
) -> (CandidateFeature, CrossCandidateInput) {
    let precursor = &context.precursor;
    observation.observe(dia_data, context, candidate);
    let observation = &*observation;

    let core = calculate_core_features(observation, context, candidate, &dia_data.rt_index().rt);

    let feature_set = params.feature_set;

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
        .and_then(|eligible| observation.isotope_xics(eligible))
        .map(|isotopes| {
            calculate_fragment_isotope_features(&isotopes, precursor, &observation.correlations)
        });

    if let Some(run_inputs) = window_share_run_inputs {
        cross_candidate_input.window_share = window_share_entry(
            &observation.xic(),
            &observation.median_profile_filtered,
            candidate.cycle_start,
            candidate.cycle_center,
            &context.quadrupole_observation_indices,
            &run_inputs.cycle_intensities,
            run_inputs.window_groups.group_of(precursor.mz),
        );
    }

    let feature = CandidateFeature {
        precursor_idx: candidate.precursor_idx,
        rank: candidate.rank,
        core,
        ion_coverage,
        library_agreement,
        // set with the whole block by set_cross_candidate_features
        window_share: None,
        fragment_isotope,
    };
    (feature, cross_candidate_input)
}

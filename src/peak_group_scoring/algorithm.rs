use rayon::prelude::*;
use std::collections::HashMap;
use std::time::Instant;

use crate::candidate::{Candidate, CandidateCollection};
use crate::dense_xic_observation::DenseXICObservation;
use crate::peak_group_scoring::apex_coincidence::{
    calculate_apex_coincidence_features, cycle_range, flank_chance_rates, ApexCoincidenceFeatures,
    FLANK_MIN_DISTANCE,
};
use crate::peak_group_scoring::apex_localization::{
    calculate_apex_localization_features, ApexLocalizationFeatures, FragmentEvidence,
    FIRST_WINDOW_DISTANCE, OFFSET_STEPS, PEAK_HALF_WIDTH, PEPTIDE_MASS_SPACING, WINDOWS_PER_SIDE,
};
use crate::peak_group_scoring::core::calculate_core_features;
use crate::peak_group_scoring::feature_set::FeatureBlockId;
use crate::peak_group_scoring::features::{CandidateFeature, CandidateFeatureCollection};
use crate::peak_group_scoring::ion_coverage::{
    calculate_ion_coverage_features, num_ion_classes, IonEvidence, IonNoiseModel,
};
use crate::peak_group_scoring::library_agreement::calculate_library_agreement_features;
use crate::peak_group_scoring::observation::PeakGroupObservation;
use crate::precursor::Precursor;
use crate::traits::{DIADataTrait, QuadrupoleObservationTrait};
use crate::SpecLibFlat;

use super::ScoringParameters;

/// Generic scoring function that works with any type implementing DIADataTrait
pub(super) fn score_generic<T: DIADataTrait + Sync>(
    params: &ScoringParameters,
    dia_data: &T,
    lib: &SpecLibFlat,
    candidates: &CandidateCollection,
) -> CandidateFeatureCollection {
    let start_time = Instant::now();

    let peaks_per_cycle: Vec<Vec<u32>> = if params
        .feature_set
        .has_block(FeatureBlockId::ApexCoincidence)
    {
        dia_data
            .quadrupole_observations()
            .iter()
            .map(|observation| observation.peaks_per_cycle())
            .collect()
    } else {
        Vec::new()
    };

    let other_windows = if params
        .feature_set
        .has_block(FeatureBlockId::ApexLocalization)
    {
        other_windows(dia_data)
    } else {
        Vec::new()
    };

    // Parallel iteration over candidates to score each one
    let scored: Vec<ScoredCandidate> = candidates
        .par_iter()
        .filter_map(|candidate| {
            // Find precursor by idx (not array position)
            match lib.get_precursor_by_idx_filtered(
                candidate.precursor_idx,
                true,  // Always filter non-zero intensities for scoring
                true,  // Filter Y1 ions by default
                false, // Scoring uses the short ions
                params.top_k_fragments,
            ) {
                Some(precursor) => Some(score_candidate_generic(
                    params,
                    dia_data,
                    &peaks_per_cycle,
                    &other_windows,
                    &precursor,
                    candidate,
                )),
                None => {
                    eprintln!(
                        "Warning: Candidate precursor_idx {} not found in library. Skipping.",
                        candidate.precursor_idx
                    );
                    None
                }
            }
        })
        .collect();

    let mut scored_candidates = Vec::with_capacity(scored.len());
    let mut ion_evidence = Vec::with_capacity(scored.len());
    let mut apex_scans = Vec::with_capacity(scored.len());
    for candidate in scored {
        scored_candidates.push(candidate.feature);
        ion_evidence.push(candidate.ion_evidence);
        apex_scans.push(candidate.apex_scan);
    }

    if params.feature_set.has_block(FeatureBlockId::IonCoverage) {
        set_ion_fisher_lib(params, &mut scored_candidates, &ion_evidence);
    }
    drop(ion_evidence);
    if params
        .feature_set
        .has_block(FeatureBlockId::ApexCoincidence)
    {
        set_scan_context(&mut scored_candidates, &apex_scans);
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

/// The ion-class noise model needs all candidates: it is fitted on those that are not the best of their
/// precursor, targets and decoys alike, and then scores every candidate's fragments.
fn set_ion_fisher_lib(
    params: &ScoringParameters,
    scored_candidates: &mut [CandidateFeature],
    ion_evidence: &[Vec<IonEvidence>],
) {
    let noise_model = IonNoiseModel::fit(
        scored_candidates
            .par_iter()
            .zip(ion_evidence.par_iter())
            .filter(|(feature, _)| feature.rank >= 1)
            .map(|(_, evidence)| evidence.as_slice()),
        num_ion_classes(params.top_k_fragments),
    );
    scored_candidates
        .par_iter_mut()
        .zip(ion_evidence.par_iter())
        .for_each(|(feature, evidence)| {
            if let Some(ion_coverage) = &mut feature.ion_coverage {
                ion_coverage.ion_fisher_lib = noise_model.fisher(evidence);
            }
        });
}

/// One scored candidate and what the features over all candidates need of it.
struct ScoredCandidate {
    feature: CandidateFeature,
    /// feeds the noise model of `ion_fisher_lib`; empty if the feature set has no ion-coverage block
    ion_evidence: Vec<IonEvidence>,
    /// the candidate's apex scan; `None` if the feature set has no apex-coincidence block
    apex_scan: Option<ApexScan>,
}

/// `scan_log_candidates` and `claim_rarity` need all candidates: they count the candidates with their apex in the same
/// scan and the candidates that match the same peak, targets and decoys alike.
fn set_scan_context(scored_candidates: &mut [CandidateFeature], apex_scans: &[Option<ApexScan>]) {
    let mut candidates_per_scan: HashMap<(usize, usize), u32> = HashMap::new();
    let mut candidates_per_peak: HashMap<u64, u32> = HashMap::new();
    for scan in apex_scans.iter().flatten() {
        *candidates_per_scan.entry(scan.scan).or_insert(0) += 1;
        for &peak in &scan.matched_peaks {
            *candidates_per_peak.entry(peak).or_insert(0) += 1;
        }
    }
    scored_candidates
        .par_iter_mut()
        .zip(apex_scans.par_iter())
        .for_each(|(feature, scan)| {
            if let (Some(apex_coincidence), Some(scan)) = (&mut feature.apex_coincidence, scan) {
                apex_coincidence.scan_log_candidates =
                    (candidates_per_scan[&scan.scan] as f32).log10();
                apex_coincidence.claim_rarity = scan
                    .matched_peaks
                    .iter()
                    .map(|peak| 1.0 / candidates_per_peak[peak] as f32)
                    .sum();
            }
        });
}

/// Scores one candidate with the blocks of the feature set.
fn score_candidate_generic<T: DIADataTrait + Sync>(
    params: &ScoringParameters,
    dia_data: &T,
    peaks_per_cycle: &[Vec<u32>],
    other_windows: &[Vec<usize>],
    precursor: &Precursor,
    candidate: &Candidate,
) -> ScoredCandidate {
    let observation =
        PeakGroupObservation::new(dia_data, precursor, candidate, params.mass_tolerance);

    let core = calculate_core_features(&observation, precursor, candidate, &dia_data.rt_index().rt);

    let feature_set = params.feature_set;

    let (ion_coverage, ion_evidence) = if feature_set.has_block(FeatureBlockId::IonCoverage) {
        let (ion_coverage, ion_evidence) = calculate_ion_coverage_features(
            &precursor.fragment_intensity,
            &observation.observation_intensities,
            &observation.correlations,
            &precursor.fragment_type,
            &precursor.fragment_number,
            &precursor.fragment_charge,
            precursor.naa,
            params.top_k_fragments,
        );
        (Some(ion_coverage), ion_evidence)
    } else {
        (None, Vec::new())
    };

    let library_agreement = feature_set
        .has_block(FeatureBlockId::LibraryAgreement)
        .then(|| {
            calculate_library_agreement_features(
                &observation.dense_xic,
                &observation.median_profile_filtered,
                &precursor.fragment_intensity,
                &observation.observation_intensities,
                &observation.correlations,
                &precursor.fragment_type,
            )
        });

    let (apex_coincidence, apex_scan) = if feature_set.has_block(FeatureBlockId::ApexCoincidence) {
        let (features, scan) =
            score_apex_coincidence(params, dia_data, peaks_per_cycle, precursor, candidate);
        (Some(features), scan)
    } else {
        (None, None)
    };

    let apex_localization = feature_set
        .has_block(FeatureBlockId::ApexLocalization)
        .then(|| score_apex_localization(params, dia_data, other_windows, precursor, candidate));

    let feature = CandidateFeature {
        precursor_idx: candidate.precursor_idx,
        rank: candidate.rank,
        core,
        ion_coverage,
        library_agreement,
        apex_coincidence,
        apex_localization,
    };
    ScoredCandidate {
        feature,
        ion_evidence,
        apex_scan,
    }
}

/// What the features over all candidates need of one candidate's apex scan.
struct ApexScan {
    /// the first observation that isolates the precursor, and the apex cycle
    scan: (usize, usize),
    /// one key per fragment with a peak in the apex scan: the observation, the m/z index of the peak and the cycle
    matched_peaks: Vec<u64>,
}

/// Key of one peak: observation, m/z index (below 2^24) and cycle (below 2^16).
fn peak_key(observation: usize, mz_idx: usize, cycle: usize) -> u64 {
    ((observation as u64) << 40) | ((mz_idx as u64) << 16) | cycle as u64
}

/// The apex-coincidence block reads the fragment XICs over more cycles than the candidate has: the cycles away from
/// the peak give the chance rates. `peaks_per_cycle` holds the peak counts of every observation.
fn score_apex_coincidence<T: DIADataTrait>(
    params: &ScoringParameters,
    dia_data: &T,
    peaks_per_cycle: &[Vec<u32>],
    precursor: &Precursor,
    candidate: &Candidate,
) -> (ApexCoincidenceFeatures, Option<ApexScan>) {
    let apex = candidate.cycle_center;
    let (cycle_start, cycle_stop) = cycle_range(apex, dia_data.rt_index().rt.len());
    let observations = dia_data.get_valid_observations(precursor.mz);
    if apex >= cycle_stop || observations.is_empty() {
        return (ApexCoincidenceFeatures::default(), None);
    }
    let observation = DenseXICObservation::new(
        dia_data,
        precursor.mz,
        cycle_start,
        cycle_stop,
        params.mass_tolerance,
        &precursor.fragment_mz,
    );
    let mut features = calculate_apex_coincidence_features(
        &observation.dense_xic,
        apex - cycle_start,
        &precursor.fragment_intensity,
    );
    let scan_peaks: u32 = observations
        .iter()
        .filter_map(|&observation| peaks_per_cycle[observation].get(apex))
        .sum();
    features.scan_log_peaks = (scan_peaks as f32 + 1.0).log10();
    let matched_peaks = precursor
        .fragment_mz
        .iter()
        .filter_map(|&mz| {
            observations.iter().find_map(|&observation| {
                dia_data.quadrupole_observations()[observation]
                    .first_peak_in_cycle(dia_data.mz_index(), apex, params.mass_tolerance, mz)
                    .map(|mz_idx| peak_key(observation, mz_idx, apex))
            })
        })
        .collect();
    let scan = ApexScan {
        scan: (observations[0], apex),
        matched_peaks,
    };
    (features, Some(scan))
}

/// For each observation, the observations whose isolation windows are `FIRST_WINDOW_DISTANCE` to
/// `FIRST_WINDOW_DISTANCE + WINDOWS_PER_SIDE - 1` windows below or above its window, in the order of the windows'
/// lower m/z. Observations without an isolation window (MS1) have none and are none.
fn other_windows<T: DIADataTrait>(dia_data: &T) -> Vec<Vec<usize>> {
    let observations = dia_data.quadrupole_observations();
    let mut by_mz: Vec<usize> = (0..observations.len())
        .filter(|&i| observations[i].isolation_window()[1] > 0.0)
        .collect();
    by_mz.sort_by(|&a, &b| {
        observations[a].isolation_window()[0].total_cmp(&observations[b].isolation_window()[0])
    });
    let mut others = vec![Vec::new(); observations.len()];
    for (position, &observation) in by_mz.iter().enumerate() {
        for distance in FIRST_WINDOW_DISTANCE..FIRST_WINDOW_DISTANCE + WINDOWS_PER_SIDE {
            if position >= distance {
                others[observation].push(by_mz[position - distance]);
            }
            if position + distance < by_mz.len() {
                others[observation].push(by_mz[position + distance]);
            }
        }
    }
    others
}

/// The apex-localization block reads the fragment XICs over the cycles of the apex-coincidence block for the cycle
/// chance rates, and the apex cycle of other isolation windows and at shifted m/z for the other two chance rates.
fn score_apex_localization<T: DIADataTrait>(
    params: &ScoringParameters,
    dia_data: &T,
    other_windows: &[Vec<usize>],
    precursor: &Precursor,
    candidate: &Candidate,
) -> ApexLocalizationFeatures {
    let apex = candidate.cycle_center;
    let (cycle_start, cycle_stop) = cycle_range(apex, dia_data.rt_index().rt.len());
    let own = dia_data.get_valid_observations(precursor.mz);
    if apex >= cycle_stop || own.is_empty() {
        return ApexLocalizationFeatures::default();
    }
    let observation = DenseXICObservation::new(
        dia_data,
        precursor.mz,
        cycle_start,
        cycle_stop,
        params.mass_tolerance,
        &precursor.fragment_mz,
    );
    let xic = &observation.dense_xic;
    let apex_column = apex - cycle_start;
    let near_columns = apex_column.saturating_sub(1)..(apex_column + 2).min(xic.ncols());
    let cycle_chance = flank_chance_rates(xic, apex_column);
    let has_peak = |observation: usize, mz: f32| {
        dia_data.quadrupole_observations()[observation]
            .first_peak_in_cycle(dia_data.mz_index(), apex, params.mass_tolerance, mz)
            .is_some()
    };
    let others = &other_windows[own[0]];

    let evidence: Vec<FragmentEvidence> = precursor
        .fragment_mz
        .iter()
        .enumerate()
        .map(|(i, &mz)| {
            let shift = PEPTIDE_MASS_SPACING / precursor.fragment_charge[i].max(1) as f32;
            FragmentEvidence {
                at_apex: xic[[i, apex_column]] > 0.0,
                near_hits: near_columns
                    .clone()
                    .filter(|&column| xic[[i, column]] > 0.0)
                    .count() as u32,
                near_cycles: near_columns.len() as u32,
                cycle_chance: cycle_chance[i],
                window_hits: others.iter().filter(|&&other| has_peak(other, mz)).count() as u32,
                windows: others.len() as u32,
                offset_hits: OFFSET_STEPS
                    .iter()
                    .filter(|&&step| {
                        own.iter()
                            .any(|&observation| has_peak(observation, mz + step as f32 * shift))
                    })
                    .count() as u32,
                offsets: OFFSET_STEPS.len() as u32,
                peak_hits: std::array::from_fn(|cycle| {
                    (apex_column + cycle)
                        .checked_sub(PEAK_HALF_WIDTH)
                        .filter(|&column| column < xic.ncols())
                        .map(|column| xic[[i, column]] > 0.0)
                }),
            }
        })
        .collect();
    let flank_hits: Vec<u32> = (0..xic.ncols())
        .filter(|&column| column.abs_diff(apex_column) >= FLANK_MIN_DISTANCE)
        .map(|column| xic.column(column).iter().filter(|&&x| x > 0.0).count() as u32)
        .collect();
    calculate_apex_localization_features(&evidence, &precursor.fragment_intensity, &flank_hits)
}

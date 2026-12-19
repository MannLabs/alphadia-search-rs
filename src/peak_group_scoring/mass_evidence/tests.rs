use super::*;
use crate::peak_group_scoring::feature_block::FeatureBlock;

const TOLERANCE: f32 = 7.5;
/// Hits per simulated candidate.
const HITS: usize = 8;
const LONG_ION: u8 = 2;

/// A deterministic value in [0, 1) per (seed, index): the tests need spread-out values, not randomness.
fn unit(seed: u64, index: u64) -> f32 {
    let mut x = seed
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(index.wrapping_mul(0xBF58_476D_1CE4_E5B9));
    x ^= x >> 31;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 29;
    (x >> 40) as f32 / (1u64 << 24) as f32
}

/// A candidate with `HITS` long-ion hits whose errors spread over +-`spread` ppm.
fn candidate(seed: u64, spread: f32, selection_score: f32) -> MassEvidence {
    MassEvidence {
        hits: (0..HITS as u64)
            .map(|i| MassHit {
                error_ppm: (2.0 * unit(seed, i) - 1.0) * spread,
                log10_intensity: 2.0 + 2.0 * unit(seed, i + 100),
                ion_class: LONG_ION,
            })
            .collect(),
        selection_score,
    }
}

/// 500 accurate candidates with high selection scores among 10,000 whose hits fall anywhere in the tolerance.
fn run() -> Vec<MassEvidence> {
    (0..10_000u64)
        .map(|i| {
            if i < 500 {
                candidate(i, 1.0, 100.0)
            } else {
                candidate(i, TOLERANCE, 10.0)
            }
        })
        .collect()
}

fn fit(evidence: &[MassEvidence]) -> Option<MassModel> {
    let references: Vec<&MassEvidence> = evidence.iter().collect();
    MassModel::fit(&references, &vec![true; evidence.len()], TOLERANCE)
}

#[test]
fn test_ion_class_splits_short_mid_and_long_ions() {
    // Given / When / Then: ions up to 3 residues are short, up to 7 mid, longer ones long
    assert_eq!([1, 3].map(ion_class), [0, 0]);
    assert_eq!([4, 7].map(ion_class), [1, 1]);
    assert_eq!([8, 30].map(ion_class), [2, 2]);
}

#[test]
fn test_mass_evidence_keeps_the_fragments_with_signal_at_the_apex() {
    // Given: three fragments, the second without signal, the third 5 ppm above its m/z
    let fragment_mz = [500.0, 600.0, 1000.0];
    let apex_mz = [500.0, 0.0, 1000.005];

    // When: the evidence is collected
    let evidence = mass_evidence(
        &[100.0, 0.0, 1000.0],
        &apex_mz,
        &fragment_mz,
        &[2, 5, 9],
        7.0,
    );

    // Then: it holds the two hits with their error, log10 intensity and ion class
    assert_eq!(evidence.selection_score, 7.0);
    assert_eq!(evidence.hits.len(), 2);
    assert_eq!(
        evidence.hits[0],
        MassHit {
            error_ppm: 0.0,
            log10_intensity: 2.0,
            ion_class: 0
        }
    );
    assert!((evidence.hits[1].error_ppm - 5.0).abs() < 0.1);
    assert_eq!(evidence.hits[1].log10_intensity, 3.0);
    assert_eq!(evidence.hits[1].ion_class, 2);
}

#[test]
fn test_side_peaks_set_the_chance_level_of_the_hits() {
    // Given: four fragments, all hit; without and with many peaks beside the tolerance window
    let quiet = WideObservation {
        num_peaks: vec![1; 4],
        hit: vec![true; 4],
    };
    let crowded = WideObservation {
        num_peaks: vec![11; 4],
        hit: vec![true; 4],
    };

    // When: the per-candidate values are calculated
    let quiet = calculate_mass_evidence_features(&quiet, TOLERANCE);
    let crowded = calculate_mass_evidence_features(&crowded, TOLERANCE);

    // Then: the crowded candidate has the higher density and fewer hits above chance; neither has a near miss
    assert_eq!(quiet.mass_near_misses, 0.0);
    assert_eq!(crowded.mass_near_misses, 0.0);
    assert!(crowded.mass_side_density > quiet.mass_side_density);
    assert!(quiet.mass_hit_excess > crowded.mass_hit_excess);
    assert!(quiet.mass_hit_surprise > crowded.mass_hit_surprise);
    assert!(crowded.mass_hit_excess > 0.0 && quiet.mass_hit_excess < 4.0);
    assert_eq!(quiet.mass_llr_apex, 0.0);
}

#[test]
fn test_near_misses_are_the_fragments_with_peaks_only_beside_the_tolerance() {
    // Given: a hit fragment, a fragment with two peaks beside the tolerance window, and one without any peak
    let wide = WideObservation {
        num_peaks: vec![1, 2, 0],
        hit: vec![true, false, false],
    };

    // When: the per-candidate values are calculated
    let features = calculate_mass_evidence_features(&wide, TOLERANCE);

    // Then: one fragment is a near miss
    assert_eq!(features.mass_near_misses, 1.0);
}

#[test]
fn test_a_candidate_without_fragments_has_finite_values() {
    // Given / When: the per-candidate values of an empty observation
    let features = calculate_mass_evidence_features(&WideObservation::default(), TOLERANCE);

    // Then: every value is finite
    assert!(features.values().iter().all(|value| value.is_finite()));
}

#[test]
fn test_accurate_hits_score_above_hits_anywhere_in_the_tolerance() {
    // Given: a model of a run whose best candidates are accurate
    let evidence = run();
    let model = fit(&evidence).unwrap();

    // When: an accurate and a chance candidate that the model was not fitted on are scored
    let (accurate, accurate_expected, accurate_z) = model.score(&candidate(20_001, 1.0, 0.0));
    let (chance, chance_expected, chance_z) = model.score(&candidate(20_002, TOLERANCE, 0.0));

    // Then: the accurate one gains about what a real peptide is expected to, the chance one loses
    assert!(accurate > 4.0, "{accurate}");
    assert!(chance < 0.0, "{chance}");
    assert!((accurate - accurate_expected).abs() < 0.5 * accurate_expected);
    assert!(accurate_z.abs() < 2.0, "{accurate_z}");
    assert!(chance_z < -3.0, "{chance_z}");
    assert!(chance_expected > 0.0);
}

#[test]
fn test_a_hit_counts_by_what_real_hits_of_its_intensity_show() {
    // Given: a run whose best candidates are accurate to 0.5 ppm when bright and to 4 ppm when faint
    let evidence: Vec<MassEvidence> = (0..20_000u64)
        .map(|i| {
            let mut candidate = candidate(i, TOLERANCE, if i < 1_000 { 100.0 } else { 10.0 });
            if i < 1_000 {
                for hit in &mut candidate.hits {
                    let spread = if hit.log10_intensity > 3.0 { 0.5 } else { 4.0 };
                    hit.error_ppm *= spread / TOLERANCE;
                }
            }
            candidate
        })
        .collect();
    let model = fit(&evidence).unwrap();
    let hit = |error_ppm, log10_intensity| MassEvidence {
        hits: vec![MassHit {
            error_ppm,
            log10_intensity,
            ion_class: LONG_ION,
        }],
        selection_score: 0.0,
    };

    // When: a hit 3 ppm off is scored as a bright and as a faint hit
    let (bright, _, _) = model.score(&hit(3.0, 3.8));
    let (faint, _, _) = model.score(&hit(3.0, 2.2));

    // Then: it speaks against a bright fragment and for a faint one
    assert!(bright < -1.0, "{bright}");
    assert!(faint > 0.0, "{faint}");
}

#[test]
fn test_too_few_reference_hits_give_no_model() {
    // Given: a run of 100 candidates: 3 reference candidates with 8 hits each
    let evidence: Vec<MassEvidence> = run().into_iter().take(100).collect();

    // When / Then: no model is fitted
    assert!(fit(&evidence).is_none());
}

#[test]
fn test_only_best_ranked_candidates_are_reference() {
    // Given: the accurate candidates marked as lower ranks
    let evidence = run();
    let references: Vec<&MassEvidence> = evidence.iter().collect();
    let best_rank: Vec<bool> = (0..evidence.len()).map(|i| i >= 500).collect();

    // When: the model is fitted and an accurate candidate scored
    let model = MassModel::fit(&references, &best_rank, TOLERANCE).unwrap();
    let (accurate, _, _) = model.score(&candidate(20_001, 1.0, 0.0));

    // Then: the reference holds no accurate hits, so accuracy earns nothing
    assert!(accurate <= 0.0, "{accurate}");
}

#[test]
fn test_cross_candidate_step_fills_the_model_values_and_keeps_the_others() {
    // Given: the candidates of a run with the block, and their evidence
    let evidence = run();
    let mut features: Vec<CandidateFeature> = evidence
        .iter()
        .map(|_| CandidateFeature {
            precursor_idx: 0,
            rank: 0,
            core: Default::default(),
            ion_coverage: None,
            library_agreement: None,
            window_share: None,
            fragment_isotope: None,
            ms1: None,
            detection: None,
            ms1_apex: None,
            apex_coincidence: None,
            scan_context: None,
            mass_evidence: Some(MassEvidenceFeatures {
                mass_near_misses: 3.0,
                ..Default::default()
            }),
        })
        .collect();
    let inputs: Vec<CrossCandidateInput> = evidence
        .into_iter()
        .map(|mass| CrossCandidateInput {
            mass,
            ..Default::default()
        })
        .collect();

    // When: the cross-candidate step runs
    set_cross_candidate_fields(&mut features, &inputs, TOLERANCE);

    // Then: the accurate candidates score above the others, and the per-candidate value is untouched
    let llr = |i: usize| features[i].mass_evidence.unwrap().mass_llr_apex;
    assert!(llr(0) > 4.0 && llr(9_999) < 0.0);
    assert_eq!(features[0].mass_evidence.unwrap().mass_near_misses, 3.0);
}

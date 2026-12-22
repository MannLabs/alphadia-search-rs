use super::*;

/// Quadrupole observation of the peaks of `candidate`
const OBSERVATION: usize = 0;

/// A candidate in the apex scan (`window_group`, `apex_cycle`) whose fragments, each with a library share of 0.25,
/// match the peaks at `matched_mz_idxs`
fn candidate(window_group: u32, apex_cycle: u32, matched_mz_idxs: &[usize]) -> CrossCandidateInput {
    CrossCandidateInput {
        window_share: WindowShareEntry {
            window_group,
            apex_cycle,
            frac: 0.0,
        },
        matched_peaks: distinct_peaks(matched_mz_idxs.iter().map(|&mz_idx| MatchedPeak {
            peak: Peak::new(OBSERVATION, apex_cycle as usize, mz_idx),
            library_share: 0.25,
        })),
        ..Default::default()
    }
}

/// The features of candidates that all have the same claim quality
fn features_of_equals(inputs: &[CrossCandidateInput]) -> Vec<ScanContextFeatures> {
    scan_context_features(inputs, &vec![0.5; inputs.len()])
}

#[test]
fn test_peaks_differ_in_each_of_observation_cycle_and_m_z_index() {
    // Given: a peak, and peaks that differ from it in one of observation, cycle and m/z index
    let peak = Peak::new(1, 2, 3);
    let others = [Peak::new(4, 2, 3), Peak::new(1, 4, 3), Peak::new(1, 2, 4)];

    // When / Then: each is a different peak, and the largest values of each part are kept apart
    for other in others {
        assert_ne!(peak, other);
    }
    assert_ne!(
        Peak::new(u16::MAX as usize, 0, 0),
        Peak::new(0, u16::MAX as usize, 0)
    );
    assert_ne!(
        Peak::new(0, u16::MAX as usize, 0),
        Peak::new(0, 0, u32::MAX as usize)
    );
}

#[test]
fn test_a_peak_that_two_fragments_of_a_candidate_match_counts_the_candidate_once() {
    // Given: a candidate with two fragments on the same peak, and a candidate with one fragment on it
    let inputs = [candidate(1, 5, &[10, 10]), candidate(1, 5, &[10])];

    // When: the features are calculated
    let features = features_of_equals(&inputs);

    // Then: the two candidates share the peak equally
    assert_eq!(features[0].claim_rarity, 0.5);
    assert_eq!(features[1].claim_rarity, 0.5);
    // And: the peak has the library intensity of both fragments
    assert_eq!(features[0].claim_rarity_lib, 0.25);
    assert_eq!(features[1].claim_rarity_lib, 0.125);
}

#[test]
fn test_scan_log_candidates_counts_the_candidates_with_the_same_apex_scan() {
    // Given: ten candidates in one scan and one candidate in a different cycle of the same window group
    let mut inputs: Vec<_> = (0..10).map(|_| candidate(3, 50, &[])).collect();
    inputs.push(candidate(3, 51, &[]));

    // When: the features are calculated
    let features = features_of_equals(&inputs);

    // Then: each candidate gets the log10 of the number of candidates in its scan
    assert_eq!(features[0].scan_log_candidates, 1.0);
    assert_eq!(features[10].scan_log_candidates, 0.0);
}

#[test]
fn test_the_same_cycle_of_two_window_groups_is_two_scans() {
    // Given: two candidates in the same cycle, in different window groups
    let inputs = [candidate(1, 7, &[]), candidate(2, 7, &[])];

    // When: the features are calculated
    let features = features_of_equals(&inputs);

    // Then: each candidate is alone in its scan
    assert_eq!(features[0].scan_log_candidates, 0.0);
    assert_eq!(features[1].scan_log_candidates, 0.0);
}

#[test]
fn test_a_candidate_outside_every_window_is_not_counted() {
    // Given: two candidates outside every isolation window in the same cycle, and one in a window
    let inputs = [
        candidate(NO_WINDOW_GROUP, 7, &[]),
        candidate(NO_WINDOW_GROUP, 7, &[]),
        candidate(1, 7, &[]),
    ];

    // When: the features are calculated
    let features = features_of_equals(&inputs);

    // Then: the candidates outside every window get 0, and they do not count for the candidate in the window
    assert_eq!(features[0], ScanContextFeatures::default());
    assert_eq!(features[1], ScanContextFeatures::default());
    assert_eq!(features[2].scan_log_candidates, 0.0);
}

#[test]
fn test_claim_rarity_divides_each_matched_peak_among_the_candidates_that_match_it() {
    // Given: one candidate with four peaks of its own, and four candidates that all match the same two peaks
    let mut inputs: Vec<_> = (0..4).map(|_| candidate(1, 5, &[50, 60])).collect();
    inputs.push(candidate(1, 5, &[10, 20, 30, 40]));

    // When: the features are calculated
    let features = features_of_equals(&inputs);

    // Then: a peak of one candidate counts 1, and a peak of four candidates counts a quarter
    assert_eq!(features[0].claim_rarity, 0.5);
    assert_eq!(features[4].claim_rarity, 4.0);
    assert_eq!(features[0].claim_rarity_mean, 0.25);
    assert_eq!(features[4].claim_rarity_mean, 1.0);
    assert_eq!(features[0].claim_rarity_lib, 0.125);
    assert_eq!(features[4].claim_rarity_lib, 1.0);
}

#[test]
fn test_the_same_m_z_in_two_cycles_is_two_peaks() {
    // Given: two candidates that match the same m/z index in different cycles
    let inputs = [candidate(1, 5, &[10]), candidate(1, 6, &[10])];

    // When: the features are calculated
    let features = features_of_equals(&inputs);

    // Then: no candidate shares its peak
    assert_eq!(features[0].claim_rarity, 1.0);
    assert_eq!(features[1].claim_rarity, 1.0);
}

#[test]
fn test_a_candidate_without_matched_peaks_has_no_claim_rarity() {
    // Given: a candidate without signal in its apex scan
    let inputs = [candidate(1, 5, &[])];

    // When: the features are calculated
    let features = features_of_equals(&inputs);

    // Then: every claim rarity is 0
    assert_eq!(features[0].claim_rarity, 0.0);
    assert_eq!(features[0].claim_rarity_lib, 0.0);
    assert_eq!(features[0].claim_rarity_mean, 0.0);
}

#[test]
fn test_claim_margin_compares_a_candidate_with_its_best_rival_on_each_peak() {
    // Given: a good, a fair and a poor candidate on one peak; the good one has a second peak of its own
    let inputs = [
        candidate(1, 5, &[10, 20]),
        candidate(1, 5, &[10]),
        candidate(1, 5, &[10]),
    ];

    // When: the features are calculated
    let features = scan_context_features(&inputs, &[0.75, 0.5, 0.25]);

    // Then: the best candidate is compared with the second, and the others with the best; without a rival the quality
    // itself is the margin. Each peak has a library share of 0.25.
    assert_eq!(features[0].claim_margin, 0.25 * (0.75 - 0.5) + 0.25 * 0.75);
    assert_eq!(features[1].claim_margin, 0.25 * (0.5 - 0.75));
    assert_eq!(features[2].claim_margin, 0.25 * (0.25 - 0.75));
}

#[test]
fn test_equal_candidates_have_no_claim_margin() {
    // Given: two candidates of the same quality on one peak
    let inputs = [candidate(1, 5, &[10]), candidate(1, 5, &[10])];

    // When / Then
    for features in features_of_equals(&inputs) {
        assert_eq!(features.claim_margin, 0.0);
    }
}

#[test]
fn test_claim_margin_sees_rivals_one_cycle_off_at_the_same_m_z() {
    // Given: a candidate, and a better one that matches a peak `mz_offset` indices away, `cycle_offset` cycles later
    let margin = |cycle_offset: u32, mz_offset: usize| {
        let rival = candidate(1, 5 + cycle_offset, &[10 + mz_offset]);
        let inputs = [candidate(1, 5, &[10]), rival];
        scan_context_features(&inputs, &[0.5, 0.75])[0].claim_margin
    };
    let (with_rival, without_rival) = (0.25 * (0.5 - 0.75), 0.25 * 0.5);

    // When / Then: it is a rival up to SAME_ION_MZ_STEPS away in the next cycle, but not two cycles later
    let steps = SAME_ION_MZ_STEPS as usize;
    assert_eq!(margin(1, 0), with_rival);
    assert_eq!(margin(1, steps), with_rival);
    assert_eq!(margin(1, steps + 1), without_rival);
    assert_eq!(margin(2, 0), without_rival);
    // in the same cycle, another m/z index is another peak
    assert_eq!(margin(0, 1), without_rival);
}

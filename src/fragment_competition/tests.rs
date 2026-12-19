//! These tests cover the two competition criteria (shared ions and retention time), the
//! tolerance and threshold limits, the winner of a conflict, and the rejected inputs.

use super::algorithm::compete_for_fragments;
use crate::window_groups::WindowGroups;

/// One window that contains all candidates. Only RT and overlap decide the result.
fn single_window() -> Vec<[f32; 2]> {
    vec![[0.0, 10_000.0]]
}

/// Two windows, `[90, 110)` and `[190, 210)`.
fn two_windows() -> Vec<[f32; 2]> {
    vec![[90.0, 110.0], [190.0, 210.0]]
}

#[allow(clippy::too_many_arguments)]
fn compete(
    precursor_mz: &[f32],
    precursor_idx: &[i64],
    proba: &[f64],
    rt: &[f32],
    frag_start_idx: &[i64],
    frag_stop_idx: &[i64],
    fragment_mz: &[f32],
    windows: &[[f32; 2]],
) -> Result<Vec<bool>, String> {
    let window_groups = WindowGroups::new(windows);
    compete_for_fragments(
        precursor_mz,
        precursor_idx,
        proba,
        rt,
        frag_start_idx,
        frag_stop_idx,
        fragment_mz,
        &window_groups,
        3.0,
        15.0,
        1.0,
        &[],
    )
}

/// `n` candidates that share the same ten ions.
fn shared_fragments(n: usize) -> Vec<f32> {
    (0..n).flat_map(|_| (100..110).map(|v| v as f32)).collect()
}

#[test]
fn test_fragment_overlap() {
    let windows = single_window();

    // All ten ions are shared. The worse candidate loses.
    let valid = compete(
        &[500.0, 500.0],
        &[0, 1],
        &[0.1, 0.2],
        &[10.0, 10.0],
        &[0, 10],
        &[10, 20],
        &shared_fragments(2),
        &windows,
    )
    .unwrap();
    assert_eq!(valid, vec![true, false]);

    // One shared ion is less than the threshold.
    let valid = compete(
        &[500.0, 500.0],
        &[0, 1],
        &[0.1, 0.2],
        &[10.0, 10.0],
        &[0, 10],
        &[10, 11],
        &(100..110)
            .map(|v| v as f32)
            .chain([100.0])
            .collect::<Vec<_>>(),
        &windows,
    )
    .unwrap();
    assert_eq!(valid, vec![true, true]);

    // No shared ions.
    let valid = compete(
        &[500.0, 500.0],
        &[0, 1],
        &[0.1, 0.2],
        &[10.0, 10.0],
        &[0, 10],
        &[10, 20],
        &(100..110)
            .chain(200..210)
            .map(|v| v as f32)
            .collect::<Vec<_>>(),
        &windows,
    )
    .unwrap();
    assert_eq!(valid, vec![true, true]);
}

#[test]
fn test_compete_for_fragments() {
    // All candidates share their ions. RT alone decides which candidates compete.
    let valid = compete(
        &[100.0, 100.0, 100.0, 200.0, 200.0, 200.0],
        &[0, 1, 2, 3, 4, 5],
        &[0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
        &[10.0, 20.0, 20.0, 10.0, 10.0, 20.0],
        &[0, 10, 20, 30, 40, 50],
        &[10, 20, 30, 40, 50, 60],
        &shared_fragments(6),
        &two_windows(),
    )
    .unwrap();
    assert_eq!(valid, vec![true, true, false, true, false, true]);
}

#[test]
fn test_result_order_is_independent_of_input_order() {
    // The same six candidates, in reverse order (worst first).
    let valid = compete(
        &[200.0, 200.0, 200.0, 100.0, 100.0, 100.0],
        &[5, 4, 3, 2, 1, 0],
        &[0.6, 0.5, 0.4, 0.3, 0.2, 0.1],
        &[20.0, 10.0, 10.0, 20.0, 20.0, 10.0],
        &[0, 10, 20, 30, 40, 50],
        &[10, 20, 30, 40, 50, 60],
        &shared_fragments(6),
        &two_windows(),
    )
    .unwrap();
    // The candidate order is reversed, so the expected mask is also reversed.
    assert_eq!(valid, vec![true, false, true, false, true, true]);
}

#[test]
fn test_priority_decides_the_winner_not_position() {
    // The second candidate has the better proba.
    let valid = compete(
        &[500.0, 500.0],
        &[0, 1],
        &[0.9, 0.1],
        &[10.0, 10.0],
        &[0, 10],
        &[10, 20],
        &shared_fragments(2),
        &single_window(),
    )
    .unwrap();
    assert_eq!(valid, vec![false, true]);
}

#[test]
fn test_proba_ties_broken_by_precursor_idx() {
    // The two proba are equal, so the lower precursor_idx wins.
    let valid = compete(
        &[500.0, 500.0],
        &[7, 3],
        &[0.5, 0.5],
        &[10.0, 10.0],
        &[0, 10],
        &[10, 20],
        &shared_fragments(2),
        &single_window(),
    )
    .unwrap();
    assert_eq!(valid, vec![false, true]);
}

#[test]
fn test_candidates_in_different_windows_do_not_compete() {
    // The fragments and the RT are the same, but the windows are different.
    let valid = compete(
        &[100.0, 200.0],
        &[0, 1],
        &[0.1, 0.2],
        &[10.0, 10.0],
        &[0, 10],
        &[10, 20],
        &shared_fragments(2),
        &two_windows(),
    )
    .unwrap();
    assert_eq!(valid, vec![true, true]);
}

#[test]
fn test_candidates_in_a_window_overlap_compete_only_with_each_other() {
    // windows [90, 110) and [105, 130): 107 and 108 are in both, 100 and 120 in one each
    let windows = [[90.0, 110.0], [105.0, 130.0]];
    let valid = compete(
        &[100.0, 107.0, 108.0, 120.0],
        &[0, 1, 2, 3],
        &[0.1, 0.2, 0.3, 0.4],
        &[10.0; 4],
        &[0, 10, 20, 30],
        &[10, 20, 30, 40],
        &shared_fragments(4),
        &windows,
    )
    .unwrap();
    assert_eq!(valid, vec![true, true, false, true]);
}

#[test]
fn test_compete_for_fragments_empty() {
    let valid = compete(&[], &[], &[], &[], &[], &[], &[], &single_window()).unwrap();
    assert!(valid.is_empty());
}

#[test]
fn test_compete_for_fragments_mismatched_lengths() {
    let result = compete(
        &[500.0, 500.0],
        &[0, 1],
        &[0.1],
        &[10.0, 10.0],
        &[0, 1],
        &[1, 2],
        &[100.0],
        &single_window(),
    );
    assert!(result.is_err());
}

#[test]
fn test_compete_for_fragments_out_of_bounds_fragment_range() {
    // The stop index is greater than the length of fragment_mz.
    let result = compete(
        &[500.0, 500.0],
        &[0, 1],
        &[0.1, 0.2],
        &[10.0, 10.0],
        &[0, 1],
        &[1, 11],
        &[100.0; 10],
        &single_window(),
    );
    assert!(result.is_err());

    // The start index is greater than the stop index.
    let result = compete(
        &[500.0, 500.0],
        &[0, 1],
        &[0.1, 0.2],
        &[10.0, 10.0],
        &[5, 0],
        &[3, 1],
        &[100.0; 10],
        &single_window(),
    );
    assert!(result.is_err());
}

#[test]
fn test_nan_precursor_mz_is_rejected() {
    let error = compete(
        &[500.0, f32::NAN],
        &[0, 1],
        &[0.1, 0.2],
        &[10.0, 10.0],
        &[0, 10],
        &[10, 20],
        &shared_fragments(2),
        &single_window(),
    )
    .unwrap_err();
    assert!(error.contains("precursor_mz"), "{error}");
}

#[test]
fn test_nan_proba_is_rejected() {
    let error = compete(
        &[500.0, 500.0],
        &[0, 1],
        &[f64::NAN, 0.2],
        &[10.0, 10.0],
        &[0, 10],
        &[10, 20],
        &shared_fragments(2),
        &single_window(),
    )
    .unwrap_err();
    assert!(error.contains("proba"), "{error}");
}

#[test]
fn test_nan_rt_observed_is_rejected() {
    let error = compete(
        &[500.0, 500.0],
        &[0, 1],
        &[0.1, 0.2],
        &[10.0, f32::NAN],
        &[0, 10],
        &[10, 20],
        &shared_fragments(2),
        &single_window(),
    )
    .unwrap_err();
    assert!(error.contains("rt_observed"), "{error}");
}

#[test]
fn test_nan_fragment_mz_is_rejected() {
    let mut fragment_mz = shared_fragments(2);
    fragment_mz[3] = f32::NAN;
    let error = compete(
        &[500.0, 500.0],
        &[0, 1],
        &[0.1, 0.2],
        &[10.0, 10.0],
        &[0, 10],
        &[10, 20],
        &fragment_mz,
        &single_window(),
    )
    .unwrap_err();
    assert!(error.contains("fragment_mz"), "{error}");
}

#[test]
fn test_overlap_threshold_boundary() {
    let windows = single_window();

    // Two shared ions. This is one less than the threshold.
    let valid = compete(
        &[500.0, 500.0],
        &[0, 1],
        &[0.1, 0.2],
        &[10.0, 10.0],
        &[0, 3],
        &[3, 6],
        &[100.0, 101.0, 102.0, 100.0, 101.0, 999.0],
        &windows,
    )
    .unwrap();
    assert_eq!(valid, vec![true, true]);

    // Exactly at the threshold.
    let valid = compete(
        &[500.0, 500.0],
        &[0, 1],
        &[0.1, 0.2],
        &[10.0, 10.0],
        &[0, 3],
        &[3, 6],
        &[100.0, 101.0, 102.0, 100.0, 101.0, 102.0],
        &windows,
    )
    .unwrap();
    assert_eq!(valid, vec![true, false]);
}

#[test]
fn test_rt_tolerance_boundary() {
    let windows = single_window();
    let fragment_mz = shared_fragments(2);

    // Exactly at the tolerance. The tolerance is exclusive.
    let valid = compete(
        &[500.0, 500.0],
        &[0, 1],
        &[0.1, 0.2],
        &[10.0, 13.0],
        &[0, 10],
        &[10, 20],
        &fragment_mz,
        &windows,
    )
    .unwrap();
    assert_eq!(valid, vec![true, true]);

    // Just inside the tolerance.
    let valid = compete(
        &[500.0, 500.0],
        &[0, 1],
        &[0.1, 0.2],
        &[10.0, 12.9],
        &[0, 10],
        &[10, 20],
        &fragment_mz,
        &windows,
    )
    .unwrap();
    assert_eq!(valid, vec![true, false]);
}

#[test]
fn test_mass_tolerance_boundary() {
    let windows = single_window();
    let bases = [1_000_000.0_f32, 2_000_000.0, 3_000_000.0];

    // Three pairs at approximately 20 ppm. This is outside the 15 ppm tolerance.
    let above: Vec<f32> = bases
        .iter()
        .copied()
        .chain(bases.iter().map(|&b| b + b * 20.0 / 1e6))
        .collect();
    let valid = compete(
        &[500.0, 500.0],
        &[0, 1],
        &[0.1, 0.2],
        &[10.0, 10.0],
        &[0, 3],
        &[3, 6],
        &above,
        &windows,
    )
    .unwrap();
    assert_eq!(valid, vec![true, true]);

    // The same pairs at approximately 10 ppm. This is inside the tolerance.
    let below: Vec<f32> = bases
        .iter()
        .copied()
        .chain(bases.iter().map(|&b| b + b * 10.0 / 1e6))
        .collect();
    let valid = compete(
        &[500.0, 500.0],
        &[0, 1],
        &[0.1, 0.2],
        &[10.0, 10.0],
        &[0, 3],
        &[3, 6],
        &below,
        &windows,
    )
    .unwrap();
    assert_eq!(valid, vec![true, false]);
}

/// Lets candidates that share all ions at the same RT in one window compete, with the given
/// near-tie settings.
fn compete_near_tie(proba: &[f64], tie_ratio: f64, tie_group: &[i64]) -> Result<Vec<bool>, String> {
    let n = proba.len();
    let idx: Vec<i64> = (0..n as i64).collect();
    compete_for_fragments(
        &vec![500.0; n],
        &idx,
        proba,
        &vec![10.0; n],
        &idx.iter().map(|i| i * 10).collect::<Vec<_>>(),
        &idx.iter().map(|i| (i + 1) * 10).collect::<Vec<_>>(),
        &shared_fragments(n),
        &WindowGroups::new(&single_window()),
        3.0,
        15.0,
        tie_ratio,
        tie_group,
    )
}

#[test]
fn test_near_tie_removes_the_winner_too() {
    // Given: the best candidate is 2 times better than the second and 10 times better than the
    // third
    let proba = [0.01, 0.02, 0.1];

    // When: they compete with a tie ratio of 3
    let valid = compete_near_tie(&proba, 3.0, &[]).unwrap();

    // Then: the second candidate is a near tie of the winner, so the winner is removed too, and
    // the candidates it invalidated stay removed
    assert_eq!(valid, vec![false, false, false]);
}

#[test]
fn test_tie_ratio_of_one_keeps_every_winner() {
    // Given: the best candidate is only 2 times better than the second
    let proba = [0.01, 0.02, 0.1];

    // When: they compete with a tie ratio of 1
    let valid = compete_near_tie(&proba, 1.0, &[]).unwrap();

    // Then: there is no near-tie rule, the best candidate wins
    assert_eq!(valid, vec![true, false, false]);
}

#[test]
fn test_near_tie_limit_is_exclusive() {
    // Given: the best candidate is exactly 2 times better than the second
    let proba = [0.01, 0.02, 0.1];

    // When: they compete with a tie ratio of 2
    let valid = compete_near_tie(&proba, 2.0, &[]).unwrap();

    // Then: exactly 2 times better is not a near tie, the winner stays
    assert_eq!(valid, vec![true, false, false]);
}

#[test]
fn test_near_tie_spares_candidates_of_the_same_group() {
    // Given: the best candidate is 2 times better than the other
    let proba = [0.01, 0.02];

    // When: they compete with a tie ratio of 3, in different groups and in the same group
    let different_groups = compete_near_tie(&proba, 3.0, &[7, 8]).unwrap();
    let same_group = compete_near_tie(&proba, 3.0, &[7, 7]).unwrap();

    // Then: in different groups both are removed. In the same group (e.g. two localizations of
    // a modification) the better one stays
    assert_eq!(different_groups, vec![false, false]);
    assert_eq!(same_group, vec![true, false]);
}

#[test]
fn test_near_tie_with_another_group_removes_the_winner() {
    // Given: the winner has a near tie in its own group and a near tie in another group
    let proba = [0.01, 0.02, 0.02];
    let tie_group = [7, 7, 8];

    // When: they compete with a tie ratio of 3
    let valid = compete_near_tie(&proba, 3.0, &tie_group).unwrap();

    // Then: the near tie of the other group removes the winner
    assert_eq!(valid, vec![false, false, false]);
}

#[test]
fn test_tie_group_needs_one_value_per_candidate() {
    let err = compete_near_tie(&[0.01, 0.02], 3.0, &[7]).unwrap_err();
    assert!(err.contains("tie_group"), "{err}");
}

#[test]
fn test_nan_tie_ratio_is_rejected() {
    let err = compete_near_tie(&[0.01, 0.02], f64::NAN, &[]).unwrap_err();
    assert!(err.contains("tie_ratio"), "{err}");
}

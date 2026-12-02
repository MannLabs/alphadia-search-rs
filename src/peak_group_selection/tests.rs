use super::algorithm::{add_rt_log_prior, candidate_cycle_limits, find_local_maxima};
use super::SelectionParameters;
use numpy::ndarray::arr1;

#[test]
fn test_find_local_maxima_multiple_peaks() {
    // Local maxima at indices 2, 4 and 8
    let array = arr1(&[1.0, 2.0, 3.0, 2.0, 5.0, 3.0, 2.0, 4.0, 7.0, 5.0, 3.0, 2.0]);
    let offset = 10;
    let (indices, values) = find_local_maxima(&array, offset);

    assert_eq!(indices, vec![18, 14, 12]);
    assert_eq!(values, vec![7.0, 5.0, 3.0]);
}

#[test]
fn test_find_local_maxima_narrow_peak_with_noisy_shoulders() {
    // A one-cycle peak whose points two cycles away are higher than the direct neighbours.
    let array = arr1(&[0.0, 1.0, 0.5, 4.0, 0.6, 1.0, 0.0]);
    let (indices, values) = find_local_maxima(&array, 0);

    assert_eq!(indices, vec![3, 1, 5]);
    assert_eq!(values, vec![4.0, 1.0, 1.0]);
}

#[test]
fn test_find_local_maxima_no_peaks() {
    let array = arr1(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
    let (indices, values) = find_local_maxima(&array, 0);

    assert!(indices.is_empty());
    assert!(values.is_empty());
}

#[test]
fn test_find_local_maxima_too_few_points() {
    let array = arr1(&[1.0, 2.0]);
    let (indices, values) = find_local_maxima(&array, 0);

    assert!(indices.is_empty());
    assert!(values.is_empty());
}

#[test]
fn test_find_local_maxima_edges_are_not_maxima() {
    let array = arr1(&[5.0, 1.0, 2.0, 1.0, 5.0]);
    let (indices, values) = find_local_maxima(&array, 0);

    assert_eq!(indices, vec![2]);
    assert_eq!(values, vec![2.0]);
}

#[test]
fn test_find_local_maxima_flat_regions() {
    let array = arr1(&[1.0, 2.0, 5.0, 5.0, 5.0, 2.0, 1.0]);
    let (indices, values) = find_local_maxima(&array, 0);

    assert!(indices.is_empty());
    assert!(values.is_empty());
}

#[test]
fn test_parameter_defaults() {
    let params = SelectionParameters::default();

    // Verify all default values
    assert_eq!(params.fwhm_rt, 3.0);
    assert_eq!(params.kernel_size, 20);
    assert_eq!(params.peak_length, 5);
    assert_eq!(params.mass_tolerance, 7.0);
    assert_eq!(params.rt_tolerance, 200.0);
    assert_eq!(params.candidate_count, 3);
}

#[test]
fn test_candidate_cycle_limits_apex_near_run_start() {
    assert_eq!(candidate_cycle_limits(2, 5, 100), (0, 8));
}

#[test]
fn test_candidate_cycle_limits_apex_near_run_end() {
    assert_eq!(candidate_cycle_limits(97, 5, 100), (92, 100));
}

#[test]
fn test_candidate_cycle_limits_interior() {
    assert_eq!(candidate_cycle_limits(50, 5, 100), (45, 56));
}

#[test]
fn test_rt_prior_and_score_cutoff_default_to_off() {
    let params = SelectionParameters::default();
    assert_eq!(params.rt_prior, None);
    assert_eq!(params.score_cutoff, None);
}

#[test]
fn test_rt_log_prior_is_zero_at_the_predicted_rt_and_falls_symmetrically() {
    // Cycles every 10 s, predicted RT 50 s, Student-t prior with scale 10 s and 5 degrees of freedom.
    let rt = arr1(&[0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0]);
    let mut score = arr1(&[1.0, 1.0, 1.0, 1.0, 1.0]);
    add_rt_log_prior(&mut score, &rt, 3, 50.0, 10.0, 5.0);

    // Cycles 3..8 are 30, 40, 50, 60, 70 s.
    let at_one_scale = -3.0 * (1.0f32 + 1.0 / 5.0).ln();
    let at_two_scales = -3.0 * (1.0f32 + 4.0 / 5.0).ln();
    let expected = [
        1.0 + at_two_scales,
        1.0 + at_one_scale,
        1.0,
        1.0 + at_one_scale,
        1.0 + at_two_scales,
    ];
    for (value, expected) in score.iter().zip(expected) {
        assert!((value - expected).abs() < 1e-5, "{value} != {expected}");
    }
}

#[test]
fn test_rt_log_prior_moves_the_best_peak_towards_the_predicted_rt() {
    // Two equal peaks at cycles 1 and 5, the predicted RT at cycle 5.
    let rt = arr1(&[0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0]);
    let mut score = arr1(&[0.0, 5.0, 0.0, 0.0, 0.0, 5.0, 0.0]);
    add_rt_log_prior(&mut score, &rt, 0, 50.0, 10.0, 5.0);

    let (indices, _) = find_local_maxima(&score, 0);
    assert_eq!(indices[0], 5);
}

#[test]
fn test_search_keeps_only_candidates_above_the_score_cutoff() {
    use crate::peak_group_scoring::tests::feature_sets::{dia_data, library};
    use crate::peak_group_selection::search;

    // Given: the candidates that selection finds without a cutoff
    let (dia_data, library) = (dia_data(), library());
    let all = search(&SelectionParameters::default(), &dia_data, &library);
    let best_score = all
        .iter()
        .map(|c| c.score)
        .fold(f32::NEG_INFINITY, f32::max);
    assert!(all.len() >= 1);

    // When: the cutoff is the best score, or a value just below the best score
    let search_with_cutoff = |score_cutoff: f32| {
        let params = SelectionParameters {
            score_cutoff: Some(score_cutoff),
            ..SelectionParameters::default()
        };
        search(&params, &dia_data, &library)
    };
    let at_best = search_with_cutoff(best_score);
    let below_best = search_with_cutoff(best_score - 1e-3 * best_score.abs().max(1.0));

    // Then: a candidate with a score equal to the cutoff is removed. The best candidate above the cutoff keeps rank 0.
    assert!(at_best.is_empty());
    let ranks: Vec<usize> = below_best.iter().map(|c| c.rank).collect();
    assert_eq!(ranks, vec![0]);
}

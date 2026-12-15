use super::algorithm::{
    add_rt_log_prior, apex_window, best_window_score, candidate_cycle_limits, find_local_maxima,
    find_local_maxima_2d, matched_filter_score, selection_evidence, separate_peaks, separate_peaks_2d,
};
use super::parameters::SelectionParameters;
use crate::kernel::GaussianKernel;
use crate::traits::MobilityBinnedXics;
use numpy::ndarray::Array3;
use numpy::ndarray::{arr1, arr2, Array2};
use pyo3::types::{PyDict, PyDictMethods};
use pyo3::Python;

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
    let params = SelectionParameters::new();

    // Verify all default values
    assert_eq!(params.fwhm_rt, 3.0);
    assert_eq!(params.kernel_size, 20);
    assert_eq!(params.peak_length, 5);
    assert_eq!(params.mass_tolerance, 7.0);
    assert_eq!(params.rt_tolerance, 200.0);
    assert_eq!(params.candidate_count, 3);
}

#[test]
fn test_parameter_internal_modification() {
    let mut params = SelectionParameters::new();

    // Test that we can still modify parameters internally in Rust
    // (This is for internal Rust usage, not Python)
    params.fwhm_rt = 5.0;
    params.kernel_size = 30;
    params.peak_length = 8;
    params.mass_tolerance = 12.0;
    params.rt_tolerance = 300.0;
    params.candidate_count = 4;

    assert_eq!(params.fwhm_rt, 5.0);
    assert_eq!(params.kernel_size, 30);
    assert_eq!(params.peak_length, 8);
    assert_eq!(params.mass_tolerance, 12.0);
    assert_eq!(params.rt_tolerance, 300.0);
    assert_eq!(params.candidate_count, 4);
}

#[test]
fn test_update_method_partial() {
    pyo3::Python::initialize();
    Python::attach(|py| {
        let mut params = SelectionParameters::new();

        // Update only one parameter
        let dict = PyDict::new(py);
        dict.set_item("rt_tolerance", 150.0).unwrap();

        params.update(&dict).unwrap();

        // Verify only the updated parameter changed
        assert_eq!(params.rt_tolerance, 150.0);
    });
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
fn test_score_cutoff_defaults_to_off_and_can_be_unset() {
    // Given: the default parameters without a score cutoff, then with the score cutoff 1.5
    let mut params = SelectionParameters::new();
    assert_eq!(params.score_cutoff, None);
    params.score_cutoff = Some(1.5);

    Python::initialize();
    Python::attach(|py| {
        // When: the parameters are updated from a config with the score cutoff None
        let config = PyDict::new(py);
        config.set_item("score_cutoff", py.None()).unwrap();
        params.update(&config).unwrap();

        // Then: the parameters have no score cutoff
        assert_eq!(params.score_cutoff, None);
    });
}

#[test]
fn test_rt_prior_defaults_to_off() {
    let params = SelectionParameters::new();
    assert_eq!(params.rt_prior, None);
}

#[test]
fn test_rt_prior_parameters_update() {
    Python::initialize();
    Python::attach(|py| {
        let mut params = SelectionParameters::new();
        let with_prior = PyDict::new(py);
        with_prior.set_item("rt_prior", (20.0, 5.0)).unwrap();
        params.update(&with_prior).unwrap();
        assert_eq!(params.rt_prior, Some((20.0, 5.0)));

        let without_prior = PyDict::new(py);
        without_prior.set_item("rt_prior", py.None()).unwrap();
        params.update(&without_prior).unwrap();
        assert_eq!(params.rt_prior, None);
    });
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

    // Given: the candidates that selection finds without a cutoff
    let (dia_data, library) = (dia_data(), library());
    let all = super::algorithm::search_generic(&SelectionParameters::new(), &dia_data, &library);
    let best_score = all
        .iter()
        .map(|c| c.score)
        .fold(f32::NEG_INFINITY, f32::max);
    assert!(all.len() >= 1);

    // When: the cutoff is the best score, or a value just below the best score
    let search_with_cutoff = |score_cutoff: f32| {
        let mut params = SelectionParameters::new();
        params.score_cutoff = Some(score_cutoff);
        super::algorithm::search_generic(&params, &dia_data, &library)
    };
    let at_best = search_with_cutoff(best_score);
    let below_best = search_with_cutoff(best_score - 1e-3 * best_score.abs().max(1.0));

    // Then: a candidate with a score equal to the cutoff is removed. The best candidate above the cutoff keeps rank 0.
    assert!(at_best.is_empty());
    let ranks: Vec<usize> = below_best.iter().map(|c| c.rank).collect();
    assert_eq!(ranks, vec![0]);
}

#[test]
fn test_selection_evidence_reads_the_traces_around_the_apex() {
    // given: 4 fragments over 40 cycles; three have signal in the apex cycle 30, one of them also next to it, and
    // the fourth has signal far from the apex only
    let mut fragment_xics = Array2::<f32>::zeros((4, 40));
    fragment_xics[[0, 30]] = 10.0;
    fragment_xics[[1, 30]] = 10.0;
    fragment_xics[[1, 31]] = 5.0;
    fragment_xics[[2, 30]] = 10.0;
    fragment_xics[[3, 5]] = 10.0;
    let library_intensities = [4.0f32, 3.0, 2.0, 1.0];

    // when
    let evidence = selection_evidence(&fragment_xics, 30, &library_intensities, 2.5);

    // then
    let apex_coincidence = evidence.apex_coincidence;
    assert_eq!(evidence.abs_delta_rt, 2.5);
    assert!(apex_coincidence.apex_lib_excess > 0.8);
    assert!(apex_coincidence.apex_coincidence > 2.0);
    // cycle 5 is outside the 10 cycles on each side of the apex, so no trace has signal away from the peak
    assert!(apex_coincidence.flank_hit_rate < 0.05);
}

#[test]
fn test_selection_evidence_at_the_first_cycle_is_finite() {
    // given: an apex in the first cycle of the traces
    let mut fragment_xics = Array2::<f32>::zeros((2, 15));
    fragment_xics[[0, 0]] = 1.0;

    // when
    let evidence = selection_evidence(&fragment_xics, 0, &[1.0, 1.0], 0.0);

    // then
    assert!(evidence.values().iter().all(|value| value.is_finite()));
}

#[test]
fn test_search_with_too_few_identified_precursors_keeps_the_candidates_above_the_score_cutoff() {
    use crate::peak_group_scoring::tests::feature_sets::{dia_data, library};

    // Given: a library that is too small for an admission rule, and a cutoff just below the best score
    let (dia_data, library) = (dia_data(), library());
    let all = super::algorithm::search_generic(&SelectionParameters::new(), &dia_data, &library);
    let best = all
        .iter()
        .max_by(|a, b| a.score.total_cmp(&b.score))
        .unwrap();
    let mut params = SelectionParameters::new();
    params.score_cutoff = Some(best.score - 1e-3 * best.score.abs().max(1.0));

    // When: the search gets identified precursors
    let score_cutoff = params.score_cutoff.unwrap();
    let admitted = super::algorithm::search_with_admission_generic(
        &params,
        &dia_data,
        &library,
        score_cutoff,
        &[best.precursor_idx],
    );

    // Then: the candidates above the cutoff are kept, as without identified precursors
    let keys: Vec<(usize, usize)> = admitted.iter().map(|c| (c.precursor_idx, c.rank)).collect();
    assert_eq!(keys, vec![(best.precursor_idx, best.rank)]);
}

/// The maxima of `score` that are separate peaks, as indices into `score`.
fn separate_peaks_of(score: &[f32], min_prominence: f32, count: usize) -> Vec<usize> {
    let score = arr1(score);
    let (maxima_indices, _) = find_local_maxima(&score, 0);
    separate_peaks(&score, &maxima_indices, 0, min_prominence, count)
}

#[test]
fn test_separate_peaks_drops_a_ripple_on_the_tail_of_a_peak() {
    // Given: a peak at index 2 with a slowly falling tail, and a small maximum on the tail at index 6
    let score = [1.0, 20.0, 30.0, 24.0, 21.0, 19.0, 19.5, 18.0, 16.0, 1.0];

    // When: the separate peaks are selected with a prominence of 2
    let peaks = separate_peaks_of(&score, 2.0, 3);

    // Then: the maximum on the tail is not a peak, because the score falls only 0.5 below it towards the peak
    assert_eq!(peaks, vec![2]);
}

#[test]
fn test_separate_peaks_keeps_a_second_peak_after_a_valley() {
    // Given: a peak at index 2 and a lower peak at index 7, with a deep valley between them
    let score = [1.0, 20.0, 30.0, 12.0, 3.0, 4.0, 15.0, 22.0, 10.0, 1.0];

    // When: the separate peaks are selected with a prominence of 2
    let peaks = separate_peaks_of(&score, 2.0, 3);

    // Then: both peaks are candidates, the better one first
    assert_eq!(peaks, vec![2, 7]);
}

#[test]
fn test_separate_peaks_compares_with_every_better_peak() {
    // Given: two separate peaks at index 1 and 9, and a small maximum at index 7 on the rising side of the second
    let score = [1.0, 30.0, 2.0, 1.0, 2.0, 10.0, 17.0, 17.5, 17.0, 25.0, 1.0];

    // When: the separate peaks are selected with a prominence of 2
    let peaks = separate_peaks_of(&score, 2.0, 3);

    // Then: the small maximum has a valley towards the first peak but not towards the second, so it is no peak
    assert_eq!(peaks, vec![1, 9]);
}

#[test]
fn test_separate_peaks_without_prominence_keeps_the_best_maxima() {
    // Given: a peak with a small maximum on its tail
    let score = [1.0, 20.0, 30.0, 24.0, 21.0, 19.0, 19.5, 18.0, 16.0, 1.0];

    // When: the separate peaks are selected with a prominence of 0 and a count of 2
    let peaks = separate_peaks_of(&score, 0.0, 2);

    // Then: the two best local maxima are the result
    assert_eq!(peaks, vec![2, 6]);
}

#[test]
fn test_separate_peaks_stops_at_the_count() {
    // Given: three separate peaks
    let score = [1.0, 30.0, 1.0, 20.0, 1.0, 10.0, 1.0];

    // When: the separate peaks are selected with a count of 2
    let peaks = separate_peaks_of(&score, 2.0, 2);

    // Then: the two best peaks are the result
    assert_eq!(peaks, vec![1, 3]);
}

#[test]
fn test_min_prominence_default_and_update() {
    pyo3::Python::initialize();
    Python::attach(|py| {
        // Given: the default parameters
        let mut params = SelectionParameters::new();
        assert_eq!(params.min_prominence, 2.0);

        // When: the prominence is updated
        let dict = PyDict::new(py);
        dict.set_item("min_prominence", 0.0).unwrap();
        params.update(&dict).unwrap();

        // Then: the parameter has the new value
        assert_eq!(params.min_prominence, 0.0);
    });
}

/// Binned XICs of one fragment over 5 cycles, with bin `b` on the scans `10 * b..10 * (b + 1)`.
fn binned(num_bins: usize, peaks: &[(usize, usize, f32)]) -> MobilityBinnedXics {
    let mut xics = Array3::zeros((num_bins, 1, 5));
    for &(bin, cycle, intensity) in peaks {
        xics[[bin, 0, cycle]] = intensity;
    }
    MobilityBinnedXics {
        xics,
        scans: (0..num_bins).map(|bin| 10 * bin..10 * (bin + 1)).collect(),
    }
}

fn narrow_kernel() -> GaussianKernel {
    GaussianKernel::new(1.0, 1.0, 3, 1.0)
}

#[test]
fn test_best_window_score_keeps_the_window_of_the_peak() {
    // Given: a peak in bin 2 of 3 bins at cycle 2, and a weaker peak in bin 0 at cycle 2
    let binned_xics = binned(3, &[(2, 2, 1000.0), (0, 2, 10.0)]);

    // When: the score of every cycle in its best window is calculated
    let (score, scans) = best_window_score(&narrow_kernel(), &binned_xics, &[1.0]);

    // Then: cycle 2 has the window of bins 1-2, and its score is that of the peak in bin 2
    let scans = scans.unwrap();
    assert_eq!(scans[2], 10..30);
    let peak_only = best_window_score(&narrow_kernel(), &binned(1, &[(0, 2, 1000.0)]), &[1.0]).0;
    assert_eq!(score[2], peak_only[2]);
}

#[test]
fn test_best_window_score_with_one_bin_uses_the_bin() {
    // Given: one bin with a peak at cycle 1
    let binned_xics = binned(1, &[(0, 1, 100.0)]);

    // When: the score of every cycle in its best window is calculated
    let (score, scans) = best_window_score(&narrow_kernel(), &binned_xics, &[1.0]);

    // Then: every cycle has the window of the bin, and the peak cycle has the best score
    assert!(scans.unwrap().iter().all(|window| *window == (0..10)));
    assert!(score[1] > score[0] && score[1] > score[3]);
}

#[test]
fn test_best_window_score_without_bins_is_zero() {
    // Given: no bins
    let binned_xics = binned(0, &[]);

    // When: the score of every cycle in its best window is calculated
    let (score, _) = best_window_score(&narrow_kernel(), &binned_xics, &[1.0]);

    // Then: every cycle has a score of zero
    assert_eq!(score.to_vec(), vec![0.0; 5]);
}

#[test]
fn test_mobility_peak_tolerance_default_and_update() {
    pyo3::Python::initialize();
    Python::attach(|py| {
        // Given: the default parameters, which score one window of the mobility tolerance
        let mut params = SelectionParameters::new();
        assert_eq!(params.mobility_peak_tolerance, f32::INFINITY);

        // When: the mobility peak tolerance is updated
        let dict = PyDict::new(py);
        dict.set_item("mobility_peak_tolerance", 0.015).unwrap();
        params.update(&dict).unwrap();

        // Then: the parameter has the new value, and a negative value is an error
        assert_eq!(params.mobility_peak_tolerance, 0.015);
        dict.set_item("mobility_peak_tolerance", -1.0).unwrap();
        assert!(params.update(&dict).is_err());
    });
}

#[test]
fn test_best_window_score_is_the_same_with_and_without_empty_fragment_rows() {
    // Given: three bins with signal of fragment 0 only, once with a second fragment row without signal
    let peaks = [(0, 1, 50.0), (1, 2, 300.0), (2, 3, 20.0)];
    let one_fragment = binned(3, &peaks);
    let mut xics = Array3::zeros((3, 2, 5));
    for &(bin, cycle, intensity) in &peaks {
        xics[[bin, 0, cycle]] = intensity;
    }
    let with_empty_row = MobilityBinnedXics {
        xics,
        scans: one_fragment.scans.clone(),
    };

    // When: the scores are calculated with an intensity of 0 for the empty fragment
    let (expected, expected_scans) = best_window_score(&narrow_kernel(), &one_fragment, &[1.0]);
    let (score, scans) = best_window_score(&narrow_kernel(), &with_empty_row, &[1.0, 0.0]);

    // Then: the empty row changes nothing
    assert_eq!(score, expected);
    assert_eq!(scans, expected_scans);
}

#[test]
fn test_matched_filter_score_is_best_in_the_bin_of_the_peak() {
    // Given: a peak in bin 2 of 5 bins at cycle 2
    let binned_xics = binned(5, &[(2, 2, 1000.0)]);

    // When: the matched filter score is calculated
    let score = matched_filter_score(&narrow_kernel(), &binned_xics, &[1.0]);

    // Then: at cycle 2 the score is best in bin 2, the same in its neighbours, and zero two bins away
    assert_eq!(score.dim(), (5, 5));
    assert!(score[[2, 2]] > score[[1, 2]]);
    assert_eq!(score[[1, 2]], score[[3, 2]]);
    assert!(score[[1, 2]] > 0.0);
    assert_eq!(score[[0, 2]], 0.0);
}

#[test]
fn test_find_local_maxima_2d_in_descending_order() {
    // Given: a score with maxima at (0, 1) and (2, 3), and its highest value in the last cycle
    let score = arr2(&[
        [0.0, 5.0, 1.0, 0.0, 9.0],
        [0.0, 1.0, 1.0, 1.0, 0.0],
        [0.0, 0.5, 0.0, 7.0, 0.0],
    ]);

    // When: the local maxima are found
    let maxima = find_local_maxima_2d(&score);

    // Then: the border bin 0 holds a maximum, the last cycle holds none, and the better maximum is first
    assert_eq!(maxima, vec![(2, 3), (0, 1)]);
}

#[test]
fn test_separate_peaks_2d_keeps_coeluting_peaks_at_different_mobility() {
    // Given: two coeluting peaks in bins 0 and 3, with a mobility valley between them
    let score = arr2(&[
        [0.0, 8.0, 0.0],
        [0.0, 3.0, 0.0],
        [0.0, 3.0, 0.0],
        [0.0, 6.0, 0.0],
    ]);
    let maxima = find_local_maxima_2d(&score);

    // When: the separate peaks are selected
    let peaks = separate_peaks_2d(&score, &maxima, 2.0, 3);

    // Then: both peaks are candidates
    assert_eq!(peaks, vec![(0, 1), (3, 1)]);
}

#[test]
fn test_separate_peaks_2d_rejects_a_peak_without_valley() {
    // Given: a better peak at bin 0, cycle 1 and a smaller maximum at bin 1, cycle 3 on its tail
    let score = arr2(&[
        [0.0, 9.0, 8.0, 7.0, 6.0, 0.0],
        [0.0, 7.0, 7.5, 8.2, 6.0, 0.0],
    ]);
    let maxima = find_local_maxima_2d(&score);
    assert_eq!(maxima, vec![(0, 1), (1, 3)]);

    // When: the separate peaks are selected with a prominence of 2
    let peaks = separate_peaks_2d(&score, &maxima, 2.0, 3);

    // Then: the maximum on the tail is not a candidate
    assert_eq!(peaks, vec![(0, 1)]);
}

#[test]
fn test_apex_window_is_centred_on_the_mobility_apex() {
    // Given: 4 bins of 10 scans and scores at cycle 0 that are symmetric around bin 1, or higher towards bin 2
    let scans: Vec<_> = (0..4).map(|bin| 10 * bin..10 * (bin + 1)).collect();
    let symmetric = arr2(&[[2.0], [4.0], [2.0], [0.0]]);
    let towards_bin_2 = arr2(&[[2.0], [4.0], [3.0], [0.0]]);

    // When: the windows of the peak in bin 1 are calculated
    let centred = apex_window(&symmetric, &scans, 1, 0);
    let shifted = apex_window(&towards_bin_2, &scans, 1, 0);

    // Then: the windows are two bins wide around the apex, which moves towards the higher neighbour
    assert_eq!(centred, 5..25);
    assert_eq!(shifted, 7..27);
}

#[test]
fn test_apex_window_in_a_border_bin_stays_within_the_scans() {
    // Given: 3 bins of 10 scans with the best score in the first bin
    let scans: Vec<_> = (0..3).map(|bin| 10 * bin..10 * (bin + 1)).collect();
    let score = arr2(&[[4.0], [2.0], [0.0]]);

    // When: the window of the peak in bin 0 is calculated
    let window = apex_window(&score, &scans, 0, 0);

    // Then: the window starts at the first scan
    assert_eq!(window, 0..15);
}

#[test]
fn test_mobility_matched_filter_default_and_update() {
    pyo3::Python::initialize();
    Python::attach(|py| {
        // Given: the default parameters, which select the best window per cycle
        let mut params = SelectionParameters::new();
        assert!(!params.mobility_matched_filter);

        // When: the matched filter is switched on
        let dict = PyDict::new(py);
        dict.set_item("mobility_matched_filter", true).unwrap();
        params.update(&dict).unwrap();

        // Then: the parameter has the new value
        assert!(params.mobility_matched_filter);
    });
}

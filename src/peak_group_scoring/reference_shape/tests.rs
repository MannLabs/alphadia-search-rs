use super::*;
use crate::peak_group_scoring::feature_block::FeatureBlock;

const HALF_WIDTH: usize = 10;
const PEAK_SIGMA: f32 = 1.5;

/// XICs over 2 * HALF_WIDTH + 1 cycles: each fragment a Gaussian peak at the apex of the given height. Returns the
/// XICs and the column of the apex.
fn peaks(heights: &[f32]) -> (Array2<f32>, usize) {
    let cycles = 2 * HALF_WIDTH + 1;
    let xic = Array2::from_shape_fn((heights.len(), cycles), |(f, c)| {
        let distance = (c as f32 - HALF_WIDTH as f32) / PEAK_SIGMA;
        heights[f] * (-0.5 * distance * distance).exp()
    });
    (xic, HALF_WIDTH)
}

#[test]
fn test_fragments_that_follow_the_library_coelute_and_fit() {
    // Given: six fragments with peaks at the apex in the proportions of the library
    let library = [6.0f32, 5.0, 4.0, 3.0, 2.0, 1.0];
    let (xic, apex) = peaks(&library.map(|x| 100.0 * x));

    // When: the features are calculated
    let features = calculate_reference_shape_features(&xic, apex, &library);

    // Then: every fragment co-elutes with the references, the fit explains all intensity, and the apex stands out
    assert!(features.ref_best_1 > 0.99);
    assert!(features.ref_weighted_lib > 0.99);
    assert_eq!(features.ref_weighted_coeluting, 6.0);
    assert!(features.ref_fit_cosine > 0.99);
    assert!(features.ref_fit_residual.abs() < 0.05);
    assert_eq!(features.ref_weighted_apex_off, 0.0);
    assert_eq!(features.ref_snr_count, 6.0);
    assert_eq!(features.ref_missing_lib, 0.0);
}

#[test]
fn test_two_coeluting_fragments_keep_a_reference_without_the_others() {
    // Given: of six fragments only the third and fourth strongest have a peak, the others no signal
    let library = [6.0f32, 5.0, 4.0, 3.0, 2.0, 1.0];
    let (xic, apex) = peaks(&[0.0, 0.0, 400.0, 300.0, 0.0, 0.0]);

    // When: the features are calculated
    let features = calculate_reference_shape_features(&xic, apex, &library);

    // Then: one of the two is the best fragment, the other co-elutes with it, and the fragments without signal
    // count as missing by their library share
    assert!(features.ref_best_rank == 2.0 || features.ref_best_rank == 3.0);
    assert!(features.ref_best_1 > 0.99);
    assert!(features.ref_best_2.abs() < 1e-6);
    assert!((features.ref_missing_lib - 14.0 / 21.0).abs() < 1e-6);
}

#[test]
fn test_the_fragments_are_ranked_by_library_intensity() {
    // Given: the same peaks with the fragments in another order, library and XIC rows alike
    let library = [6.0f32, 5.0, 4.0, 3.0, 2.0, 1.0];
    let heights = [0.0, 0.0, 400.0, 300.0, 0.0, 0.0];
    let (xic, apex) = peaks(&heights);
    let order = [5, 0, 3, 1, 4, 2];
    let (shuffled_xic, _) = peaks(&order.map(|f| heights[f]));

    // When: the features are calculated in both orders
    let features = calculate_reference_shape_features(&xic, apex, &library);
    let shuffled_library = order.map(|f| library[f]);
    let shuffled = calculate_reference_shape_features(&shuffled_xic, apex, &shuffled_library);

    // Then: they are the same
    assert_eq!(features, shuffled);
}

#[test]
fn test_inputs_that_do_not_match_give_the_default() {
    // Given: XICs of three fragments and a library of two, and an apex too close to the start of the XICs
    let (xic, apex) = peaks(&[1.0, 1.0, 1.0]);

    // When: the features are calculated
    let mismatched = calculate_reference_shape_features(&xic, apex, &[1.0, 1.0]);
    let at_the_start = calculate_reference_shape_features(&xic, NEAR, &[1.0, 1.0, 1.0]);

    // Then: all are 0
    assert_eq!(mismatched, ReferenceShapeFeatures::default());
    assert_eq!(at_the_start, ReferenceShapeFeatures::default());
}

#[test]
fn test_xics_without_signal_give_finite_features() {
    // Given: XICs without signal
    let xic = Array2::<f32>::zeros((4, 2 * HALF_WIDTH + 1));

    // When: the features are calculated
    let features = calculate_reference_shape_features(&xic, HALF_WIDTH, &[1.0, 1.0, 1.0, 1.0]);

    // Then: every feature is finite and every fragment is missing
    assert!(features.values().iter().all(|value| value.is_finite()));
    assert!((features.ref_missing_lib - 1.0).abs() < 1e-6);
}

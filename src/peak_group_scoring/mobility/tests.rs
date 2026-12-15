use super::*;
use numpy::ndarray::arr2;

/// 21 scans from 1.0 down to 0.8 1/K0, 0.01 apart.
fn mobility() -> Vec<f32> {
    (0..21).map(|i| 1.0 - 0.01 * i as f32).collect()
}

/// A Gaussian peak on the scans of `mobility()` at scan `center`, with `height`.
fn peak(center: f32, height: f32) -> Vec<f32> {
    (0..21)
        .map(|i| height * (-0.5 * ((i as f32 - center) / 2.0).powi(2)).exp())
        .collect()
}

fn mobilograms(rows: &[Vec<f32>], ms1: Vec<f32>) -> Mobilograms {
    let fragments =
        Array2::from_shape_vec((rows.len(), 21), rows.iter().flatten().copied().collect()).unwrap();
    Mobilograms {
        mobility: mobility(),
        fragments,
        ms1,
    }
}

#[test]
fn test_fragments_of_one_peak_are_comobile_and_centred() {
    // Given: three fragments and the MS1 peak at scan 10 (0.9 1/K0), expected at 0.91
    let data = mobilograms(
        &[peak(10.0, 100.0), peak(10.0, 50.0), peak(10.0, 20.0)],
        peak(10.0, 300.0),
    );

    // When
    let features = calculate_mobility_features(&data, 0.91);

    // Then
    assert!(features.mobility_corr > 0.99);
    assert_eq!(features.mobility_comobile_share, 1.0);
    assert!((features.mobility_apex_delta - 0.01).abs() < 1e-5);
    assert!(features.mobility_apex_spread < 1e-5);
    assert!(features.mobility_ms1_corr > 0.99);
    assert!(features.mobility_fwhm > 0.03 && features.mobility_fwhm < 0.08);
}

#[test]
fn test_a_fragment_at_another_mobility_lowers_the_correlation_and_spreads_the_apexes() {
    // Given: two fragments at scan 5 and one equally strong fragment at scan 15
    let shared = mobilograms(
        &[peak(5.0, 100.0), peak(5.0, 100.0), peak(5.0, 100.0)],
        vec![],
    );
    let split = mobilograms(
        &[peak(5.0, 100.0), peak(5.0, 100.0), peak(15.0, 100.0)],
        vec![],
    );

    // When
    let (shared, split) = (
        calculate_mobility_features(&shared, 0.95),
        calculate_mobility_features(&split, 0.95),
    );

    // Then
    assert!(split.mobility_corr < shared.mobility_corr);
    assert!(split.mobility_comobile_share < shared.mobility_comobile_share);
    assert!(split.mobility_apex_spread > 0.04);
    assert_eq!(split.mobility_ms1_corr, 0.0);
}

#[test]
fn test_mobilograms_without_signal_give_zero_features() {
    // Given: two fragments without signal
    let empty = mobilograms(&[vec![0.0; 21], vec![0.0; 21]], vec![0.0; 21]);

    // When
    let features = calculate_mobility_features(&empty, 0.9);

    // Then
    assert_eq!(features, MobilityFeatures::default());
}

#[test]
fn test_apex_cycles_stay_within_the_candidate() {
    // Given: an apex at the first cycle of the candidate and one in the middle
    let (at_start, in_middle) = ((5, 5, 12), (5, 8, 12));

    // When
    let cycles = (
        apex_cycles(at_start.0, at_start.1, at_start.2),
        apex_cycles(in_middle.0, in_middle.1, in_middle.2),
    );

    // Then
    assert_eq!(cycles, ((5, 7), (7, 10)));
}

#[test]
fn test_observed_fwhm_is_the_width_of_the_summed_peak() {
    // Given: two fragments of one peak at scan 10, with a sigma of 2 scans (0.02 1/K0)
    let data = mobilograms(&[peak(10.0, 100.0), peak(10.0, 50.0)], vec![]);

    // When: the observed width at half maximum is calculated
    let width = observed_fwhm(&data).unwrap();

    // Then: it is the same width as the feature, near 2.355 sigma widened by the smoothing
    assert_eq!(width, calculate_mobility_features(&data, 0.9).mobility_fwhm);
    assert!(width > 0.04 && width < 0.08);
}

#[test]
fn test_observed_fwhm_without_signal_is_none() {
    // Given: a fragment without signal and mobilograms without fragments
    let empty_fragment = mobilograms(&[vec![0.0; 21]], vec![]);
    let no_fragments = mobilograms(&[], vec![]);

    // When: the observed widths are calculated
    let widths = [observed_fwhm(&empty_fragment), observed_fwhm(&no_fragments)];

    // Then: there is no width
    assert_eq!(widths, [None, None]);
}

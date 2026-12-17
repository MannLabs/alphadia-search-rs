use super::*;
use crate::dia_data::DIAData;
use crate::isotope::MPLUS1;
use numpy::ndarray::array;

const OBSERVATIONS: [(usize, ()); 4] = [(0, ()), (1, ()), (2, ()), (3, ())];

fn isolated(
    windows: &[[bool; N_PRECURSOR_ISOTOPES]],
    mass: f32,
) -> IsolatedPrecursor<'static, DIAData> {
    IsolatedPrecursor {
        mass,
        windows: windows
            .iter()
            .enumerate()
            .map(|(index, &isolates)| IsolatedWindow {
                observations: &OBSERVATIONS[index..=index],
                transmission: isolates.map(|i| if i { 1.0 } else { 0.0 }),
            })
            .collect(),
    }
}

#[test]
fn test_isotope_pattern_of_a_precursor_is_the_convolution_of_its_parts() {
    // Given a precursor of 1500 Da and a fragment of 600 Da
    let (whole, fragment, rest) = (
        isotope_pattern(1500.0),
        isotope_pattern(600.0),
        isotope_pattern(900.0),
    );

    // When / Then each isotope peak of the precursor is the sum over the splits between fragment and rest
    for k in 0..N_PRECURSOR_ISOTOPES {
        let convolved: f64 = (0..=k).map(|j| fragment[j] * rest[k - j]).sum();
        assert!(
            (convolved - whole[k]).abs() < 1e-9 * whole[k].max(1.0),
            "{k}: {convolved} vs {}",
            whole[k]
        );
    }
}

#[test]
fn test_isotope_pattern_matches_averagine() {
    // Given an averagine peptide of 1500 Da: M+1 / M0 = 0.83, M+2 / M0 = 0.40, M+3 / M0 = 0.14
    let pattern = isotope_pattern(1500.0);

    assert!((pattern[1] - 0.83).abs() < 0.03, "{}", pattern[1]);
    assert!((pattern[2] - 0.40).abs() < 0.03, "{}", pattern[2]);
    assert!((pattern[3] - 0.14).abs() < 0.02, "{}", pattern[3]);
}

#[test]
fn test_expected_signal_adds_up_over_windows_and_fragment_isotopes() {
    // Given a precursor whose M0 and M+1 are in the own window and whose M+2 is in the next window
    let isolation = isolated(
        &[
            [true, true, false, false, false],
            [false, false, true, false, false],
        ],
        1500.0,
    );

    // When the expected signal of a fragment is added over the windows and the fragment isotope peaks
    let fragment_mz = 600.0 + PROTON_MASS;
    let total: f64 = (0..2)
        .flat_map(|window| (0..=2).map(move |j| (window, j)))
        .map(|(window, j)| isolation.expected(window, fragment_mz, 1, j))
        .sum();

    // Then nothing of the isolated precursor peaks M0 to M+2 is lost
    let isolated_total: f64 = isotope_pattern(1500.0)[..3].iter().sum();
    assert!(
        (total - isolated_total).abs() < 1e-6,
        "{total} vs {isolated_total}"
    );
}

#[test]
fn test_monoisotopic_fragment_in_the_next_window_comes_from_heavy_atoms_off_the_fragment() {
    // Given a window that isolates only the M+1 precursor peak, and a fragment with 40 % of the precursor mass
    let isolation = isolated(
        &[
            [true, false, false, false, false],
            [false, true, false, false, false],
        ],
        1000.0,
    );
    let fragment_mz = 400.0 + PROTON_MASS;
    let precursor_mplus1 = isotope_pattern(1000.0)[1];

    // When / Then the monoisotopic fragment gets the share with the heavy atom off the fragment, the M+1 peak the rest
    assert!(
        (isolation.expected(1, fragment_mz, 1, MONOISOTOPIC) - 0.6 * precursor_mplus1).abs() < 1e-6
    );
    assert!((isolation.expected(1, fragment_mz, 1, MPLUS1) - 0.4 * precursor_mplus1).abs() < 1e-6);
}

#[test]
fn test_astral_transmission_has_a_sharp_lower_and_a_soft_upper_edge() {
    // Given the Astral transmission of a window from 500 to 502
    let t = |mz: f64| Transmission::ASTRAL.at(mz, 500.0, 502.0);

    // Then the centre is fully transmitted, the lower edge is sharp and the upper edge is soft
    assert!(t(501.0) > 0.999);
    assert!(t(499.8) < 0.05 && t(500.2) > 0.99);
    assert!((t(502.0) - 0.63).abs() < 0.01);
    assert!((t(502.2) - 0.39).abs() < 0.01);
}

#[test]
fn test_box_transmission_is_one_inside_the_limits_and_zero_outside() {
    let t = |mz: f64| Transmission::BOX.at(mz, 500.0, 502.0);
    assert_eq!(
        (t(499.99), t(500.0), t(501.99), t(502.0)),
        (0.0, 1.0, 1.0, 0.0)
    );
}

#[test]
fn test_matched_filter_is_the_least_squares_amplitude_of_its_rows() {
    // Given two rows of one fragment with expected signal 1 and 0.5 that observe 10 and 8
    let row = |window, expected| SignalRow {
        window,
        fragment: 0,
        isotope: MONOISOTOPIC,
        expected,
    };
    let rows = [row(0, 1.0), row(1, 0.5)];
    let xic = array![[10.0f32], [8.0]];
    let mz = array![[300.0f32], [300.1]];

    // When they are combined
    let (keys, estimate, estimate_mz) =
        matched_filter(&rows, &xic, Some(&mz), |r| r.fragment, true, None);

    // Then the estimate is (1 * 10 + 0.5 * 8) / (1 + 0.25), with the summed expected signal and the m/z of the
    // row with the larger weighted intensity
    assert_eq!(keys, vec![(0, 1.5)]);
    assert!((estimate[[0, 0]] - 14.0 / 1.25).abs() < 1e-5);
    assert_eq!(estimate_mz.unwrap()[[0, 0]], 300.0);
}

#[test]
fn test_matched_filter_uses_only_the_windows_acquired_in_a_cycle() {
    // Given two rows of one fragment with expected signal 1 and 0.5, in two cycles; the window of the second row is
    // of a later time segment and is acquired in the second cycle only
    let row = |window, expected| SignalRow {
        window,
        fragment: 0,
        isotope: MONOISOTOPIC,
        expected,
    };
    let rows = [row(0, 1.0), row(1, 0.5)];
    let xic = array![[10.0f32, 10.0], [0.0, 8.0]];
    let acquired = array![[true, true], [false, true]];

    // When they are combined
    let (_, estimate, _) = matched_filter(&rows, &xic, None, |r| r.fragment, true, Some(&acquired));

    // Then the first cycle is the estimate of the first row alone, and the second cycle that of both rows
    assert!((estimate[[0, 0]] - 10.0).abs() < 1e-5);
    assert!((estimate[[0, 1]] - 14.0 / 1.25).abs() < 1e-5);
}

#[test]
fn test_observation_weights_are_one_for_one_fully_transmitted_window() {
    // Given one window that transmits the whole precursor and the monoisotopic rows of three fragments
    let isolation = isolated(&[[true; N_PRECURSOR_ISOTOPES]], 1500.0);
    let rows: Vec<SignalRow> = (0..3)
        .map(|fragment| SignalRow {
            window: OWN_WINDOW,
            fragment,
            isotope: MONOISOTOPIC,
            expected: isolation.expected(
                OWN_WINDOW,
                300.0 + 100.0 * fragment as f32,
                1,
                MONOISOTOPIC,
            ),
        })
        .collect();

    // Then the weight of its observation is the mean of 1 / E over the fragments, which is close to 1
    let weights = isolation.observation_weights(&rows, 3);
    assert_eq!(weights.len(), 1);
    let mean_inverse: f64 = rows.iter().map(|r| 1.0 / r.expected).sum::<f64>() / 3.0;
    assert!((weights[0].1 as f64 - mean_inverse).abs() < 1e-5);
}

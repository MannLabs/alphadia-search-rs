use approx::assert_abs_diff_eq;

use super::algorithm::{fit, fit_model, validate_background, FitConfig, FitResult};
use super::background::{reliability, split_library};
use super::noise::median;

const LIBRARY: [f32; 5] = [0.4, 0.3, 0.15, 0.1, 0.05];
const N_RUNS: usize = 4;
const N_PRECURSORS: usize = 60;
/// log2 abundance difference of the first two runs to the last two
const TRUE_RATIO: f64 = -2.0;

fn precursors() -> Vec<usize> {
    (0..N_PRECURSORS * LIBRARY.len())
        .map(|ion| ion / LIBRARY.len())
        .collect()
}

fn library() -> Vec<f32> {
    LIBRARY.repeat(N_PRECURSORS)
}

/// Run-major intensities of the peptides plus `background`.
fn intensity(background: &[f32]) -> Vec<f32> {
    let n_ions = N_PRECURSORS * LIBRARY.len();
    (0..N_RUNS * n_ions)
        .map(|index| {
            let (run, ion) = (index / n_ions, index % n_ions);
            let abundance = 9.0 + (ion / LIBRARY.len()) as f64 * 0.05;
            let q = abundance + if run < 2 { TRUE_RATIO } else { 0.0 };
            q.exp2() as f32 * LIBRARY[ion % LIBRARY.len()] + background[index]
        })
        .collect()
}

type Fit = fn(&[f32], &[f32], &[usize], &[f32], &[f32], usize, usize, &FitConfig) -> FitResult;

/// Ratio of the first run to the third per precursor.
fn ratios(fit: Fit, intensity: &[f32], background: &[f32]) -> Vec<f64> {
    let result = fit(
        intensity,
        &library(),
        &precursors(),
        &vec![1.0; intensity.len()],
        background,
        N_RUNS,
        N_PRECURSORS,
        &FitConfig::DEFAULT,
    );
    (0..N_PRECURSORS)
        .map(|p| result.quantity[p] - result.quantity[2 * N_PRECURSORS + p])
        .collect()
}

fn median_ratio(fit: Fit, intensity: &[f32], background: &[f32]) -> f64 {
    median(&mut ratios(fit, intensity, background))
}

#[test]
fn test_background_restores_the_compressed_ratio() {
    // Given: precursors with a ratio of 1 to 4 on a background that is the same in every run
    let background = vec![30.0; N_RUNS * N_PRECURSORS * LIBRARY.len()];
    let intensity = intensity(&background);

    // When
    let without = median_ratio(fit_model, &intensity, &[]);
    let with = median_ratio(fit_model, &intensity, &background);

    // Then: only the fit with the background finds the true ratio
    assert!(without > TRUE_RATIO + 0.3, "{without}");
    assert_abs_diff_eq!(with, TRUE_RATIO, epsilon = 0.02);
}

#[test]
fn test_zero_background_does_not_change_the_fit() {
    // Given
    let zero = vec![0.0; N_RUNS * N_PRECURSORS * LIBRARY.len()];
    let intensity = intensity(&zero);

    // When / Then
    assert_eq!(ratios(fit, &intensity, &zero), ratios(fit, &intensity, &[]));
}

#[test]
fn test_background_above_the_intensity_gives_finite_quantities() {
    // Given: a background larger than every intensity
    let zero = vec![0.0; N_RUNS * N_PRECURSORS * LIBRARY.len()];
    let intensity = intensity(&zero);
    let background: Vec<f32> = intensity.iter().map(|i| 2.0 * i).collect();

    // When / Then
    assert!(median_ratio(fit_model, &intensity, &background).is_finite());
}

#[test]
fn test_validate_background_rejects_negative_and_not_finite_values() {
    assert!(validate_background(&[0.0, 5.0]).is_ok());
    assert!(validate_background(&[-1.0]).is_err());
    assert!(validate_background(&[f32::NAN]).is_err());
}

/// Every tenth precursor changes between the runs, on a constant background.
#[test]
fn test_only_reproducible_ratios_are_corrected() {
    // Given: fragments of the unchanged precursors that scatter independently
    let n_ions = N_PRECURSORS * LIBRARY.len();
    let background = vec![30.0; N_RUNS * n_ions];
    let changed = |p: usize| p.is_multiple_of(10);
    let mut intensity = intensity(&background);
    let mut state = 1_u32;
    for ion in (0..n_ions).filter(|ion| !changed(ion / LIBRARY.len())) {
        for run in 0..N_RUNS {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let scatter = 1.0 + 0.2 * ((state >> 16) as f32 / 65_536.0 - 0.5);
            intensity[run * n_ions + ion] = intensity[2 * n_ions + ion] * scatter;
        }
    }

    // When
    let without = ratios(fit, &intensity, &[]);
    let with = ratios(fit, &intensity, &background);
    let full = ratios(fit_model, &intensity, &background);

    // Then: a change is corrected almost fully, scatter much less
    let moved = |to: &[f64], keep: bool| -> f64 {
        (0..N_PRECURSORS)
            .filter(|&p| changed(p) == keep)
            .map(|p| (to[p] - without[p]).abs())
            .sum()
    };
    assert!(moved(&with, true) > 0.95 * moved(&full, true));
    let scatter_share = moved(&with, false) / moved(&full, false);
    assert!(scatter_share < 0.7, "{scatter_share}");
}

#[test]
fn test_split_library_deals_the_fragments_of_a_precursor_by_intensity() {
    // Given: two precursors with interleaved fragments, one without a library intensity
    let library = [0.1, 0.5, 0.4, 0.2, 0.3, 0.0];
    let precursor = [0, 1, 0, 1, 0, 1];

    // When
    let [first, second] = split_library(&library, &precursor, 2);

    // Then
    assert_eq!(first, [0.1, 0.5, 0.4, 0.0, 0.0, 0.0]);
    assert_eq!(second, [0.0, 0.0, 0.0, 0.2, 0.3, 0.0]);
}

#[test]
fn test_reliability_is_the_agreement_of_the_halves() {
    // Given: equal, opposite, half as large and too few ratios, and enough zeros that the run medians are 0
    const N: usize = 9;
    let half = |ratios: [f64; 4]| {
        let run = [&ratios[..], &[0.0; N - 4]].concat();
        let opposite: Vec<f64> = run.iter().map(|q| -q).collect();
        [run, opposite].concat()
    };
    let first = half([1.0, 1.0, 2.0, f64::NAN]);
    let second = half([1.0, -1.0, 1.0, -3.0]);

    // When
    let result = reliability([&first, &second], 2, N);

    // Then: r = 0.8 for the third one
    let expected = [1.0, 0.0, 1.6 / 1.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    for (result, expected) in result.iter().zip(expected) {
        assert_abs_diff_eq!(*result, expected, epsilon = 1e-12);
    }
}

#[test]
fn test_a_single_run_is_not_corrected() {
    // Given
    let n_ions = N_PRECURSORS * LIBRARY.len();
    let background = vec![30.0; n_ions];
    let intensity = &intensity(&vec![30.0; N_RUNS * n_ions])[..n_ions];
    let quantity = |background: &[f32]| {
        fit(
            intensity,
            &library(),
            &precursors(),
            &vec![1.0; n_ions],
            background,
            1,
            N_PRECURSORS,
            &FitConfig::DEFAULT,
        )
        .quantity
    };

    // When / Then
    assert_eq!(quantity(&background), quantity(&[]));
}

use approx::assert_abs_diff_eq;

use super::algorithm::{fit, validate_background, FitConfig};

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

fn median_ratio(intensity: &[f32], background: &[f32]) -> f64 {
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
    let mut ratios: Vec<f64> = (0..N_PRECURSORS)
        .map(|p| result.quantity[p] - result.quantity[2 * N_PRECURSORS + p])
        .collect();
    ratios.sort_by(f64::total_cmp);
    ratios[N_PRECURSORS / 2]
}

#[test]
fn test_background_restores_the_compressed_ratio() {
    // Given: precursors with a ratio of 1 to 4 on a background that is the same in every run
    let background = vec![30.0; N_RUNS * N_PRECURSORS * LIBRARY.len()];
    let intensity = intensity(&background);

    // When
    let without = median_ratio(&intensity, &[]);
    let with = median_ratio(&intensity, &background);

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
    assert_eq!(
        median_ratio(&intensity, &zero),
        median_ratio(&intensity, &[])
    );
}

#[test]
fn test_background_above_the_intensity_gives_finite_quantities() {
    // Given: a background larger than every intensity
    let zero = vec![0.0; N_RUNS * N_PRECURSORS * LIBRARY.len()];
    let intensity = intensity(&zero);
    let background: Vec<f32> = intensity.iter().map(|i| 2.0 * i).collect();

    // When / Then
    assert!(median_ratio(&intensity, &background).is_finite());
}

#[test]
fn test_validate_background_rejects_negative_and_not_finite_values() {
    assert!(validate_background(&[0.0, 5.0]).is_ok());
    assert!(validate_background(&[-1.0]).is_err());
    assert!(validate_background(&[f32::NAN]).is_err());
}

use super::*;

/// Carbon: two isotopes, the monoisotopic peak first.
const CARBON: [f64; MAX_ISOTOPE_LEN] = [0.9893, 0.0107, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];

fn carbon() -> Distribution {
    Distribution::from_slice(&CARBON, 0)
}

#[test]
fn test_empty_distribution_is_one_peak_of_abundance_one() {
    // Given: a molecule without atoms
    // When: its distribution is built
    let distribution = Distribution::empty();

    // Then: all abundance sits in the monoisotopic peak
    assert_eq!(distribution.mono, 0);
    assert_eq!(distribution.values[0], 1.0);
    assert_eq!(distribution.values[1], 0.0);
}

#[test]
fn test_convolution_with_the_empty_distribution_keeps_the_distribution() {
    // Given: the distribution of one carbon atom
    let one_carbon = carbon();

    // When: it is convolved with the distribution of no atoms
    let result = one_carbon.convolve(&Distribution::empty());

    // Then: the peaks and the monoisotopic position do not change
    assert_eq!(result.mono, 0);
    assert!((result.values[0] - CARBON[0]).abs() < 1e-12);
    assert!((result.values[1] - CARBON[1]).abs() < 1e-12);
}

#[test]
fn test_two_carbon_atoms_give_the_binomial_abundances() {
    // Given: the distribution of one carbon atom
    let one_carbon = carbon();

    // When: two of them are convolved
    let result = one_carbon.convolve(&one_carbon);

    // Then: the three peaks are the binomial terms of the two isotopes
    assert!((result.values[0] - CARBON[0] * CARBON[0]).abs() < 1e-12);
    assert!((result.values[1] - 2.0 * CARBON[0] * CARBON[1]).abs() < 1e-12);
    assert!((result.values[2] - CARBON[1] * CARBON[1]).abs() < 1e-12);
}

#[test]
fn test_truncation_keeps_the_monoisotopic_peak_of_a_heavy_lightest_isotope() {
    // Given: a distribution whose monoisotopic peak is not its lightest peak
    let mut isotopes = [0.0; CONVOLUTION_LEN];
    for (index, value) in isotopes.iter_mut().enumerate().take(14) {
        *value = 1.0 / (index + 1) as f64;
    }

    // When: it is truncated around a monoisotopic peak at position 2
    let distribution = truncate(&isotopes, 2);

    // Then: the monoisotopic peak is still in the window
    assert!(distribution.mono >= 0);
    assert!((distribution.mono as usize) < distribution.len);
    assert!((distribution.values[distribution.mono as usize] - isotopes[2]).abs() < 1e-12);
}

#[test]
fn test_kept_peaks_center_the_window_on_the_monoisotopic_peak() {
    // Given: a distribution whose monoisotopic peak sits well inside it
    let values: Vec<f64> = (0..MAX_ISOTOPE_LEN).map(|index| index as f64).collect();
    let distribution = Distribution::from_slice(&values, 4);

    // When: four peaks are kept
    let (peaks, mono) = kept_peaks(&distribution, 4);

    // Then: the window starts two peaks before the monoisotopic peak, which keeps its abundance
    assert_eq!(mono, 2);
    assert_eq!(peaks, vec![2.0, 3.0, 4.0, 5.0]);
}

#[test]
fn test_kept_peaks_of_an_early_monoisotopic_peak_start_at_the_first_peak() {
    // Given: a distribution whose monoisotopic peak is its first peak
    let values: Vec<f64> = (0..MAX_ISOTOPE_LEN).map(|index| index as f64).collect();
    let distribution = Distribution::from_slice(&values, 0);

    // When: four peaks are kept
    let (peaks, mono) = kept_peaks(&distribution, 4);

    // Then: the window starts at the monoisotopic peak
    assert_eq!(mono, 0);
    assert_eq!(peaks, vec![0.0, 1.0, 2.0, 3.0]);
}

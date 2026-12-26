use super::algorithm::{fit, FitConfig};
use super::ms1::N_VALUES;
use super::tests_censored::{gaussian, simulate, Simulation, N_IONS};

const N_PRECURSORS: usize = 300;
/// log2 MS1/MS2 ratio of the simulated runs
const LOG_RATIO: [f64; 4] = [3.0, 3.5, 3.0, 2.5];

fn abundance(precursor: usize, run: usize) -> f64 {
    8.0 + 4.0 * precursor as f64 / N_PRECURSORS as f64 + (run % 2) as f64
}

/// Fragments with a noise of 1 log2 around `abundance` and library shares that are off by 1.4 log2, as in real runs.
fn fragments(n_runs: usize) -> Simulation {
    simulate(
        N_PRECURSORS,
        n_runs,
        |p, ion, run, log_share| {
            let library_error = 1.4 * gaussian(50_000 + p * N_IONS + ion);
            let noise = gaussian(100_000 + (p * N_IONS + ion) * n_runs + run);
            abundance(p, run) + log_share + library_error + noise
        },
        |_, _, _| 1.0,
    )
}

/// The intensity, the correlation and the flank of a clean M0 and M+1 peak that follow `abundance`. The MS1/MS2 ratio of
/// every third precursor is the one of the run, that of the others is 1 log2 below or above it.
fn clean_ms1(n_runs: usize) -> Vec<f32> {
    let mut ms1 = Vec::with_capacity(n_runs * N_PRECURSORS * N_VALUES);
    for (run, log_ratio) in LOG_RATIO.iter().enumerate().take(n_runs) {
        for p in 0..N_PRECURSORS {
            let own_ratio = (p % 3) as f64 - 1.0;
            for log_isotope in [0.0, -1.0] {
                let intensity = (abundance(p, run) + log_ratio + own_ratio + log_isotope).exp2();
                ms1.extend([intensity as f32, 0.99, 0.02]);
            }
        }
    }
    ms1
}

/// Position of the M0 values of a precursor in a run.
fn m0(precursor: usize, run: usize) -> usize {
    (run * N_PRECURSORS + precursor) * N_VALUES
}

fn quantity(simulation: &Simulation, ms1: Option<&[f32]>, censoring: bool) -> Vec<f64> {
    fit(
        &simulation.intensity,
        &simulation.intensity_library,
        &simulation.precursor,
        &simulation.correlation,
        ms1,
        simulation.n_runs,
        simulation.n_precursors,
        &FitConfig {
            fragment_censoring_correction: censoring,
            ..FitConfig::DEFAULT
        },
    )
    .quantity
}

/// Root mean square error of the log2 ratio between the runs 1 and 0.
fn ratio_error(quantity: &[f64]) -> f64 {
    let sum: f64 = (0..N_PRECURSORS)
        .map(|p| (quantity[N_PRECURSORS + p] - quantity[p] - 1.0).powi(2))
        .sum();
    (sum / N_PRECURSORS as f64).sqrt()
}

#[test]
fn test_clean_ms1_lowers_the_noise() {
    // Given: runs with different MS1/MS2 ratios, also only two runs
    for n_runs in [2, 4] {
        let simulation = fragments(n_runs);

        // When
        let without = quantity(&simulation, None, true);
        let with = quantity(&simulation, Some(&clean_ms1(n_runs)), true);

        // Then
        assert!(ratio_error(&with) < 0.7 * ratio_error(&without));
    }
}

#[test]
fn test_the_ms1_ratio_of_a_run_does_not_shift_its_quantities() {
    // Given: runs whose MS1/MS2 ratios differ by up to 1 log2
    let simulation = fragments(4);

    // When
    let without = quantity(&simulation, None, false);
    let with = quantity(&simulation, Some(&clean_ms1(4)), false);

    // Then: the quantities of each run stay on the scale of the fragments
    for run in 0..4 {
        let shift: f64 = (0..N_PRECURSORS)
            .map(|p| with[run * N_PRECURSORS + p] - without[run * N_PRECURSORS + p])
            .sum::<f64>()
            / N_PRECURSORS as f64;
        assert!(shift.abs() < 0.1, "run {run} shifted by {shift}");
    }
}

#[test]
fn test_a_contaminated_ms1_value_moves_the_quantity_by_its_weight() {
    // Given: precursors whose MS1 signal in run 1 is too high. A profile that does not follow the fragments and a high flank
    // show it, or only the excess, which is smaller for precursors with a low MS1/MS2 ratio
    let simulation = fragments(4);
    let clean = clean_ms1(4);
    let reference = quantity(&simulation, Some(&clean), true);
    let mean_shift = |log_factor: f32, own_ratio: usize, bad_profile: bool| -> f64 {
        let contaminated: Vec<usize> = (own_ratio..N_PRECURSORS).step_by(15).collect();
        let mut ms1 = clean.clone();
        for &p in &contaminated {
            for start in [m0(p, 1), m0(p, 1) + N_VALUES / 2] {
                ms1[start] *= log_factor.exp2();
                if bad_profile {
                    ms1[start + 1] = 0.1;
                    ms1[start + 2] = 1.0;
                }
            }
        }
        let quantity = quantity(&simulation, Some(&ms1), true);
        let shift = |p: &usize| quantity[N_PRECURSORS + p] - reference[N_PRECURSORS + p];
        contaminated.iter().map(shift).sum::<f64>() / contaminated.len() as f64
    };
    let (below, equal, above) = (0, 1, 2);

    // Then: it hardly counts if the profile shows it or if it is strong
    for own_ratio in [below, equal, above] {
        assert!(mean_shift(2.0, own_ratio, true).abs() < 0.3);
    }
    assert!(mean_shift(4.0, equal, false).abs() < 0.3);
    // Then: a weaker one that elutes with the precursor counts in part, most if the MS1/MS2 ratio is low
    assert!(mean_shift(2.0, equal, false) < 0.6);
    assert!(mean_shift(2.0, below, false) < 1.0);
}

#[test]
fn test_without_ms1_signal_the_fragments_give_the_quantity() {
    let simulation = fragments(4);
    let without = quantity(&simulation, None, true);

    // No MS1 signal at all, as in runs without MS1 scans
    let empty = vec![0.0; 4 * N_PRECURSORS * N_VALUES];
    assert_eq!(quantity(&simulation, Some(&empty), true), without);

    // No MS1 signal of one precursor
    let mut one_missing = clean_ms1(4);
    for run in 0..4 {
        one_missing[m0(7, run)..m0(7, run) + N_VALUES].fill(0.0);
    }
    let with = quantity(&simulation, Some(&one_missing), false);
    let without = quantity(&simulation, None, false);
    for run in 0..4 {
        assert_eq!(
            with[run * N_PRECURSORS + 7],
            without[run * N_PRECURSORS + 7]
        );
        assert_ne!(
            with[run * N_PRECURSORS + 8],
            without[run * N_PRECURSORS + 8]
        );
    }
}

#[test]
fn test_ms1_does_not_count_as_a_fragment() {
    // Given: a precursor with one observed fragment in run 0 and none in run 1
    let mut simulation = fragments(4);
    let n_ions = simulation.intensity_library.len();
    simulation.intensity[7 * 8 + 1..7 * 8 + 8].fill(0.0);
    simulation.intensity[n_ions + 7 * 8..n_ions + 7 * 8 + 8].fill(0.0);

    // When
    let with = quantity(&simulation, Some(&clean_ms1(4)), true);

    // Then
    assert!(with[7].is_nan() && with[N_PRECURSORS + 7].is_nan());
    assert!(with[2 * N_PRECURSORS + 7].is_finite());
}

#[test]
fn test_a_single_run_keeps_its_quantities() {
    // Given: one run, whose fragment noise cannot be estimated and is taken as very small
    let simulation = fragments(1);

    // When
    let without = quantity(&simulation, None, false);
    let with = quantity(&simulation, Some(&clean_ms1(1)), false);

    // Then
    for (with, without) in with.iter().zip(&without) {
        assert!((with - without).abs() < 1e-3);
    }
}

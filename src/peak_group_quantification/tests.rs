#[allow(unused_imports)]
use super::{PeakGroupQuantification, QuantificationParameters};
#[allow(unused_imports)]
use pyo3::{
    types::{PyDict, PyDictMethods},
    Python,
};

#[test]
fn test_peak_group_quantification_creation() {
    let params = QuantificationParameters::new();
    let _quantifier = PeakGroupQuantification::new(params);
    // Test passes if creation succeeds without panicking
}

#[test]
fn test_parameter_defaults() {
    let params = QuantificationParameters::new();

    // Verify all default values
    assert_eq!(params.tolerance_ppm, 7.0);
    assert_eq!(params.top_k_fragments, 10000);
    // the intensity trace reads the isolation windows of the search unless a margin is set
    assert_eq!(params.intensity_isolation_margin_lower, 0.0);
    assert_eq!(params.intensity_isolation_margin_upper, 0.0);
}

#[test]
fn test_update_sets_the_isolation_margins() {
    pyo3::Python::initialize();
    Python::attach(|py| {
        let mut params = QuantificationParameters::new();
        let dict = PyDict::new(py);
        dict.set_item("intensity_isolation_margin_lower", 1.5).unwrap();
        dict.set_item("intensity_isolation_margin_upper", 2.5).unwrap();
        params.update(&dict).unwrap();
        assert_eq!(params.intensity_isolation_margin_lower, 1.5);
        assert_eq!(params.intensity_isolation_margin_upper, 2.5);
    });
}

#[test]
fn test_weighted_sum_follows_the_range_continuously() {
    // baseline 2, a peak of 10 20 40 20 10 above it around cycle 20
    let mut trace = vec![2.0f32; 41];
    for (d, v) in [(0i32, 40.0f32), (1, 20.0), (2, 10.0)] {
        trace[(20 + d) as usize] += v;
        if d > 0 {
            trace[(20 - d) as usize] += v;
        }
    }
    // a whole half width is the plain rule
    for half in [1usize, 2] {
        let plain = super::background_subtracted_sum(&trace, 20, half, 5);
        let weighted = super::background_subtracted_weighted_sum(&trace, 20, half as f32, 5);
        assert!((plain - weighted).abs() < 1e-4);
    }
    // half width 1.5: the cycles at distance 2 count half -> 40 + 2 x 20 + 2 x 0.5 x 10, baseline removed
    let w = super::background_subtracted_weighted_sum(&trace, 20, 1.5, 5);
    assert!((w - 90.0).abs() < 1e-3, "{w}");
    // and it lies between its whole neighbours
    assert!(w > super::background_subtracted_sum(&trace, 20, 1, 5));
    assert!(w < super::background_subtracted_sum(&trace, 20, 2, 5));
    // at the end of a trace the missing cycles add nothing and are not charged a baseline
    let edge = super::background_subtracted_weighted_sum(&trace[..22], 20, 1.5, 5);
    assert!((edge - (40.0 + 2.0 * 20.0 + 0.5 * 10.0)).abs() < 1e-3, "{edge}");
    // the default keeps whole cycles
    assert_eq!(QuantificationParameters::new().quant_half_width, 0.0);
}

#[test]
fn test_fwhm_cycles_measures_a_gaussian_on_a_baseline() {
    // Gaussian of FWHM 6 cycles on a baseline of 10, apex one cycle off the given center
    let sigma = 6.0 / 2.3548;
    let trace: Vec<f32> = (0..41)
        .map(|i| 10.0 + 1000.0 * (-0.5 * ((i as f32 - 21.0) / sigma).powi(2)).exp())
        .collect();
    let width = super::fwhm_cycles(&trace, 20, 2);
    assert!((width - 6.0).abs() < 0.15, "width {width}");
    // the baseline does not change it
    let lifted: Vec<f32> = trace.iter().map(|v| v + 500.0).collect();
    assert!((super::fwhm_cycles(&lifted, 20, 2) - width).abs() < 1e-3);
}

#[test]
fn test_fwhm_cycles_is_zero_when_not_measurable() {
    // flat trace: nothing above the baseline
    assert_eq!(super::fwhm_cycles(&[5.0; 21], 10, 2), 0.0);
    // a peak that does not fall to half maximum before the trace ends
    let ramp: Vec<f32> = (0..21).map(|i| i as f32).collect();
    assert_eq!(super::fwhm_cycles(&ramp, 20, 2), 0.0);
    // too short, or the center outside
    assert_eq!(super::fwhm_cycles(&[1.0, 2.0], 1, 2), 0.0);
    assert_eq!(super::fwhm_cycles(&[1.0, 2.0, 1.0], 7, 2), 0.0);
}

#[test]
fn test_q1_baseline_per_step_takes_the_lower_flank() {
    // both flanks: the lower one, so a neighbouring precursor on one side does not raise the baseline
    assert_eq!(super::q1_baseline_per_step(Some(2.0), Some(9.0)), 2.0);
    assert_eq!(super::q1_baseline_per_step(Some(9.0), Some(2.0)), 2.0);
    // never negative: an off-peak-subtracted flank can come out below zero
    assert_eq!(super::q1_baseline_per_step(Some(-1.0), Some(3.0)), 0.0);
    // end of the Q1 range: the side that exists
    assert_eq!(super::q1_baseline_per_step(None, Some(3.0)), 3.0);
    assert_eq!(super::q1_baseline_per_step(Some(4.0), None), 4.0);
    // no flank: nothing is subtracted, and the default has no flank
    assert_eq!(super::q1_baseline_per_step(None, None), 0.0);
    assert_eq!(QuantificationParameters::new().intensity_isolation_flank, 0.0);
}

#[test]
fn test_parameter_internal_modification() {
    let mut params = QuantificationParameters::new();

    // Test that we can still modify parameters internally in Rust
    // (This is for internal Rust usage, not Python)
    params.tolerance_ppm = 12.0;
    params.top_k_fragments = 50;

    assert_eq!(params.tolerance_ppm, 12.0);
    assert_eq!(params.top_k_fragments, 50);
}

#[test]
fn test_update_method_partial() {
    pyo3::Python::initialize();
    Python::attach(|py| {
        let mut params = QuantificationParameters::new();

        // Update only one parameter
        let dict = PyDict::new(py);
        dict.set_item("tolerance_ppm", 15.0).unwrap();

        params.update(&dict).unwrap();

        // Verify only the updated parameter changed
        assert_eq!(params.tolerance_ppm, 15.0);
        assert_eq!(params.top_k_fragments, 10000); // Should remain unchanged
    });
}

#[test]
fn test_update_method_all_parameters() {
    pyo3::Python::initialize();
    Python::attach(|py| {
        let mut params = QuantificationParameters::new();

        // Update all parameters
        let dict = PyDict::new(py);
        dict.set_item("tolerance_ppm", 20.0).unwrap();
        dict.set_item("top_k_fragments", 200).unwrap();

        params.update(&dict).unwrap();

        // Verify all parameters changed
        assert_eq!(params.tolerance_ppm, 20.0);
        assert_eq!(params.top_k_fragments, 200);
    });
}

#[test]
fn test_update_method_empty_dict() {
    pyo3::Python::initialize();
    Python::attach(|py| {
        let mut params = QuantificationParameters::new();
        let original_tolerance = params.tolerance_ppm;
        let original_fragments = params.top_k_fragments;

        // Update with empty dictionary
        let dict = PyDict::new(py);
        params.update(&dict).unwrap();

        // Verify no parameters changed
        assert_eq!(params.tolerance_ppm, original_tolerance);
        assert_eq!(params.top_k_fragments, original_fragments);
    });
}

#[test]
fn test_background_subtracted_sum_flat_background() {
    // a constant level of 2 under a peak of 10 + 30 + 10 at the center of 41 cycles
    let mut trace = vec![2.0f32; 41];
    trace[19] += 10.0;
    trace[20] += 30.0;
    trace[21] += 10.0;
    let v = super::background_subtracted_sum(&trace, 20, 2, 5);
    assert!((v - 50.0).abs() < 1e-4);
}

#[test]
fn test_background_subtracted_sum_ignores_a_neighbouring_peak() {
    // the median is not moved by another species eluting off-peak
    let mut trace = vec![1.0f32; 41];
    trace[20] += 20.0;
    for v in trace.iter_mut().skip(30).take(4) {
        *v += 100.0;
    }
    let v = super::background_subtracted_sum(&trace, 20, 2, 5);
    assert!((v - 20.0).abs() < 1e-4);
}

#[test]
fn test_background_subtracted_sum_at_the_ends() {
    // center at the first cycle: one-sided off-peak range, shorter sum
    let mut trace = vec![3.0f32; 21];
    trace[0] += 9.0;
    let v = super::background_subtracted_sum(&trace, 0, 2, 5);
    assert!((v - 9.0).abs() < 1e-4);
    assert_eq!(super::background_subtracted_sum(&[], 0, 2, 5), 0.0);
    // no off-peak cycle at all: nothing is subtracted
    assert!((super::background_subtracted_sum(&[1.0, 5.0, 1.0], 1, 2, 5) - 7.0).abs() < 1e-4);
}

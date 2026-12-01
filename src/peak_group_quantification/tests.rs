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

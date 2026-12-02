use super::{QuantificationParameters, DEFAULT_QUANTIFICATION_TOP_K_FRAGMENTS};

#[test]
fn test_parameter_defaults() {
    let params = QuantificationParameters::default();

    assert_eq!(params.tolerance_ppm, 7.0);
    assert_eq!(
        params.top_k_fragments,
        DEFAULT_QUANTIFICATION_TOP_K_FRAGMENTS
    );
}

use super::*;
use pyo3::types::PyDict;

const NUM_CALIBRATION_FEATURES: usize = 120;
const NUM_FULL_FEATURES: usize = 137;

/// Core fields hold their 1-based column position, so that a column at the wrong position shows its own value.
fn numbered_core() -> CoreFeatures {
    CoreFeatures {
        score: 1.0,
        mean_correlation: 2.0,
        median_correlation: 3.0,
        correlation_std: 4.0,
        num_over_80: 5.0,
        num_over_0_rank_0_5: 6.0,
        hyperscore_intensity_observation: 7.0,
        hyperscore_intensity_library: 8.0,
        hyperscore_inverse_mass_error: 9.0,
        rt_observed: 10.0,
        delta_rt: 11.0,
        longest_b_series: 12.0,
        longest_y_series: 13.0,
        naa: 14.0,
        weighted_mass_error: 15.0,
        log10_b_ion_intensity: 16.0,
        log10_y_ion_intensity: 17.0,
        fwhm_rt: 18.0,
        median_profile_sum: 19.0,
        num_profiles_filtered: 20.0,
        log10_off_intensity: 21.0,
        evidence_total: 22.0,
        evidence_libweighted: 23.0,
        off_evidence_total: 24.0,
        f00_lib_share: 25.0,
        f00_ln_ions: 26.0,
        f00_ln_off_ions: 27.0,
        f00_ln_evidence: 28.0,
        f00_ln_off_evidence: 29.0,
        f00_correlation: 30.0,
        f00_off_correlation: 31.0,
        f00_mass_error: 32.0,
        f01_lib_share: 33.0,
        f01_ln_ions: 34.0,
        f01_ln_off_ions: 35.0,
        f01_ln_evidence: 36.0,
        f01_ln_off_evidence: 37.0,
        f01_correlation: 38.0,
        f01_off_correlation: 39.0,
        f01_mass_error: 40.0,
        f02_lib_share: 41.0,
        f02_ln_ions: 42.0,
        f02_ln_off_ions: 43.0,
        f02_ln_evidence: 44.0,
        f02_ln_off_evidence: 45.0,
        f02_correlation: 46.0,
        f02_off_correlation: 47.0,
        f02_mass_error: 48.0,
        f03_lib_share: 49.0,
        f03_ln_ions: 50.0,
        f03_ln_off_ions: 51.0,
        f03_ln_evidence: 52.0,
        f03_ln_off_evidence: 53.0,
        f03_correlation: 54.0,
        f03_off_correlation: 55.0,
        f03_mass_error: 56.0,
        f04_lib_share: 57.0,
        f04_ln_ions: 58.0,
        f04_ln_off_ions: 59.0,
        f04_ln_evidence: 60.0,
        f04_ln_off_evidence: 61.0,
        f04_correlation: 62.0,
        f04_off_correlation: 63.0,
        f04_mass_error: 64.0,
        f05_lib_share: 65.0,
        f05_ln_ions: 66.0,
        f05_ln_off_ions: 67.0,
        f05_ln_evidence: 68.0,
        f05_ln_off_evidence: 69.0,
        f05_correlation: 70.0,
        f05_off_correlation: 71.0,
        f05_mass_error: 72.0,
        f06_lib_share: 73.0,
        f06_ln_ions: 74.0,
        f06_ln_off_ions: 75.0,
        f06_ln_evidence: 76.0,
        f06_ln_off_evidence: 77.0,
        f06_correlation: 78.0,
        f06_off_correlation: 79.0,
        f06_mass_error: 80.0,
        f07_lib_share: 81.0,
        f07_ln_ions: 82.0,
        f07_ln_off_ions: 83.0,
        f07_ln_evidence: 84.0,
        f07_ln_off_evidence: 85.0,
        f07_correlation: 86.0,
        f07_off_correlation: 87.0,
        f07_mass_error: 88.0,
        f08_lib_share: 89.0,
        f08_ln_ions: 90.0,
        f08_ln_off_ions: 91.0,
        f08_ln_evidence: 92.0,
        f08_ln_off_evidence: 93.0,
        f08_correlation: 94.0,
        f08_off_correlation: 95.0,
        f08_mass_error: 96.0,
        f09_lib_share: 97.0,
        f09_ln_ions: 98.0,
        f09_ln_off_ions: 99.0,
        f09_ln_evidence: 100.0,
        f09_ln_off_evidence: 101.0,
        f09_correlation: 102.0,
        f09_off_correlation: 103.0,
        f09_mass_error: 104.0,
        f10_lib_share: 105.0,
        f10_ln_ions: 106.0,
        f10_ln_off_ions: 107.0,
        f10_ln_evidence: 108.0,
        f10_ln_off_evidence: 109.0,
        f10_correlation: 110.0,
        f10_off_correlation: 111.0,
        f10_mass_error: 112.0,
        f11_lib_share: 113.0,
        f11_ln_ions: 114.0,
        f11_ln_off_ions: 115.0,
        f11_ln_evidence: 116.0,
        f11_ln_off_evidence: 117.0,
        f11_correlation: 118.0,
        f11_off_correlation: 119.0,
        f11_mass_error: 120.0,
    }
}

/// A calibration feature whose fields hold their 1-based column position
fn numbered_calibration_feature() -> CandidateFeature {
    CandidateFeature {
        precursor_idx: 5,
        rank: 2,
        core: numbered_core(),
        ion_coverage: None,
        library_agreement: None,
    }
}

/// A full feature whose fields hold their 1-based column position
fn numbered_full_feature() -> CandidateFeature {
    CandidateFeature {
        precursor_idx: 5,
        rank: 2,
        core: numbered_core(),
        ion_coverage: Some(IonCoverageFeatures {
            ion_position_mean: 121.0,
            short_ion_intensity_share: 122.0,
            num_over_50_b_short: 123.0,
            num_over_50_b_long: 124.0,
            num_over_50_y_short: 125.0,
            num_over_50_y_mid: 126.0,
            num_over_50_y_long: 127.0,
            num_over_50_z2: 128.0,
            lib_share_over_50: 129.0,
            xic_libweighted: 130.0,
            xic_obsweighted: 131.0,
            ion_fisher_lib: 132.0,
        }),
        library_agreement: Some(LibraryAgreementFeatures {
            log_ratio_std: 133.0,
            y_intensity_correlation: 134.0,
            lib_cosine_over_50: 135.0,
            ent_sim: 136.0,
            ent_sim_corrweighted: 137.0,
        }),
    }
}

fn assert_unique_without_candidate_keys(names: &[&str]) {
    let mut unique = names.to_vec();
    unique.sort();
    unique.dedup();
    assert_eq!(unique.len(), names.len());
    assert!(!names.contains(&"precursor_idx"));
    assert!(!names.contains(&"rank"));
}

/// Checks that the dict of a one-feature collection holds the keys and every feature column at its position.
fn assert_every_column_at_its_position(
    collection: &CandidateFeatureCollection,
    num_features: usize,
) {
    pyo3::Python::initialize();
    Python::attach(|py| {
        let obj = collection.to_dict_arrays(py).unwrap();
        let dict = obj.cast_bound::<PyDict>(py).unwrap();

        let precursor_idx: Vec<u64> = dict
            .get_item("precursor_idx")
            .unwrap()
            .unwrap()
            .extract()
            .unwrap();
        let rank: Vec<u64> = dict.get_item("rank").unwrap().unwrap().extract().unwrap();
        assert_eq!(precursor_idx, vec![5]);
        assert_eq!(rank, vec![2]);
        assert_eq!(dict.len(), num_features + 2);
        let names = collection.feature_set().feature_names();
        for (position, name) in names.iter().enumerate() {
            let column: Vec<f32> = dict.get_item(*name).unwrap().unwrap().extract().unwrap();
            assert_eq!(column, vec![(position + 1) as f32], "{name}");
        }
    });
}

#[test]
fn test_calibration_feature_names_are_the_core_block() {
    // given / when
    let names = FeatureSet::Calibration.feature_names();

    // then
    assert_eq!(names, CoreFeatures::NAMES);
    assert_eq!(names.len(), NUM_CALIBRATION_FEATURES);
    assert_unique_without_candidate_keys(&names);
}

#[test]
fn test_full_feature_names_are_core_ion_coverage_and_library_agreement() {
    // given / when
    let names = FeatureSet::Full.feature_names();

    // then
    assert_eq!(
        names,
        [
            CoreFeatures::NAMES,
            IonCoverageFeatures::NAMES,
            LibraryAgreementFeatures::NAMES
        ]
        .concat()
    );
    assert_eq!(names.len(), NUM_FULL_FEATURES);
    assert_unique_without_candidate_keys(&names);
}

#[test]
fn test_calibration_leaves_out_the_ion_coverage_and_library_agreement_features() {
    // given / when
    let names = FeatureSet::Calibration.feature_names();

    // then
    for name in [IonCoverageFeatures::NAMES, LibraryAgreementFeatures::NAMES].concat() {
        assert!(!names.contains(&name), "{name}");
    }
}

#[test]
fn test_block_column_names_are_the_field_names() {
    // given
    let feature = numbered_full_feature();

    // when
    let names = FeatureSet::Full.feature_names();
    let values = feature.values(FeatureSet::Full).unwrap();

    // then
    let value_of = |name: &str| values[names.iter().position(|n| *n == name).unwrap()];
    assert_eq!(value_of("fwhm_rt"), feature.core.fwhm_rt);
    assert_eq!(
        value_of("ion_fisher_lib"),
        feature.ion_coverage.unwrap().ion_fisher_lib
    );
    assert_eq!(
        value_of("ent_sim_corrweighted"),
        feature.library_agreement.unwrap().ent_sim_corrweighted
    );
}

#[test]
fn test_calibration_to_dict_arrays_puts_every_value_in_its_column() {
    // given
    let collection = CandidateFeatureCollection::from_vec(
        FeatureSet::Calibration,
        vec![numbered_calibration_feature()],
    );

    // when / then
    assert_every_column_at_its_position(&collection, NUM_CALIBRATION_FEATURES);
}

#[test]
fn test_full_to_dict_arrays_puts_every_value_in_its_column() {
    // given
    let collection =
        CandidateFeatureCollection::from_vec(FeatureSet::Full, vec![numbered_full_feature()]);

    // when / then
    assert_every_column_at_its_position(&collection, NUM_FULL_FEATURES);
}

#[test]
fn test_full_values_are_none_if_a_block_is_missing() {
    // given
    let calibration_feature = numbered_calibration_feature();

    // when
    let values = calibration_feature.values(FeatureSet::Full);

    // then
    assert_eq!(values, None);
}

#[test]
fn test_to_dict_arrays_rejects_a_candidate_missing_a_block_of_the_set() {
    pyo3::Python::initialize();

    // given
    let collection = CandidateFeatureCollection::from_vec(
        FeatureSet::Full,
        vec![numbered_calibration_feature()],
    );

    Python::attach(|py| {
        // when
        let result = collection.to_dict_arrays(py);

        // then
        assert!(result.is_err());
    });
}

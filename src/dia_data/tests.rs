use super::*;
use crate::dia_data::AlphaRawView;
use numpy::ndarray::{ArrayView1, ArrayView4};
use numpy::{PyArrayMethods, PyUntypedArrayMethods};
use pyo3::Python;

fn create_mock_alpha_raw_view<'a>(
    spectrum_delta_scan_idx: &'a [i64],
    isolation_lower_mz: &'a [f32],
    isolation_upper_mz: &'a [f32],
    spectrum_peak_start_idx: &'a [i64],
    spectrum_peak_stop_idx: &'a [i64],
    spectrum_cycle_idx: &'a [i64],
    spectrum_rt: &'a [f32],
    peak_mz: &'a [f32],
    peak_intensity: &'a [f32],
    cycle: &'a [f32],
) -> AlphaRawView<'a> {
    AlphaRawView {
        spectrum_delta_scan_idx: ArrayView1::from(spectrum_delta_scan_idx),
        isolation_lower_mz: ArrayView1::from(isolation_lower_mz),
        isolation_upper_mz: ArrayView1::from(isolation_upper_mz),
        spectrum_peak_start_idx: ArrayView1::from(spectrum_peak_start_idx),
        spectrum_peak_stop_idx: ArrayView1::from(spectrum_peak_stop_idx),
        spectrum_cycle_idx: ArrayView1::from(spectrum_cycle_idx),
        spectrum_rt: ArrayView1::from(spectrum_rt),
        peak_mz: ArrayView1::from(peak_mz),
        peak_intensity: ArrayView1::from(peak_intensity),
        cycle: ArrayView4::from_shape([1, 1, 1, 1], cycle).unwrap(),
    }
}

#[test]
fn test_dia_data_creation() {
    let dia_data = DIAData::new();
    assert_eq!(dia_data.num_observations(), 0);
    assert!(MZIndex::global().len() > 0); // Should have some default mz index
}

#[test]
fn test_default_implementation() {
    let dia_data = DIAData::default();
    assert_eq!(dia_data.num_observations(), 0);
    assert!(MZIndex::global().len() > 0);
    assert!(dia_data.rt_index.rt.len() == 0); // RT index should be empty for new instance
}

#[test]
fn test_from_alpha_raw_view() {
    // Test data with 2 observations
    let spectrum_delta_scan_idx = [0i64, 0, 1, 1];
    let isolation_lower_mz = [100.0f32, 100.0, 200.0, 200.0];
    let isolation_upper_mz = [125.0f32, 125.0, 225.0, 225.0];
    let spectrum_peak_start_idx = [0i64, 2, 4, 6];
    let spectrum_peak_stop_idx = [2i64, 4, 6, 8];
    let spectrum_cycle_idx = [0i64, 1, 0, 1];
    let spectrum_rt = [1.0f32, 1.1, 2.0, 2.1];

    let peak_mz = [110.0f32, 115.0, 111.0, 116.0, 210.0, 215.0, 211.0, 216.0];
    let peak_intensity = [
        1000.0f32, 1100.0, 1200.0, 1300.0, 2000.0, 2100.0, 2200.0, 2300.0,
    ];

    let cycle_data = [1.0f32];
    let alpha_raw_view = create_mock_alpha_raw_view(
        &spectrum_delta_scan_idx,
        &isolation_lower_mz,
        &isolation_upper_mz,
        &spectrum_peak_start_idx,
        &spectrum_peak_stop_idx,
        &spectrum_cycle_idx,
        &spectrum_rt,
        &peak_mz,
        &peak_intensity,
        &cycle_data,
    );

    // Test that we can build DIAData from AlphaRawView directly
    use crate::dia_data_builder::DIADataBuilder;
    let dia_data = DIADataBuilder::from_alpha_raw(&alpha_raw_view);

    assert_eq!(dia_data.num_observations(), 2);
    assert!(MZIndex::global().len() > 0);
    assert!(dia_data.rt_index.rt.len() > 0);
}

#[test]
fn test_get_valid_observations() {
    // Test data with 3 observations with different isolation windows
    let spectrum_delta_scan_idx = [0i64, 0, 1, 1, 2, 2];
    let isolation_lower_mz = [100.0f32, 100.0, 200.0, 200.0, 300.0, 300.0];
    let isolation_upper_mz = [125.0f32, 125.0, 225.0, 225.0, 325.0, 325.0];
    let spectrum_peak_start_idx = [0i64, 2, 4, 6, 8, 10];
    let spectrum_peak_stop_idx = [2i64, 4, 6, 8, 10, 12];
    let spectrum_cycle_idx = [0i64, 1, 0, 1, 0, 1];
    let spectrum_rt = [1.0f32, 1.1, 2.0, 2.1, 3.0, 3.1];

    let peak_mz = [
        110.0f32, 115.0, 111.0, 116.0, 210.0, 215.0, 211.0, 216.0, 310.0, 315.0, 311.0, 316.0,
    ];
    let peak_intensity = [
        1000.0f32, 1100.0, 1200.0, 1300.0, 2000.0, 2100.0, 2200.0, 2300.0, 3000.0, 3100.0, 3200.0,
        3300.0,
    ];

    let cycle_data = [2.0f32];
    let alpha_raw_view = create_mock_alpha_raw_view(
        &spectrum_delta_scan_idx,
        &isolation_lower_mz,
        &isolation_upper_mz,
        &spectrum_peak_start_idx,
        &spectrum_peak_stop_idx,
        &spectrum_cycle_idx,
        &spectrum_rt,
        &peak_mz,
        &peak_intensity,
        &cycle_data,
    );

    use crate::dia_data_builder::DIADataBuilder;
    let dia_data = DIADataBuilder::from_alpha_raw(&alpha_raw_view);

    // Test valid observations for different m/z values
    let valid_for_112 = dia_data.get_valid_observations(112.0);
    assert_eq!(valid_for_112, vec![0]); // Should match observation 0 (100-125)

    let valid_for_212 = dia_data.get_valid_observations(212.0);
    assert_eq!(valid_for_212, vec![1]); // Should match observation 1 (200-225)

    let valid_for_312 = dia_data.get_valid_observations(312.0);
    assert_eq!(valid_for_312, vec![2]); // Should match observation 2 (300-325)

    // Test edge cases
    let valid_for_100 = dia_data.get_valid_observations(100.0);
    assert_eq!(valid_for_100, vec![0]); // Lower boundary inclusive

    let valid_for_125 = dia_data.get_valid_observations(125.0);
    assert_eq!(valid_for_125, Vec::<usize>::new()); // Upper boundary exclusive

    // Test no matches
    let valid_for_50 = dia_data.get_valid_observations(50.0);
    assert_eq!(valid_for_50, Vec::<usize>::new()); // Should match no observations

    let valid_for_175 = dia_data.get_valid_observations(175.0);
    assert_eq!(valid_for_175, Vec::<usize>::new()); // Between windows
}

#[test]
fn test_observation_consistency() {
    let spectrum_delta_scan_idx = [0i64, 0, 1, 1, 2, 2];
    let isolation_lower_mz = [100.0f32, 100.0, 200.0, 200.0, 300.0, 300.0];
    let isolation_upper_mz = [125.0f32, 125.0, 225.0, 225.0, 325.0, 325.0];
    let spectrum_peak_start_idx = [0i64, 2, 4, 6, 8, 10];
    let spectrum_peak_stop_idx = [2i64, 4, 6, 8, 10, 12];
    let spectrum_cycle_idx = [0i64, 1, 0, 1, 0, 1];
    let spectrum_rt = [1.0f32, 1.1, 2.0, 2.1, 3.0, 3.1];
    let peak_mz = [
        110.0f32, 115.0, 111.0, 116.0, 210.0, 215.0, 211.0, 216.0, 310.0, 315.0, 311.0, 316.0,
    ];
    let peak_intensity = [
        1000.0f32, 1100.0, 1200.0, 1300.0, 2000.0, 2100.0, 2200.0, 2300.0, 3000.0, 3100.0, 3200.0,
        3300.0,
    ];

    let cycle_data = [3.0f32];
    let alpha_raw_view = create_mock_alpha_raw_view(
        &spectrum_delta_scan_idx,
        &isolation_lower_mz,
        &isolation_upper_mz,
        &spectrum_peak_start_idx,
        &spectrum_peak_stop_idx,
        &spectrum_cycle_idx,
        &spectrum_rt,
        &peak_mz,
        &peak_intensity,
        &cycle_data,
    );

    use crate::dia_data_builder::DIADataBuilder;
    let dia_data = DIADataBuilder::from_alpha_raw(&alpha_raw_view);

    // Verify the number of observations matches expected
    assert_eq!(dia_data.num_observations(), 3);

    // Verify isolation windows are correctly set
    assert_eq!(
        dia_data.quadrupole_observations[0].isolation_window[0],
        100.0
    );
    assert_eq!(
        dia_data.quadrupole_observations[0].isolation_window[1],
        125.0
    );

    assert_eq!(
        dia_data.quadrupole_observations[1].isolation_window[0],
        200.0
    );
    assert_eq!(
        dia_data.quadrupole_observations[1].isolation_window[1],
        225.0
    );

    assert_eq!(
        dia_data.quadrupole_observations[2].isolation_window[0],
        300.0
    );
    assert_eq!(
        dia_data.quadrupole_observations[2].isolation_window[1],
        325.0
    );
}

#[test]
fn test_empty_data_handling() {
    let dia_data = DIAData::new();

    // Test empty data behavior
    assert_eq!(dia_data.num_observations(), 0);
    assert_eq!(dia_data.get_valid_observations(100.0), Vec::<usize>::new());
}

#[test]
fn test_has_mobility() {
    let dia_data = DIAData::new();
    assert_eq!(dia_data.has_mobility(), false);
}

#[test]
fn test_has_ms1() {
    let dia_data = DIAData::new();
    assert_eq!(dia_data.has_ms1(), false);
}

#[test]
fn test_mobility_values() {
    let dia_data = DIAData::new();
    let expected_mobility_values = vec![1e-6, 0.0];
    assert_eq!(dia_data.mobility_values(), expected_mobility_values);
}

#[test]
fn test_rt_values() {
    pyo3::Python::initialize();
    Python::attach(|py| {
        let dia_data = DIAData::new();
        let rt_values = dia_data.rt_values(py);
        // New DIAData should have empty RT values
        assert_eq!(rt_values.len(), 0);
    });
}

#[test]
fn test_rt_values_with_data() {
    // Create DIAData with some data to test RT values extraction
    let spectrum_delta_scan_idx = [0i64, 0];
    let isolation_lower_mz = [100.0f32, 100.0];
    let isolation_upper_mz = [125.0f32, 125.0];
    let spectrum_peak_start_idx = [0i64, 2];
    let spectrum_peak_stop_idx = [2i64, 4];
    let spectrum_cycle_idx = [0i64, 1];
    let spectrum_rt = [1.0f32, 1.1];
    let peak_mz = [110.0f32, 115.0, 111.0, 116.0];
    let peak_intensity = [1000.0f32, 1100.0, 1200.0, 1300.0];

    let cycle_data = [4.0f32];
    let alpha_raw_view = create_mock_alpha_raw_view(
        &spectrum_delta_scan_idx,
        &isolation_lower_mz,
        &isolation_upper_mz,
        &spectrum_peak_start_idx,
        &spectrum_peak_stop_idx,
        &spectrum_cycle_idx,
        &spectrum_rt,
        &peak_mz,
        &peak_intensity,
        &cycle_data,
    );

    use crate::dia_data_builder::DIADataBuilder;
    let dia_data = DIADataBuilder::from_alpha_raw(&alpha_raw_view);

    pyo3::Python::initialize();
    Python::attach(|py| {
        let rt_values = dia_data.rt_values(py);
        let rt_vec: Vec<f32> = rt_values.to_vec().unwrap();
        assert_eq!(rt_vec, vec![1.0f32, 1.1]);
    });
}

#[test]
fn test_cycle() {
    pyo3::Python::initialize();
    Python::attach(|py| {
        let dia_data = DIAData::new();
        let cycle_array = dia_data.cycle(py);
        // Should return a PyArray4 with shape (0, 0, 0, 0)
        assert_eq!(cycle_array.shape(), [0, 0, 0, 0]);
    });
}

#[test]
fn test_spectrum_indices_repeat_the_cycle_from_the_first_spectrum() {
    // when: 5 spectra with a cycle of 2 spectra, the last cycle incomplete
    let (delta_scan_idx, cycle_idx) = spectrum_indices(5, 2);

    // then
    assert_eq!(delta_scan_idx.to_vec(), vec![0, 1, 0, 1, 0]);
    assert_eq!(cycle_idx.to_vec(), vec![0, 0, 1, 1, 2]);
}

#[test]
fn test_geometry_of_the_dia_data() {
    // given: one isolation window from 400 to 600 and 20 cycles, 2 s apart
    let dia_data = crate::peak_group_scoring::tests::feature_sets::dia_data();

    // when / then
    assert_eq!(dia_data.cycle_len(), 1);
    assert_eq!(dia_data.rt_range().unwrap(), (0.0, 38.0));
    assert_eq!(dia_data.mz_range().unwrap(), (400.0, 600.0));
    assert_ne!(
        dia_data.window_groups.group_of(500.0),
        crate::window_groups::NO_WINDOW_GROUP
    );
    assert_eq!(
        dia_data.window_groups.group_of(700.0),
        crate::window_groups::NO_WINDOW_GROUP
    );
}

#[test]
fn test_empty_dia_data_has_no_rt_or_mz_range() {
    pyo3::Python::initialize();
    let dia_data = DIAData::new();
    assert!(dia_data.rt_range().is_err());
    assert!(dia_data.mz_range().is_err());
}

mod from_arrays {
    use super::*;
    use numpy::ndarray::Array4;
    use numpy::{IntoPyArray, PyArray1};

    /// 4 spectra of a cycle of 2 isolation windows, [400, 500) and [500, 600), with one peak each.
    fn build(py: Python<'_>, peak_stop_idx: Vec<i64>) -> PyResult<DIAData> {
        let f32s = |v: Vec<f32>| PyArray1::from_vec(py, v).readonly();
        let i64s = |v: Vec<i64>| PyArray1::from_vec(py, v).readonly();
        let mut cycle = Array4::<f32>::zeros((1, 2, 1, 2));
        cycle[[0, 0, 0, 0]] = 400.0;
        cycle[[0, 0, 0, 1]] = 500.0;
        cycle[[0, 1, 0, 0]] = 500.0;
        cycle[[0, 1, 0, 1]] = 600.0;
        DIAData::from_arrays(
            f32s(vec![400.0, 500.0, 400.0, 500.0]),
            f32s(vec![500.0, 600.0, 500.0, 600.0]),
            i64s(vec![0, 1, 2, 3]),
            i64s(peak_stop_idx),
            f32s(vec![10.0, 11.0, 12.0, 13.0]),
            f32s(vec![450.0, 550.0, 450.0, 550.0]),
            f32s(vec![1.0, 2.0, 3.0, 4.0]),
            cycle.into_pyarray(py).readonly(),
        )
    }

    #[test]
    fn test_from_arrays_derives_the_cycles_from_the_cycle_array() {
        pyo3::Python::initialize();
        Python::attach(|py| {
            // when
            let dia_data = build(py, vec![1, 2, 3, 4]).unwrap();

            // then: one observation per isolation window, two cycles, and the RT of each cycle's first spectrum
            assert_eq!(dia_data.cycle_len(), 2);
            assert_eq!(dia_data.num_observations(), 2);
            assert_eq!(dia_data.rt_index.rt.to_vec(), vec![10.0, 12.0]);
            assert_eq!(dia_data.rt_range().unwrap(), (10.0, 13.0));
            assert_eq!(dia_data.mz_range().unwrap(), (400.0, 600.0));
        });
    }

    #[test]
    fn test_from_arrays_rejects_arrays_of_different_lengths() {
        pyo3::Python::initialize();
        Python::attach(|py| {
            // when
            let result = build(py, vec![1, 2, 3]);

            // then
            let error = result.err().expect("mismatched lengths").to_string();
            assert!(error.contains("spectrum_peak_stop_idx"), "{error}");
        });
    }
}

//! The flat spectral library of the search.
//!
//! The library is read once and is not changed after that. [`LibraryData`] holds the columns of the
//! library and is shared through an `Arc`. A [`SpecLibFlat`] is a view of this data: it selects
//! precursors and holds the values that change for each raw file and calibration, the scaled library
//! RT and the search values. Methods that select precursors or set search values return a new view
//! and do not copy the shared columns.

use crate::calibration::CalibrationEstimator;
use crate::dia_data::DIAData;
use crate::precursor::Precursor;
use numpy::{IntoPyArray, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::path::PathBuf;
use std::sync::Arc;

mod hdf;
pub use hdf::read_flat_hdf;

/// The precursor columns that describe a precursor for alphaDIA and are not used by the search.
///
/// The values are in the order of the precursors given to [`SpecLibFlat::from_columns`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PrecursorAnnotations {
    /// Precursor charge
    pub charge: Vec<u8>,
    /// 1 for a decoy, 0 for a target
    pub decoy: Vec<u8>,
    /// Elution group of the precursor. Targets and their decoys share the elution group.
    pub elution_group_idx: Vec<usize>,
    /// Multiplexing channel
    pub channel: Vec<i64>,
}

impl PrecursorAnnotations {
    /// Annotations for precursors without this information: charge 0, target, own elution group, channel 0.
    pub fn unknown(precursor_idx: &[usize]) -> Self {
        let n = precursor_idx.len();
        Self {
            charge: vec![0; n],
            decoy: vec![0; n],
            elution_group_idx: precursor_idx.to_vec(),
            channel: vec![0; n],
        }
    }
}

/// The columns of a spectral library, read once and shared by all views.
///
/// The precursor columns are sorted by `precursor_idx`. The fragment columns keep the order of the
/// library file, so `flat_frag_start_idx` and `flat_frag_stop_idx` are the fragment positions in the file.
#[derive(Debug, Default)]
struct LibraryData {
    precursor_idx: Vec<usize>,
    precursor_mz_library: Vec<f32>,
    /// Normalized library RT, as stored in the library
    precursor_rt_library: Vec<f32>,
    precursor_naa: Vec<u8>,
    precursor_charge: Vec<u8>,
    precursor_decoy: Vec<u8>,
    precursor_elution_group_idx: Vec<usize>,
    precursor_channel: Vec<i64>,
    flat_frag_start_idx: Vec<usize>,
    flat_frag_stop_idx: Vec<usize>,
    fragment_mz_library: Vec<f32>,
    fragment_intensity: Vec<f32>,
    fragment_cardinality: Vec<u8>,
    fragment_charge: Vec<u8>,
    fragment_loss_type: Vec<u8>,
    fragment_number: Vec<u8>,
    fragment_position: Vec<u8>,
    fragment_type: Vec<u8>,
}

/// Search fragment m/z values that differ from the library values.
///
/// The values of the precursors of the view are stored back to back.
/// The values of precursor `i` of the view are `values[offsets[i]..offsets[i + 1]]`.
#[derive(Clone, Debug)]
struct FragmentMz {
    offsets: Vec<usize>,
    values: Vec<f32>,
}

/// A view of a flat spectral library: a selection of precursors and their search values.
///
/// The object cannot be changed. Methods that change the selection or the search values return a new view.
#[pyclass(frozen, skip_from_py_object)]
#[derive(Clone)]
pub struct SpecLibFlat {
    data: Arc<LibraryData>,

    /// Positions in `data` of the precursors of this view, ascending.
    /// Because `data` is sorted by `precursor_idx`, the precursors of the view are also sorted.
    rows: Vec<usize>,

    /// Library RT of the precursors in `rows`. For a view made by `for_run`, the RT is scaled to the run.
    /// A calibration model learns `rt_observed` as a function of this value.
    precursor_rt_library: Vec<f32>,

    /// Search RT of the precursors in `rows`: the library RT or the calibrated RT.
    precursor_rt: Vec<f32>,

    /// Search m/z of the precursors in `rows`: the library m/z or the calibrated m/z.
    /// Used for the extraction of precursor XICs and the choice of the quadrupole windows.
    precursor_mz: Vec<f32>,

    /// Search m/z of the fragments of the precursors in `rows`. None if they are the library m/z.
    /// Mass errors are calculated against these values.
    fragment_mz: Option<FragmentMz>,
}

#[pymethods]
impl SpecLibFlat {
    /// Creates an empty library.
    #[new]
    fn new() -> Self {
        Self::from_data(LibraryData::default())
    }

    /// Creates a library from arrays.
    ///
    /// `precursor_mz`, `precursor_rt` and `fragment_mz` are the search values. The precursor arrays
    /// are reordered by `precursor_idx`. The fragment arrays keep their order.
    /// The precursor annotations are optional. Without them, the precursors are targets with charge 0,
    /// channel 0 and an own elution group.
    ///
    /// Raises `ValueError` if the arrays do not have the same lengths, if a fragment range is not in
    /// the fragment arrays, or if a `precursor_idx` value is not unique.
    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        precursor_idx,
        precursor_mz_library,
        precursor_mz,
        precursor_rt_library,
        precursor_rt,
        precursor_naa,
        flat_frag_start_idx,
        flat_frag_stop_idx,
        fragment_mz_library,
        fragment_mz,
        fragment_intensity,
        fragment_cardinality,
        fragment_charge,
        fragment_loss_type,
        fragment_number,
        fragment_position,
        fragment_type,
        *,
        precursor_charge = None,
        precursor_decoy = None,
        precursor_elution_group_idx = None,
        precursor_channel = None,
    ))]
    fn from_arrays(
        precursor_idx: PyReadonlyArray1<'_, usize>,
        precursor_mz_library: PyReadonlyArray1<'_, f32>,
        precursor_mz: PyReadonlyArray1<'_, f32>,
        precursor_rt_library: PyReadonlyArray1<'_, f32>,
        precursor_rt: PyReadonlyArray1<'_, f32>,
        precursor_naa: PyReadonlyArray1<'_, u8>,
        flat_frag_start_idx: PyReadonlyArray1<'_, usize>,
        flat_frag_stop_idx: PyReadonlyArray1<'_, usize>,
        fragment_mz_library: PyReadonlyArray1<'_, f32>,
        fragment_mz: PyReadonlyArray1<'_, f32>,
        fragment_intensity: PyReadonlyArray1<'_, f32>,
        fragment_cardinality: PyReadonlyArray1<'_, u8>,
        fragment_charge: PyReadonlyArray1<'_, u8>,
        fragment_loss_type: PyReadonlyArray1<'_, u8>,
        fragment_number: PyReadonlyArray1<'_, u8>,
        fragment_position: PyReadonlyArray1<'_, u8>,
        fragment_type: PyReadonlyArray1<'_, u8>,
        precursor_charge: Option<PyReadonlyArray1<'_, u8>>,
        precursor_decoy: Option<PyReadonlyArray1<'_, u8>>,
        precursor_elution_group_idx: Option<PyReadonlyArray1<'_, usize>>,
        precursor_channel: Option<PyReadonlyArray1<'_, i64>>,
    ) -> PyResult<Self> {
        let precursor_idx = precursor_idx.as_array().to_vec();
        let mut annotations = PrecursorAnnotations::unknown(&precursor_idx);
        if let Some(charge) = precursor_charge {
            annotations.charge = charge.as_array().to_vec();
        }
        if let Some(decoy) = precursor_decoy {
            annotations.decoy = decoy.as_array().to_vec();
        }
        if let Some(elution_group_idx) = precursor_elution_group_idx {
            annotations.elution_group_idx = elution_group_idx.as_array().to_vec();
        }
        if let Some(channel) = precursor_channel {
            annotations.channel = channel.as_array().to_vec();
        }

        Self::from_columns(
            precursor_idx,
            precursor_mz_library.as_array().to_vec(),
            precursor_mz.as_array().to_vec(),
            precursor_rt_library.as_array().to_vec(),
            precursor_rt.as_array().to_vec(),
            precursor_naa.as_array().to_vec(),
            annotations,
            flat_frag_start_idx.as_array().to_vec(),
            flat_frag_stop_idx.as_array().to_vec(),
            fragment_mz_library.as_array().to_vec(),
            fragment_mz.as_array().to_vec(),
            fragment_intensity.as_array().to_vec(),
            fragment_cardinality.as_array().to_vec(),
            fragment_charge.as_array().to_vec(),
            fragment_loss_type.as_array().to_vec(),
            fragment_number.as_array().to_vec(),
            fragment_position.as_array().to_vec(),
            fragment_type.as_array().to_vec(),
        )
        .map_err(PyValueError::new_err)
    }

    /// Reads the flat spectral library that alphabase `SpecLibFlat.save_hdf` wrote to `path`.
    ///
    /// The library values are also the search values.
    #[staticmethod]
    fn from_hdf(path: PathBuf) -> PyResult<Self> {
        read_flat_hdf(&path).map_err(PyValueError::new_err)
    }

    /// Returns the view of this library for the search of `dia_data`.
    ///
    /// 1. Scales the normalized library RT to the RT range of `dia_data`, see `normalize_rt`.
    /// 2. Removes the precursors whose library m/z is outside the isolation windows of the DIA cycle.
    /// 3. If `channels` is given, removes the precursors of the other channels.
    ///
    /// The search values of the view are the library values.
    #[pyo3(signature = (dia_data, channels = None))]
    fn for_run(&self, dia_data: PyRef<'_, DIAData>, channels: Option<Vec<i64>>) -> PyResult<Self> {
        let rt_values = &dia_data.rt_values;
        if rt_values.is_empty() {
            return Err(PyValueError::new_err("The DIA data has no RT values"));
        }
        let (mz_lower, mz_upper) = dia_data
            .cycle
            .iter()
            .filter(|&&mz| mz > 0.0)
            .fold(None, |limits: Option<(f32, f32)>, &mz| match limits {
                None => Some((mz, mz)),
                Some((lower, upper)) => Some((lower.min(mz), upper.max(mz))),
            })
            .ok_or_else(|| PyValueError::new_err("The DIA cycle has no isolation window"))?;

        let library = self
            .normalize_rt(rt_values[0], rt_values[rt_values.len() - 1])
            .filter_precursor_mz(mz_lower, mz_upper);
        Ok(match channels {
            Some(channels) => library.filter_channels(&channels),
            None => library,
        })
    }

    /// Returns a view with only the precursors in `precursor_idx`. The search values are kept.
    ///
    /// Raises `ValueError` if a precursor is not in this view.
    fn subset(&self, precursor_idx: PyReadonlyArray1<'_, usize>) -> PyResult<Self> {
        let precursor_idx = precursor_idx.as_array();
        let precursor_idx = precursor_idx
            .as_slice()
            .map(|s| s.to_vec())
            .unwrap_or_else(|| precursor_idx.iter().copied().collect());
        self.subset_by_idx(&precursor_idx)
            .map_err(PyValueError::new_err)
    }

    /// Returns a view with the search values of a calibration.
    ///
    /// For each fitted estimator, the search value is the calibrated library value.
    /// For each estimator that is `None`, the search value is the library value.
    ///
    /// Raises `ValueError` if an estimator is not fitted.
    #[pyo3(signature = (rt = None, precursor_mz = None, fragment_mz = None))]
    fn calibrated(
        &self,
        rt: Option<PyRef<'_, CalibrationEstimator>>,
        precursor_mz: Option<PyRef<'_, CalibrationEstimator>>,
        fragment_mz: Option<PyRef<'_, CalibrationEstimator>>,
    ) -> PyResult<Self> {
        self.with_calibration(
            rt.as_deref(),
            precursor_mz.as_deref(),
            fragment_mz.as_deref(),
        )
        .map_err(PyValueError::new_err)
    }

    /// The `precursor_idx` values of this view, ascending.
    #[getter(precursor_idx)]
    fn precursor_idx_py<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray1<usize>> {
        self.precursor_idx().into_pyarray(py)
    }

    /// Returns the precursor columns of this view as a dict of numpy arrays.
    ///
    /// The columns are `precursor_idx`, `mz_library`, `mz`, `rt_library`, `rt`, `nAA`, `charge`, `decoy`,
    /// `elution_group_idx`, `channel`, `flat_frag_start_idx` and `flat_frag_stop_idx`.
    /// `mz` and `rt` are the search values. `flat_frag_start_idx` and `flat_frag_stop_idx` are the
    /// fragment positions in the library file.
    fn precursor_table<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let data = &self.data;
        let rows = &self.rows;
        let table = PyDict::new(py);
        table.set_item("precursor_idx", self.precursor_idx().into_pyarray(py))?;
        table.set_item(
            "mz_library",
            gather(rows, &data.precursor_mz_library).into_pyarray(py),
        )?;
        table.set_item("mz", self.precursor_mz.clone().into_pyarray(py))?;
        table.set_item(
            "rt_library",
            self.precursor_rt_library.clone().into_pyarray(py),
        )?;
        table.set_item("rt", self.precursor_rt.clone().into_pyarray(py))?;
        table.set_item("nAA", gather(rows, &data.precursor_naa).into_pyarray(py))?;
        table.set_item(
            "charge",
            gather(rows, &data.precursor_charge).into_pyarray(py),
        )?;
        table.set_item(
            "decoy",
            gather(rows, &data.precursor_decoy).into_pyarray(py),
        )?;
        table.set_item(
            "elution_group_idx",
            gather(rows, &data.precursor_elution_group_idx).into_pyarray(py),
        )?;
        table.set_item(
            "channel",
            gather(rows, &data.precursor_channel).into_pyarray(py),
        )?;
        table.set_item(
            "flat_frag_start_idx",
            gather(rows, &data.flat_frag_start_idx).into_pyarray(py),
        )?;
        table.set_item(
            "flat_frag_stop_idx",
            gather(rows, &data.flat_frag_stop_idx).into_pyarray(py),
        )?;
        Ok(table)
    }

    /// Returns the fragment columns of the precursors of this view as a dict of numpy arrays.
    ///
    /// The columns are `precursor_idx`, `mz_library`, `mz`, `intensity`, `cardinality`, `charge`,
    /// `loss_type`, `number`, `position` and `type`. `mz` is the search value. The fragments are in the
    /// order of the precursors and, for each precursor, in the order of the library file.
    fn fragment_table<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let data = &self.data;
        let num_fragments = self.num_fragments();
        let mut precursor_idx = Vec::with_capacity(num_fragments);
        let mut fragment_mz = Vec::with_capacity(num_fragments);
        let mut positions = Vec::with_capacity(num_fragments);
        for (i, &r) in self.rows.iter().enumerate() {
            let range = data.flat_frag_start_idx[r]..data.flat_frag_stop_idx[r];
            precursor_idx.extend(std::iter::repeat_n(data.precursor_idx[r], range.len()));
            fragment_mz.extend_from_slice(self.fragment_mz_of(i));
            positions.extend(range);
        }
        let column_f32 = |values: &[f32]| gather(&positions, values);
        let column_u8 = |values: &[u8]| gather(&positions, values);

        let table = PyDict::new(py);
        table.set_item("precursor_idx", precursor_idx.into_pyarray(py))?;
        table.set_item(
            "mz_library",
            column_f32(&data.fragment_mz_library).into_pyarray(py),
        )?;
        table.set_item("mz", fragment_mz.into_pyarray(py))?;
        table.set_item(
            "intensity",
            column_f32(&data.fragment_intensity).into_pyarray(py),
        )?;
        table.set_item(
            "cardinality",
            column_u8(&data.fragment_cardinality).into_pyarray(py),
        )?;
        table.set_item("charge", column_u8(&data.fragment_charge).into_pyarray(py))?;
        table.set_item(
            "loss_type",
            column_u8(&data.fragment_loss_type).into_pyarray(py),
        )?;
        table.set_item("number", column_u8(&data.fragment_number).into_pyarray(py))?;
        table.set_item(
            "position",
            column_u8(&data.fragment_position).into_pyarray(py),
        )?;
        table.set_item("type", column_u8(&data.fragment_type).into_pyarray(py))?;
        Ok(table)
    }

    /// The `elution_group_idx` values of the precursors of this view, in the order of `precursor_idx`.
    #[getter(elution_group_idx)]
    fn elution_group_idx_py<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray1<usize>> {
        gather(&self.rows, &self.data.precursor_elution_group_idx).into_pyarray(py)
    }

    /// Number of target precursors of this view.
    #[getter]
    pub fn num_targets(&self) -> usize {
        self.rows
            .iter()
            .filter(|&&r| self.data.precursor_decoy[r] == 0)
            .count()
    }

    /// Number of precursors of this view.
    #[getter]
    pub fn num_precursors(&self) -> usize {
        self.rows.len()
    }

    /// Number of fragments of the precursors of this view.
    #[getter]
    pub fn num_fragments(&self) -> usize {
        self.rows
            .iter()
            .map(|&r| self.data.flat_frag_stop_idx[r] - self.data.flat_frag_start_idx[r])
            .sum()
    }
}

/// Apply fragment filtering and return filtered fragment vectors
type FragmentData = (
    Vec<f32>,
    Vec<f32>,
    Vec<f32>,
    Vec<u8>,
    Vec<u8>,
    Vec<u8>,
    Vec<u8>,
    Vec<u8>,
    Vec<u8>,
);

/// Highest ion number of the b and y ions that `filter_short_ions` drops.
const SHORT_ION_MAX_NUMBER: u8 = 2;

/// b1, b2, y1 and y2 are shared by many precursors and decoys, so they add selection signal at many wrong retention times.
fn is_short_ion(fragment_type: u8, number: u8) -> bool {
    (fragment_type == crate::constants::FragmentType::B
        || fragment_type == crate::constants::FragmentType::Y)
        && number <= SHORT_ION_MAX_NUMBER
}

/// Filters and sorts fragments based on intensity and fragment m/z.
///
/// This function performs the following operations:
/// 1. Optionally filters out fragments with zero intensity (if `non_zero` is true)
/// 2. Optionally filters out y1 ions and the short b1, b2, y1 and y2 ions
/// 3. Selects the top-k fragments by intensity using partial sorting
/// 4. Sorts the selected fragments by fragment_mz in ascending order
///
/// # Arguments
///
/// * `fragment_mz` - Fragment m/z values
/// * `fragment_mz_library` - Library fragment m/z values
/// * `fragment_intensity` - Fragment intensities
/// * `fragment_cardinality` - Fragment cardinality values
/// * `fragment_charge` - Fragment charge states
/// * `fragment_loss_type` - Fragment loss type annotations
/// * `fragment_number` - Fragment number annotations
/// * `fragment_position` - Fragment position annotations
/// * `fragment_type` - Fragment type annotations
/// * `non_zero` - If true, filters out fragments with zero intensity
/// * `filter_y1_ions` - If true, filters out y1 ions
/// * `filter_short_ions` - If true, filters out b1, b2, y1 and y2 before the top-k choice
/// * `top_k_fragments` - Maximum number of fragments to return (top-k by intensity)
///
/// # Returns
///
/// Returns a tuple of filtered and sorted fragment data vectors, ordered by fragment_mz ascending
#[allow(clippy::too_many_arguments)]
#[allow(clippy::type_complexity)]
pub fn filter_sort_fragments(
    fragment_mz: &[f32],
    fragment_mz_library: &[f32],
    fragment_intensity: &[f32],
    fragment_cardinality: &[u8],
    fragment_charge: &[u8],
    fragment_loss_type: &[u8],
    fragment_number: &[u8],
    fragment_position: &[u8],
    fragment_type: &[u8],
    non_zero: bool,
    filter_y1_ions: bool,
    filter_short_ions: bool,
    top_k_fragments: usize,
) -> FragmentData {
    let mut fragment_data: Vec<(f32, f32, f32, u8, u8, u8, u8, u8, u8, usize)> = (0..fragment_mz
        .len())
        .map(|idx| {
            (
                fragment_mz[idx],
                fragment_mz_library[idx],
                fragment_intensity[idx],
                fragment_cardinality[idx],
                fragment_charge[idx],
                fragment_loss_type[idx],
                fragment_number[idx],
                fragment_position[idx],
                fragment_type[idx],
                idx,
            )
        })
        .collect();

    // Filter non-zero intensities if requested
    if non_zero {
        fragment_data.retain(|(_, _, intensity, _, _, _, _, _, _, _)| *intensity > 0.0);
    }

    // Filter out y1 ions if requested (fragment_type = Y (121) AND fragment_number = 1)
    if filter_y1_ions {
        fragment_data.retain(|(_, _, _, _, _, _, number, _, fragment_type, _)| {
            !(*fragment_type == crate::constants::FragmentType::Y && *number == 1)
        });
    }

    if filter_short_ions {
        fragment_data.retain(|(_, _, _, _, _, _, number, _, fragment_type, _)| {
            !is_short_ion(*fragment_type, *number)
        });
    }

    // Use partial sorting for top-k selection - much faster than full sort
    let k = top_k_fragments.min(fragment_data.len());
    if k < fragment_data.len() {
        // Partial sort: only sort the k-th element and everything before it
        fragment_data.select_nth_unstable_by(k, |a, b| {
            b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal)
        });
        fragment_data.truncate(k);
    }
    // Sort by fragment_mz in ascending order
    fragment_data.sort_by(
        |(a, _, _, _, _, _, _, _, _, _), (b, _, _, _, _, _, _, _, _, _)| {
            a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)
        },
    );

    let mut mz_vec = Vec::new();
    let mut mz_library_vec = Vec::new();
    let mut intensity_vec = Vec::new();
    let mut cardinality_vec = Vec::new();
    let mut charge_vec = Vec::new();
    let mut loss_type_vec = Vec::new();
    let mut number_vec = Vec::new();
    let mut position_vec = Vec::new();
    let mut type_vec = Vec::new();

    for (
        mz,
        mz_library,
        intensity,
        cardinality,
        charge,
        loss_type,
        number,
        position,
        frag_type,
        _,
    ) in fragment_data
    {
        mz_vec.push(mz);
        mz_library_vec.push(mz_library);
        intensity_vec.push(intensity);
        cardinality_vec.push(cardinality);
        charge_vec.push(charge);
        loss_type_vec.push(loss_type);
        number_vec.push(number);
        position_vec.push(position);
        type_vec.push(frag_type);
    }

    (
        mz_vec,
        mz_library_vec,
        intensity_vec,
        cardinality_vec,
        charge_vec,
        loss_type_vec,
        number_vec,
        position_vec,
        type_vec,
    )
}

/// Returns `values[i]` for each `i` in `indices`.
fn gather<T: Copy>(indices: &[usize], values: &[T]) -> Vec<T> {
    indices.iter().map(|&i| values[i]).collect()
}

/// Returns `Err` if a column of `group` does not have `expected` values.
fn check_lengths(group: &str, expected: usize, lengths: &[(&str, usize)]) -> Result<(), String> {
    match lengths.iter().find(|(_, length)| *length != expected) {
        Some((name, length)) => Err(format!(
            "The {group} column '{name}' has {length} values, expected {expected}"
        )),
        None => Ok(()),
    }
}

// Regular Rust implementation (not exposed to Python)
impl SpecLibFlat {
    /// Returns a view of all precursors of `data`, with the library values as search values.
    fn from_data(data: LibraryData) -> Self {
        let rows: Vec<usize> = (0..data.precursor_idx.len()).collect();
        Self {
            precursor_rt_library: data.precursor_rt_library.clone(),
            precursor_rt: data.precursor_rt_library.clone(),
            precursor_mz: data.precursor_mz_library.clone(),
            fragment_mz: None,
            rows,
            data: Arc::new(data),
        }
    }

    /// Builds the library from plain vectors, without a Python interpreter.
    ///
    /// The precursors are targets with charge 0, channel 0 and an own elution group, see
    /// [`PrecursorAnnotations::unknown`]. Panics if the vectors do not form a valid library, see
    /// [`SpecLibFlat::from_columns`].
    #[allow(clippy::too_many_arguments)]
    pub fn from_vecs(
        precursor_idx: Vec<usize>,
        precursor_mz_library: Vec<f32>,
        precursor_mz: Vec<f32>,
        precursor_rt_library: Vec<f32>,
        precursor_rt: Vec<f32>,
        precursor_naa: Vec<u8>,
        flat_frag_start_idx: Vec<usize>,
        flat_frag_stop_idx: Vec<usize>,
        fragment_mz_library: Vec<f32>,
        fragment_mz: Vec<f32>,
        fragment_intensity: Vec<f32>,
        fragment_cardinality: Vec<u8>,
        fragment_charge: Vec<u8>,
        fragment_loss_type: Vec<u8>,
        fragment_number: Vec<u8>,
        fragment_position: Vec<u8>,
        fragment_type: Vec<u8>,
    ) -> Self {
        let annotations = PrecursorAnnotations::unknown(&precursor_idx);
        Self::from_columns(
            precursor_idx,
            precursor_mz_library,
            precursor_mz,
            precursor_rt_library,
            precursor_rt,
            precursor_naa,
            annotations,
            flat_frag_start_idx,
            flat_frag_stop_idx,
            fragment_mz_library,
            fragment_mz,
            fragment_intensity,
            fragment_cardinality,
            fragment_charge,
            fragment_loss_type,
            fragment_number,
            fragment_position,
            fragment_type,
        )
        .expect("The vectors do not form a valid spectral library")
    }

    /// Builds the library from its columns.
    ///
    /// `precursor_mz`, `precursor_rt` and `fragment_mz` are the search values. The precursor columns are
    /// reordered by `precursor_idx` so that lookups can use binary search. The fragment columns keep
    /// their order.
    ///
    /// Returns `Err` if the columns do not have the same lengths, if a fragment range is not in the
    /// fragment columns, or if a `precursor_idx` value is not unique.
    #[allow(clippy::too_many_arguments)]
    pub fn from_columns(
        precursor_idx: Vec<usize>,
        precursor_mz_library: Vec<f32>,
        precursor_mz: Vec<f32>,
        precursor_rt_library: Vec<f32>,
        precursor_rt: Vec<f32>,
        precursor_naa: Vec<u8>,
        annotations: PrecursorAnnotations,
        flat_frag_start_idx: Vec<usize>,
        flat_frag_stop_idx: Vec<usize>,
        fragment_mz_library: Vec<f32>,
        fragment_mz: Vec<f32>,
        fragment_intensity: Vec<f32>,
        fragment_cardinality: Vec<u8>,
        fragment_charge: Vec<u8>,
        fragment_loss_type: Vec<u8>,
        fragment_number: Vec<u8>,
        fragment_position: Vec<u8>,
        fragment_type: Vec<u8>,
    ) -> Result<Self, String> {
        let num_precursors = precursor_idx.len();
        check_lengths(
            "precursor",
            num_precursors,
            &[
                ("mz_library", precursor_mz_library.len()),
                ("mz", precursor_mz.len()),
                ("rt_library", precursor_rt_library.len()),
                ("rt", precursor_rt.len()),
                ("nAA", precursor_naa.len()),
                ("charge", annotations.charge.len()),
                ("decoy", annotations.decoy.len()),
                ("elution_group_idx", annotations.elution_group_idx.len()),
                ("channel", annotations.channel.len()),
                ("flat_frag_start_idx", flat_frag_start_idx.len()),
                ("flat_frag_stop_idx", flat_frag_stop_idx.len()),
            ],
        )?;
        let num_fragments = fragment_mz_library.len();
        check_lengths(
            "fragment",
            num_fragments,
            &[
                ("mz", fragment_mz.len()),
                ("intensity", fragment_intensity.len()),
                ("cardinality", fragment_cardinality.len()),
                ("charge", fragment_charge.len()),
                ("loss_type", fragment_loss_type.len()),
                ("number", fragment_number.len()),
                ("position", fragment_position.len()),
                ("type", fragment_type.len()),
            ],
        )?;
        if let Some(i) =
            (0..num_precursors).find(|&i| flat_frag_start_idx[i] > flat_frag_stop_idx[i])
        {
            return Err(format!(
                "flat_frag_start_idx {} is larger than flat_frag_stop_idx {}",
                flat_frag_start_idx[i], flat_frag_stop_idx[i]
            ));
        }
        if let Some(stop) = flat_frag_stop_idx
            .iter()
            .find(|&&stop| stop > num_fragments)
        {
            return Err(format!(
                "flat_frag_stop_idx {stop} is larger than the number of fragments {num_fragments}"
            ));
        }

        let mut order: Vec<usize> = (0..num_precursors).collect();
        order.sort_by_key(|&i| precursor_idx[i]);
        if let Some(pair) = order
            .windows(2)
            .find(|pair| precursor_idx[pair[0]] == precursor_idx[pair[1]])
        {
            return Err(format!(
                "precursor_idx {} is not unique",
                precursor_idx[pair[0]]
            ));
        }

        let data = LibraryData {
            precursor_idx: gather(&order, &precursor_idx),
            precursor_mz_library: gather(&order, &precursor_mz_library),
            precursor_rt_library: gather(&order, &precursor_rt_library),
            precursor_naa: gather(&order, &precursor_naa),
            precursor_charge: gather(&order, &annotations.charge),
            precursor_decoy: gather(&order, &annotations.decoy),
            precursor_elution_group_idx: gather(&order, &annotations.elution_group_idx),
            precursor_channel: gather(&order, &annotations.channel),
            flat_frag_start_idx: gather(&order, &flat_frag_start_idx),
            flat_frag_stop_idx: gather(&order, &flat_frag_stop_idx),
            fragment_mz_library,
            fragment_intensity,
            fragment_cardinality,
            fragment_charge,
            fragment_loss_type,
            fragment_number,
            fragment_position,
            fragment_type,
        };

        let mut library = Self::from_data(data);
        library.precursor_mz = gather(&order, &precursor_mz);
        library.precursor_rt = gather(&order, &precursor_rt);
        if fragment_mz != library.data.fragment_mz_library {
            library.fragment_mz = Some(library.fragment_mz_from(|range| &fragment_mz[range]));
        }
        Ok(library)
    }

    /// The `precursor_idx` values of this view, ascending.
    pub fn precursor_idx(&self) -> Vec<usize> {
        gather(&self.rows, &self.data.precursor_idx)
    }

    /// Fragment positions in the library file of precursor `index` of this view.
    fn fragment_range(&self, index: usize) -> std::ops::Range<usize> {
        let row = self.rows[index];
        self.data.flat_frag_start_idx[row]..self.data.flat_frag_stop_idx[row]
    }

    /// Search fragment m/z values of precursor `index` of this view.
    fn fragment_mz_of(&self, index: usize) -> &[f32] {
        match &self.fragment_mz {
            Some(fragment_mz) => {
                &fragment_mz.values[fragment_mz.offsets[index]..fragment_mz.offsets[index + 1]]
            }
            None => &self.data.fragment_mz_library[self.fragment_range(index)],
        }
    }

    /// Search fragment m/z values for all precursors of this view, from `values_of` for each
    /// fragment range in the library file.
    fn fragment_mz_from<'a>(
        &self,
        values_of: impl Fn(std::ops::Range<usize>) -> &'a [f32],
    ) -> FragmentMz {
        let mut offsets = Vec::with_capacity(self.rows.len() + 1);
        let mut values = Vec::with_capacity(self.num_fragments());
        offsets.push(0);
        for index in 0..self.rows.len() {
            values.extend_from_slice(values_of(self.fragment_range(index)));
            offsets.push(values.len());
        }
        FragmentMz { offsets, values }
    }

    /// Returns a view in which the library RT is scaled to the range from `rt_start` to `rt_stop`.
    ///
    /// The minimum and the maximum library RT of the precursors of this view become `rt_start` and
    /// `rt_stop`. The calculation is the same as the two `np.interp` calls of alphaDIA `_norm_to_rt`.
    /// The search RT is the new library RT. The other search values are kept.
    pub fn normalize_rt(&self, rt_start: f32, rt_stop: f32) -> Self {
        let (rt_min, rt_max) = self
            .precursor_rt_library
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(min, max), &rt| {
                (min.min(rt as f64), max.max(rt as f64))
            });
        let (rt_start, rt_stop) = (rt_start as f64, rt_stop as f64);

        let precursor_rt_library: Vec<f32> = self
            .precursor_rt_library
            .iter()
            .map(|&rt| {
                let rt_norm = interp(rt as f64, rt_min, rt_max, 0.0, 1.0);
                interp(rt_norm, 0.0, 1.0, rt_start, rt_stop) as f32
            })
            .collect();
        Self {
            precursor_rt: precursor_rt_library.clone(),
            precursor_rt_library,
            ..self.clone()
        }
    }

    /// Returns a view without the precursors whose library m/z is not in the range from `mz_lower` to `mz_upper`.
    ///
    /// The limits are included. The search m/z values are the library values.
    pub fn filter_precursor_mz(&self, mz_lower: f32, mz_upper: f32) -> Self {
        let keep: Vec<usize> = (0..self.rows.len())
            .filter(|&i| {
                let mz = self.data.precursor_mz_library[self.rows[i]];
                mz >= mz_lower && mz <= mz_upper
            })
            .collect();
        let library = self.select(&keep);
        Self {
            precursor_mz: gather(&library.rows, &self.data.precursor_mz_library),
            fragment_mz: None,
            ..library
        }
    }

    /// Returns a view with only the precursors of `channels`. The search values are kept.
    pub fn filter_channels(&self, channels: &[i64]) -> Self {
        let keep: Vec<usize> = (0..self.rows.len())
            .filter(|&i| channels.contains(&self.data.precursor_channel[self.rows[i]]))
            .collect();
        self.select(&keep)
    }

    /// Returns a view with only the precursors in `precursor_idx`. The search values are kept.
    ///
    /// Returns `Err` if a precursor is not in this view.
    pub fn subset_by_idx(&self, precursor_idx: &[usize]) -> Result<Self, String> {
        let mut indices = Vec::with_capacity(precursor_idx.len());
        let mut num_missing = 0usize;
        for &idx in precursor_idx {
            match self.position_of(idx) {
                Some(index) => indices.push(index),
                None => num_missing += 1,
            }
        }
        if num_missing > 0 {
            return Err(format!(
                "{num_missing} of {} precursors are not in the spectral library",
                precursor_idx.len()
            ));
        }
        indices.sort_unstable();
        indices.dedup();
        Ok(self.select(&indices))
    }

    /// Returns a view with the search values of a calibration, see `calibrated`.
    ///
    /// Returns `Err` if an estimator is not fitted.
    pub fn with_calibration(
        &self,
        rt: Option<&CalibrationEstimator>,
        precursor_mz: Option<&CalibrationEstimator>,
        fragment_mz: Option<&CalibrationEstimator>,
    ) -> Result<Self, String> {
        let precursor_mz_library = gather(&self.rows, &self.data.precursor_mz_library);
        let precursor_rt = match rt {
            Some(estimator) => estimator.predict_values(&self.precursor_rt_library)?,
            None => self.precursor_rt_library.clone(),
        };
        let precursor_mz = match precursor_mz {
            Some(estimator) => estimator.predict_values(&precursor_mz_library)?,
            None => precursor_mz_library,
        };
        let fragment_mz = match fragment_mz {
            Some(estimator) => {
                let library_mz =
                    self.fragment_mz_from(|range| &self.data.fragment_mz_library[range]);
                Some(FragmentMz {
                    values: estimator.predict_values(&library_mz.values)?,
                    offsets: library_mz.offsets,
                })
            }
            None => None,
        };
        Ok(Self {
            precursor_rt,
            precursor_mz,
            fragment_mz,
            ..self.clone()
        })
    }

    /// Position in this view of the precursor `precursor_idx`, or None if it is not in this view.
    fn position_of(&self, precursor_idx: usize) -> Option<usize> {
        self.rows
            .binary_search_by_key(&precursor_idx, |&row| self.data.precursor_idx[row])
            .ok()
    }

    /// Returns a view with the precursors at the ascending positions `indices` of this view.
    ///
    /// The shared columns are not copied. Search fragment m/z values that differ from the library
    /// values are copied for the selected precursors.
    fn select(&self, indices: &[usize]) -> Self {
        let fragment_mz = self.fragment_mz.as_ref().map(|fragment_mz| {
            let mut offsets = Vec::with_capacity(indices.len() + 1);
            let mut values = Vec::new();
            offsets.push(0);
            for &i in indices {
                values.extend_from_slice(
                    &fragment_mz.values[fragment_mz.offsets[i]..fragment_mz.offsets[i + 1]],
                );
                offsets.push(values.len());
            }
            FragmentMz { offsets, values }
        });
        Self {
            data: Arc::clone(&self.data),
            rows: gather(indices, &self.rows),
            precursor_rt_library: gather(indices, &self.precursor_rt_library),
            precursor_rt: gather(indices, &self.precursor_rt),
            precursor_mz: gather(indices, &self.precursor_mz),
            fragment_mz,
        }
    }

    pub fn get_precursor(&self, index: usize) -> Precursor {
        let data = &self.data;
        let row = self.rows[index];
        let range = self.fragment_range(index);

        Precursor {
            precursor_idx: data.precursor_idx[row],
            mz: self.precursor_mz[index],
            mz_library: data.precursor_mz_library[row],
            rt: self.precursor_rt[index],
            rt_library: self.precursor_rt_library[index],
            naa: data.precursor_naa[row],
            fragment_mz: self.fragment_mz_of(index).to_vec(),
            fragment_mz_library: data.fragment_mz_library[range.clone()].to_vec(),
            fragment_intensity: data.fragment_intensity[range.clone()].to_vec(),
            fragment_cardinality: data.fragment_cardinality[range.clone()].to_vec(),
            fragment_charge: data.fragment_charge[range.clone()].to_vec(),
            fragment_loss_type: data.fragment_loss_type[range.clone()].to_vec(),
            fragment_number: data.fragment_number[range.clone()].to_vec(),
            fragment_position: data.fragment_position[range.clone()].to_vec(),
            fragment_type: data.fragment_type[range].to_vec(),
        }
    }

    pub fn get_precursor_filtered(
        &self,
        index: usize,
        non_zero: bool,
        filter_y1_ions: bool,
        filter_short_ions: bool,
        top_k_fragments: usize,
    ) -> Precursor {
        let data = &self.data;
        let row = self.rows[index];
        let range = self.fragment_range(index);

        let (
            fragment_mz,
            fragment_mz_library,
            fragment_intensity,
            fragment_cardinality,
            fragment_charge,
            fragment_loss_type,
            fragment_number,
            fragment_position,
            fragment_type,
        ) = filter_sort_fragments(
            self.fragment_mz_of(index),
            &data.fragment_mz_library[range.clone()],
            &data.fragment_intensity[range.clone()],
            &data.fragment_cardinality[range.clone()],
            &data.fragment_charge[range.clone()],
            &data.fragment_loss_type[range.clone()],
            &data.fragment_number[range.clone()],
            &data.fragment_position[range.clone()],
            &data.fragment_type[range],
            non_zero,
            filter_y1_ions,
            filter_short_ions,
            top_k_fragments,
        );

        Precursor {
            precursor_idx: data.precursor_idx[row],
            mz: self.precursor_mz[index],
            mz_library: data.precursor_mz_library[row],
            rt: self.precursor_rt[index],
            rt_library: self.precursor_rt_library[index],
            naa: data.precursor_naa[row],
            fragment_mz,
            fragment_mz_library,
            fragment_intensity,
            fragment_cardinality,
            fragment_charge,
            fragment_loss_type,
            fragment_number,
            fragment_position,
            fragment_type,
        }
    }

    pub fn get_precursor_by_idx_filtered(
        &self,
        precursor_idx: usize,
        non_zero: bool,
        filter_y1_ions: bool,
        filter_short_ions: bool,
        top_k_fragments: usize,
    ) -> Option<Precursor> {
        self.position_of(precursor_idx).map(|index| {
            self.get_precursor_filtered(
                index,
                non_zero,
                filter_y1_ions,
                filter_short_ions,
                top_k_fragments,
            )
        })
    }
}

/// Linear interpolation from `[x_start, x_stop]` to `[y_start, y_stop]`, the same as `np.interp` with two points.
///
/// Values outside the range are clipped. A value at or above `x_stop` gives `y_stop`, also if the range is empty.
fn interp(x: f64, x_start: f64, x_stop: f64, y_start: f64, y_stop: f64) -> f64 {
    if x >= x_stop {
        y_stop
    } else if x <= x_start {
        y_start
    } else {
        (y_stop - y_start) / (x_stop - x_start) * (x - x_start) + y_start
    }
}

#[cfg(test)]
mod tests;

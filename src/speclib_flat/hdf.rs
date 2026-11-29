//! Reads a flat spectral library from the HDF file that alphabase `SpecLibFlat.save_hdf` writes.
//!
//! The file holds one dataset per column in the groups `library/precursor_df` and
//! `library/fragment_df`. alphabase compresses the datasets with LZF and shuffle.
//! HDF5 converts the stored numeric types to the types that `SpecLibFlat` uses.

use super::{PrecursorAnnotations, SpecLibFlat};
use hdf5::{File, Group, H5Type};
use std::path::Path;

const PRECURSOR_GROUP: &str = "library/precursor_df";
const FRAGMENT_GROUP: &str = "library/fragment_df";

/// Reads the column `name` of the dataframe group `group` and converts it to `T`.
fn read_column<T: H5Type>(group: &Group, name: &str) -> Result<Vec<T>, String> {
    let dataset = group
        .dataset(name)
        .map_err(|e| format!("Column '{name}' not found in '{}': {e}", group.name()))?;
    dataset
        .read_raw::<T>()
        .map_err(|e| format!("Could not read column '{name}' of '{}': {e}", group.name()))
}

/// Reads an index column. Negative values are an error.
fn read_index_column(group: &Group, name: &str) -> Result<Vec<usize>, String> {
    read_column::<i64>(group, name)?
        .into_iter()
        .map(|value| {
            usize::try_from(value).map_err(|_| {
                format!(
                    "Column '{name}' of '{}' has the negative value {value}",
                    group.name()
                )
            })
        })
        .collect()
}

/// Reads the flat spectral library in `path`.
///
/// The library values are also used as the search values: `precursor_mz` is `mz_library`,
/// `precursor_rt` is `rt_library` and `fragment_mz` is the fragment `mz_library`.
/// The precursor columns `charge`, `decoy`, `elution_group_idx` and `channel` are required.
pub fn read_flat_hdf(path: &Path) -> Result<SpecLibFlat, String> {
    let file = File::open(path).map_err(|e| format!("Could not open '{}': {e}", path.display()))?;
    let precursors = file.group(PRECURSOR_GROUP).map_err(|e| {
        format!(
            "Group '{PRECURSOR_GROUP}' not found in '{}': {e}",
            path.display()
        )
    })?;
    let fragments = file.group(FRAGMENT_GROUP).map_err(|e| {
        format!(
            "Group '{FRAGMENT_GROUP}' not found in '{}': {e}",
            path.display()
        )
    })?;

    let precursor_idx = read_index_column(&precursors, "precursor_idx")?;
    let precursor_mz_library = read_column::<f32>(&precursors, "mz_library")?;
    let precursor_rt_library = read_column::<f32>(&precursors, "rt_library")?;
    let precursor_naa = read_column::<u8>(&precursors, "nAA")?;
    let flat_frag_start_idx = read_index_column(&precursors, "flat_frag_start_idx")?;
    let flat_frag_stop_idx = read_index_column(&precursors, "flat_frag_stop_idx")?;

    let fragment_mz_library = read_column::<f32>(&fragments, "mz_library")?;
    let fragment_intensity = read_column::<f32>(&fragments, "intensity")?;
    let fragment_cardinality = read_column::<u8>(&fragments, "cardinality")?;
    let fragment_charge = read_column::<u8>(&fragments, "charge")?;
    let fragment_loss_type = read_column::<u8>(&fragments, "loss_type")?;
    let fragment_number = read_column::<u8>(&fragments, "number")?;
    let fragment_position = read_column::<u8>(&fragments, "position")?;
    let fragment_type = read_column::<u8>(&fragments, "type")?;

    let annotations = PrecursorAnnotations {
        charge: read_column::<u8>(&precursors, "charge")?,
        decoy: read_column::<u8>(&precursors, "decoy")?,
        elution_group_idx: read_index_column(&precursors, "elution_group_idx")?,
        channel: read_column::<i64>(&precursors, "channel")?,
    };

    SpecLibFlat::from_columns(
        precursor_idx,
        precursor_mz_library.clone(),
        precursor_mz_library,
        precursor_rt_library.clone(),
        precursor_rt_library,
        precursor_naa,
        annotations,
        flat_frag_start_idx,
        flat_frag_stop_idx,
        fragment_mz_library.clone(),
        fragment_mz_library,
        fragment_intensity,
        fragment_cardinality,
        fragment_charge,
        fragment_loss_type,
        fragment_number,
        fragment_position,
        fragment_type,
    )
    .map_err(|e| format!("The library in '{}' is not valid: {e}", path.display()))
}

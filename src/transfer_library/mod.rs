//! Quality control of the transfer learning library.
//!
//! The library that trains the MS2 model keeps a precursor only if its fragments follow the elution profile of the
//! precursor. The measure is the XIC correlation of each fragment, which the search writes next to the intensity.
//!
//! Two decisions per precursor:
//! - The precursor trains the MS2 model if the median correlation of its fragments with a positive intensity is
//!   above `precursor_correlation_cutoff`.
//! - A fragment keeps its intensity if its correlation is above `fragment_correlation_ratio` of that median.
//!   The intensity of every other fragment becomes zero, so that the model does not learn a peak from interference.

use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyReadwriteArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

#[cfg(test)]
mod tests;

/// The median of the values, or `None` if there are none.
///
/// For an even count this is the mean of the two middle values, as in `numpy.median`.
fn median(values: &mut [f32]) -> Option<f32> {
    if values.is_empty() {
        return None;
    }
    values.sort_unstable_by(f32::total_cmp);
    let middle = values.len() / 2;
    Some(if values.len() % 2 == 1 {
        values[middle]
    } else {
        0.5 * (values[middle - 1] + values[middle])
    })
}

/// Decide which precursors train the MS2 model, and zero the intensity of the fragments with a low correlation.
///
/// `intensities` and `correlations` hold one row per fragment and one column per charged fragment type. The
/// fragments of a precursor are the rows from `fragment_start` to `fragment_stop`. `intensities` is changed in
/// place. The returned array tells for each precursor whether it trains the MS2 model.
#[pyfunction]
#[pyo3(signature = (intensities, correlations, fragment_start, fragment_stop, precursor_correlation_cutoff, fragment_correlation_ratio))]
pub fn transfer_library_quality_control<'py>(
    py: Python<'py>,
    mut intensities: PyReadwriteArray2<f32>,
    correlations: PyReadonlyArray2<f32>,
    fragment_start: PyReadonlyArray1<i64>,
    fragment_stop: PyReadonlyArray1<i64>,
    precursor_correlation_cutoff: f32,
    fragment_correlation_ratio: f32,
) -> PyResult<Bound<'py, PyArray1<bool>>> {
    let correlations = correlations.as_array();
    let fragment_start = fragment_start.as_slice()?;
    let fragment_stop = fragment_stop.as_slice()?;
    if fragment_start.len() != fragment_stop.len() {
        return Err(PyValueError::new_err(
            "fragment_start and fragment_stop must have the same length",
        ));
    }
    let num_rows = correlations.nrows();
    let num_columns = correlations.ncols();
    {
        let intensities = intensities.as_array();
        if intensities.nrows() != num_rows || intensities.ncols() != num_columns {
            return Err(PyValueError::new_err(
                "intensities and correlations must have the same shape",
            ));
        }
    }
    let mut intensities = intensities.as_array_mut();
    let intensities = intensities
        .as_slice_mut()
        .ok_or_else(|| PyValueError::new_err("intensities must be contiguous in C order"))?;
    let correlations = correlations
        .as_slice()
        .ok_or_else(|| PyValueError::new_err("correlations must be contiguous in C order"))?;

    let num_precursors = fragment_start.len();
    for precursor in 0..num_precursors {
        let (start, stop) = (fragment_start[precursor], fragment_stop[precursor]);
        if start < 0 || stop < start || stop as usize > num_rows {
            return Err(PyValueError::new_err(
                "fragment_start and fragment_stop must be a range of fragment rows",
            ));
        }
    }

    let mut use_for_ms2 = vec![false; num_precursors];

    // The fragments of a precursor are a block of rows, and the blocks of two precursors never overlap, so the
    // rows of each precursor can be changed in parallel.
    let intensities = AtomicSlice(intensities.as_mut_ptr());
    py.detach(|| {
        use_for_ms2
            .par_iter_mut()
            .enumerate()
            .for_each(|(precursor, use_for_ms2)| {
                let start = fragment_start[precursor] as usize * num_columns;
                let stop = fragment_stop[precursor] as usize * num_columns;
                // SAFETY: the blocks of two precursors do not overlap, and each is written by one task.
                let block = unsafe { intensities.slice(start, stop) };
                let correlations = &correlations[start..stop];

                let mut observed: Vec<f32> = block
                    .iter()
                    .zip(correlations.iter())
                    .filter(|(&intensity, _)| intensity > 0.0)
                    .map(|(_, &correlation)| correlation)
                    .collect();
                let median_correlation = median(&mut observed).unwrap_or(0.0);
                *use_for_ms2 = median_correlation > precursor_correlation_cutoff;

                let cutoff = median_correlation * fragment_correlation_ratio;
                for (intensity, &correlation) in block.iter_mut().zip(correlations.iter()) {
                    if correlation <= cutoff {
                        *intensity = 0.0;
                    }
                }
            });
    });

    Ok(PyArray1::from_vec(py, use_for_ms2))
}

/// A pointer to the intensity rows, so that tasks for different precursors can write their own rows.
struct AtomicSlice(*mut f32);

// SAFETY: the caller gives each task a range of its own, see `transfer_library_quality_control`.
unsafe impl Send for AtomicSlice {}
unsafe impl Sync for AtomicSlice {}

impl AtomicSlice {
    /// # Safety
    /// The range must not overlap the range of another live slice.
    unsafe fn slice(&self, start: usize, stop: usize) -> &mut [f32] {
        std::slice::from_raw_parts_mut(self.0.add(start), stop - start)
    }
}

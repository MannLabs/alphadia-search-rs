//! Research export, not part of the scoring: per candidate, the monoisotopic fragment XICs and mass errors around its
//! apex as the scoring extracts them, and the closest peak of each fragment in a wider mass window around the apex.
//! Offline prototypes of mass-error features read it.

use numpy::ndarray::{Array1, Array2, Array3};
use numpy::IntoPyArray;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyDictMethods};
use rayon::prelude::*;

use crate::candidate::CandidateCollection;
use crate::dense_xic_observation::XicExtractor;
use crate::peak_group_scoring::ScoringParameters;
use crate::speclib_flat::ShortIons;
use crate::traits::DIADataTrait;
use crate::SpecLibFlat;

const PPM: f64 = 1e6;

/// The cycles and the wide mass window of the export.
pub struct TraceExportWindow {
    /// cycles on each side of the apex at the scoring mass tolerance
    pub half_width: usize,
    /// cycles on each side of the apex at `wide_tolerance`
    pub wide_half_width: usize,
    /// mass tolerance (ppm) of the closest-peak search
    pub wide_tolerance: f32,
}

struct CandidateTraces {
    precursor_idx: u64,
    rank: u64,
    cycle_center: u32,
    cycle_start: i32,
    cycle_stop: i32,
    num_fragments: usize,
    fragment_mz: Vec<f32>,
    library_intensity: Vec<f32>,
    fragment_type: Vec<u8>,
    fragment_number: Vec<u8>,
    fragment_charge: Vec<u8>,
    fragment_position: Vec<u8>,
    fragment_loss_type: Vec<u8>,
    xic: Vec<f32>,
    error_ppm: Vec<f32>,
    num_peaks: Vec<u8>,
    wide_error_ppm: Vec<f32>,
    wide_intensity: Vec<f32>,
    wide_num_peaks: Vec<u8>,
}

/// The columns of the cycles `center - half_width ..= center + half_width` that lie inside the run: the first cycle,
/// the cycle after the last, and the column of the first cycle. The apex is always in column `half_width`.
fn clipped_cycles(center: usize, half_width: usize, num_cycles: usize) -> (usize, usize, usize) {
    let start = center.saturating_sub(half_width);
    let stop = (center + half_width + 1).min(num_cycles);
    (start, stop, start + half_width - center)
}

fn candidate_traces<T: DIADataTrait + Sync>(
    params: &ScoringParameters,
    dia_data: &T,
    lib: &SpecLibFlat,
    candidate: &crate::candidate::Candidate,
    window: &TraceExportWindow,
) -> Option<CandidateTraces> {
    let precursor = lib.get_precursor_by_idx_filtered(
        candidate.precursor_idx,
        ShortIons::Keep,
        params.top_k_fragments,
    )?;
    let num_fragments = precursor.fragment_mz.len();
    let num_cycles = dia_data.rt_index().rt.len();
    let width = 2 * window.half_width + 1;
    let wide_width = 2 * window.wide_half_width + 1;
    let mz_values = &dia_data.mz_index().mz;
    let mobility = precursor.mobility_filter(params.mobility_tolerance);
    let rows = || precursor.fragment_mz.iter().copied().enumerate();

    let (start, stop, column_offset) =
        clipped_cycles(candidate.cycle_center, window.half_width, num_cycles);
    let mut intensity_sum = vec![0f64; num_fragments * width];
    let mut mz_sum = vec![0f64; num_fragments * width];
    let mut num_peaks = vec![0u8; num_fragments * width];
    XicExtractor::new(
        dia_data,
        precursor.mz,
        mobility,
        start,
        stop,
        params.mass_tolerance,
    )
    .for_each_row_peak(rows(), |row, cycle, intensity, mz_idx| {
        let cell = row * width + cycle + column_offset;
        intensity_sum[cell] += intensity as f64;
        mz_sum[cell] += intensity as f64 * mz_values[mz_idx] as f64;
        num_peaks[cell] = num_peaks[cell].saturating_add(1);
    });
    let error_ppm = (0..num_fragments * width)
        .map(|cell| {
            if intensity_sum[cell] > 0.0 {
                let library_mz = precursor.fragment_mz[cell / width] as f64;
                ((mz_sum[cell] / intensity_sum[cell] - library_mz) / library_mz * PPM) as f32
            } else {
                0.0
            }
        })
        .collect();

    let (wide_start, wide_stop, wide_offset) =
        clipped_cycles(candidate.cycle_center, window.wide_half_width, num_cycles);
    let mut wide_error_ppm = vec![0f32; num_fragments * wide_width];
    let mut wide_intensity = vec![0f32; num_fragments * wide_width];
    let mut wide_num_peaks = vec![0u8; num_fragments * wide_width];
    XicExtractor::new(
        dia_data,
        precursor.mz,
        mobility,
        wide_start,
        wide_stop,
        window.wide_tolerance,
    )
    .for_each_row_peak(rows(), |row, cycle, intensity, mz_idx| {
        let cell = row * wide_width + cycle + wide_offset;
        let library_mz = precursor.fragment_mz[row] as f64;
        let error = ((mz_values[mz_idx] as f64 - library_mz) / library_mz * PPM) as f32;
        if wide_num_peaks[cell] == 0 || error.abs() < wide_error_ppm[cell].abs() {
            wide_error_ppm[cell] = error;
            wide_intensity[cell] = intensity;
        }
        wide_num_peaks[cell] = wide_num_peaks[cell].saturating_add(1);
    });

    Some(CandidateTraces {
        precursor_idx: candidate.precursor_idx as u64,
        rank: candidate.rank as u64,
        cycle_center: candidate.cycle_center as u32,
        cycle_start: candidate.cycle_start as i32 - candidate.cycle_center as i32,
        cycle_stop: candidate.cycle_stop as i32 - candidate.cycle_center as i32,
        num_fragments,
        fragment_mz: precursor.fragment_mz,
        library_intensity: precursor.fragment_intensity,
        fragment_type: precursor.fragment_type,
        fragment_number: precursor.fragment_number,
        fragment_charge: precursor.fragment_charge,
        fragment_position: precursor.fragment_position,
        fragment_loss_type: precursor.fragment_loss_type,
        xic: intensity_sum.into_iter().map(|x| x as f32).collect(),
        error_ppm,
        num_peaks,
        wide_error_ppm,
        wide_intensity,
        wide_num_peaks,
    })
}

/// The traces of `candidates` as a dict of arrays, one row per candidate in their order. Fragment slots beyond a
/// precursor's fragments have m/z 0. A candidate whose precursor is not in the library keeps an all-zero row.
pub fn export_fragment_traces<T: DIADataTrait + Sync>(
    py: Python,
    params: &ScoringParameters,
    dia_data: &T,
    lib: &SpecLibFlat,
    candidates: &CandidateCollection,
    window: &TraceExportWindow,
) -> PyResult<Py<PyAny>> {
    let traces: Vec<Option<CandidateTraces>> = candidates
        .par_iter()
        .map(|candidate| candidate_traces(params, dia_data, lib, candidate, window))
        .collect();

    let n = traces.len();
    let slots = params.top_k_fragments;
    let width = 2 * window.half_width + 1;
    let wide_width = 2 * window.wide_half_width + 1;

    let mut precursor_idx = Array1::<u64>::zeros(n);
    let mut rank = Array1::<u64>::zeros(n);
    let mut cycle_center = Array1::<u32>::zeros(n);
    let mut cycle_start = Array1::<i32>::zeros(n);
    let mut cycle_stop = Array1::<i32>::zeros(n);
    let mut fragment_mz = Array2::<f32>::zeros((n, slots));
    let mut library_intensity = Array2::<f32>::zeros((n, slots));
    let mut fragment_type = Array2::<u8>::zeros((n, slots));
    let mut fragment_number = Array2::<u8>::zeros((n, slots));
    let mut fragment_charge = Array2::<u8>::zeros((n, slots));
    let mut fragment_position = Array2::<u8>::zeros((n, slots));
    let mut fragment_loss_type = Array2::<u8>::zeros((n, slots));
    let mut xic = Array3::<f32>::zeros((n, slots, width));
    let mut error_ppm = Array3::<f32>::zeros((n, slots, width));
    let mut num_peaks = Array3::<u8>::zeros((n, slots, width));
    let mut wide_error_ppm = Array3::<f32>::zeros((n, slots, wide_width));
    let mut wide_intensity = Array3::<f32>::zeros((n, slots, wide_width));
    let mut wide_num_peaks = Array3::<u8>::zeros((n, slots, wide_width));

    for (i, traces) in traces.into_iter().enumerate() {
        let Some(t) = traces else { continue };
        precursor_idx[i] = t.precursor_idx;
        rank[i] = t.rank;
        cycle_center[i] = t.cycle_center;
        cycle_start[i] = t.cycle_start;
        cycle_stop[i] = t.cycle_stop;
        for f in 0..t.num_fragments.min(slots) {
            fragment_mz[[i, f]] = t.fragment_mz[f];
            library_intensity[[i, f]] = t.library_intensity[f];
            fragment_type[[i, f]] = t.fragment_type[f];
            fragment_number[[i, f]] = t.fragment_number[f];
            fragment_charge[[i, f]] = t.fragment_charge[f];
            fragment_position[[i, f]] = t.fragment_position[f];
            fragment_loss_type[[i, f]] = t.fragment_loss_type[f];
            for c in 0..width {
                xic[[i, f, c]] = t.xic[f * width + c];
                error_ppm[[i, f, c]] = t.error_ppm[f * width + c];
                num_peaks[[i, f, c]] = t.num_peaks[f * width + c];
            }
            for c in 0..wide_width {
                wide_error_ppm[[i, f, c]] = t.wide_error_ppm[f * wide_width + c];
                wide_intensity[[i, f, c]] = t.wide_intensity[f * wide_width + c];
                wide_num_peaks[[i, f, c]] = t.wide_num_peaks[f * wide_width + c];
            }
        }
    }

    let dict = PyDict::new(py);
    dict.set_item("precursor_idx", precursor_idx.into_pyarray(py))?;
    dict.set_item("rank", rank.into_pyarray(py))?;
    dict.set_item("cycle_center", cycle_center.into_pyarray(py))?;
    dict.set_item("cycle_start", cycle_start.into_pyarray(py))?;
    dict.set_item("cycle_stop", cycle_stop.into_pyarray(py))?;
    dict.set_item("fragment_mz", fragment_mz.into_pyarray(py))?;
    dict.set_item("library_intensity", library_intensity.into_pyarray(py))?;
    dict.set_item("fragment_type", fragment_type.into_pyarray(py))?;
    dict.set_item("fragment_number", fragment_number.into_pyarray(py))?;
    dict.set_item("fragment_charge", fragment_charge.into_pyarray(py))?;
    dict.set_item("fragment_position", fragment_position.into_pyarray(py))?;
    dict.set_item("fragment_loss_type", fragment_loss_type.into_pyarray(py))?;
    dict.set_item("xic", xic.into_pyarray(py))?;
    dict.set_item("error_ppm", error_ppm.into_pyarray(py))?;
    dict.set_item("num_peaks", num_peaks.into_pyarray(py))?;
    dict.set_item("wide_error_ppm", wide_error_ppm.into_pyarray(py))?;
    dict.set_item("wide_intensity", wide_intensity.into_pyarray(py))?;
    dict.set_item("wide_num_peaks", wide_num_peaks.into_pyarray(py))?;
    Ok(dict.into())
}

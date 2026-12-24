//! Adapts the library RT to a run: corrects the RT errors of the prediction model that depend on the peptide sequence.

mod algorithm;
#[cfg(test)]
mod tests;

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::utils::require_c_contiguous;
use algorithm::{Adaptation, Identification};

/// Adapts the calibrated RT of a run to the peptide sequence.
///
/// The description below comes from `src/rt_adaptation/DOCS.md`.
#[doc = include_str!("DOCS.md")]
#[pyclass(frozen)]
pub struct RtAdaptation {
    adaptation: Adaptation,
    out_of_fold_rt: Vec<f32>,
}

#[pymethods]
impl RtAdaptation {
    /// Learns the adaptation from identifications. Returns None if it does not lower the residuals of unseen peptides.
    ///
    /// * `sequences` - one row per identification, the ASCII letters of the sequence, padded with zeros.
    /// * `rt` - the calibrated RT.
    /// * `rt_observed` - the observed RT.
    ///
    /// Raises `ValueError` if the lengths differ or an RT is not finite.
    #[staticmethod]
    fn fit(
        py: Python<'_>,
        sequences: PyReadonlyArray2<'_, u8>,
        rt: PyReadonlyArray1<'_, f32>,
        rt_observed: PyReadonlyArray1<'_, f32>,
    ) -> PyResult<Option<Self>> {
        let sequences = Sequences::read(&sequences)?;
        let (rt, rt_observed) = (rt.as_slice()?, rt_observed.as_slice()?);
        if rt.len() != sequences.len || rt_observed.len() != sequences.len {
            return Err(PyValueError::new_err(format!(
                "sequences, rt and rt_observed must have the same length, got {}, {} and {}",
                sequences.len,
                rt.len(),
                rt_observed.len()
            )));
        }
        if !rt.iter().chain(rt_observed).all(|value| value.is_finite()) {
            return Err(PyValueError::new_err("rt and rt_observed must be finite"));
        }
        let identifications: Vec<Identification> = (0..sequences.len)
            .map(|row| Identification {
                sequence: sequences.get(row),
                rt: f64::from(rt[row]),
                residual: f64::from(rt_observed[row]) - f64::from(rt[row]),
            })
            .collect();
        let fitted = py.detach(|| Adaptation::fit(&identifications));
        Ok(fitted.map(|(adaptation, out_of_fold_rt)| Self {
            adaptation,
            out_of_fold_rt: out_of_fold_rt.iter().map(|&rt| rt as f32).collect(),
        }))
    }

    /// The adapted RT of the identifications of the fit, each from a fit without its sequence.
    fn out_of_fold_rt<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        self.out_of_fold_rt.clone().into_pyarray(py)
    }

    /// The adapted RT of peptides with the calibrated RT `rt`. `sequences` as in `fit`.
    ///
    /// Raises `ValueError` if the lengths differ.
    fn predict<'py>(
        &self,
        py: Python<'py>,
        sequences: PyReadonlyArray2<'_, u8>,
        rt: PyReadonlyArray1<'_, f32>,
    ) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let sequences = Sequences::read(&sequences)?;
        let rt = rt.as_slice()?;
        if rt.len() != sequences.len {
            return Err(PyValueError::new_err(format!(
                "sequences and rt must have the same length, got {} and {}",
                sequences.len,
                rt.len()
            )));
        }
        let rows: Vec<u32> = (0..rt.len() as u32).collect();
        Ok(py
            .detach(|| self.adapt_rows(&sequences, &rows, rt))
            .into_pyarray(py))
    }
}

impl RtAdaptation {
    /// The adapted RT of the sequences `rows`, which have the calibrated RT `rt`.
    pub fn adapt_rows(&self, sequences: &Sequences<'_>, rows: &[u32], rt: &[f32]) -> Vec<f32> {
        rows.par_iter()
            .zip(rt)
            .map(|(&row, &rt)| {
                let sequence = sequences.get(row as usize);
                self.adaptation.adapt(sequence, f64::from(rt)) as f32
            })
            .collect()
    }
}

/// `len` sequences of equal width, padded with zeros
pub struct Sequences<'a> {
    letters: &'a [u8],
    width: usize,
    pub len: usize,
}

impl<'a> Sequences<'a> {
    pub fn read(array: &'a PyReadonlyArray2<'_, u8>) -> PyResult<Self> {
        require_c_contiguous(&**array, "sequences")?;
        Ok(Self {
            letters: array.as_slice()?,
            width: array.shape()[1],
            len: array.shape()[0],
        })
    }

    fn get(&self, row: usize) -> &'a [u8] {
        &self.letters[row * self.width..(row + 1) * self.width]
    }
}

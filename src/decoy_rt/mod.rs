//! A retention time for decoys, from a model that is fit on the targets of the library.
//!
//! A decoy has the library RT of its target, although its sequence would elute at another time. Here it gets
//! `decoy RT = target RT + model(decoy) - model(target)`, on the logit scale of [`algorithm::RtScale`]. The model learns the
//! library RT of the targets from their sequence and modifications, so no decoy RT is needed, and RTs of any
//! source and scale can be used. The error of the model for a target cancels in the difference.
//!
//! The model is a linear model per length range ([`linear`]) and a neural network for what the linear model
//! misses ([`network`]). How much of it is used depends on the number of target peptides:
//!
//! - fewer than `NetworkParameters::min_peptides`: the linear model only;
//! - a length range with fewer than `linear::MIN_PEPTIDES`: no linear model. Without the network, the decoys of
//!   these lengths keep the RT of their target.
//!
//! The result does not depend on the order of the precursors or on the number of threads.

mod algorithm;
mod linear;
mod network;
mod peptide;
#[cfg(test)]
mod tests;

use crate::utils::require_c_contiguous;
use network::NetworkParameters;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use peptide::Peptides;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Predicts the retention time of the decoy of each target, with a model that is fit on the targets.
///
/// # Arguments
/// * `sequence` and `decoy_sequence` - ASCII codes, one row per target
/// * `naa` - The number of amino acids of each row
/// * `num_oxidations`, `num_acetylations` - The number of these modifications of each target
/// * `rt` - The library RT of each target, on any scale
///
/// # Returns
/// The library RT of each decoy. It is that of the target if this is not finite, or if all targets have the same RT
#[pyfunction]
pub fn decoy_rt<'py>(
    py: Python<'py>,
    sequence: PyReadonlyArray2<'py, u8>,
    decoy_sequence: PyReadonlyArray2<'py, u8>,
    naa: PyReadonlyArray1<'py, u8>,
    num_oxidations: PyReadonlyArray1<'py, u8>,
    num_acetylations: PyReadonlyArray1<'py, u8>,
    rt: PyReadonlyArray1<'py, f32>,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    require_c_contiguous(&*sequence, "sequence")?;
    require_c_contiguous(&*decoy_sequence, "decoy_sequence")?;
    let targets = Peptides {
        sequences: sequence.as_slice()?,
        sequence_width: sequence.shape()[1],
        naa: naa.as_slice()?,
        num_oxidations: num_oxidations.as_slice()?,
        num_acetylations: num_acetylations.as_slice()?,
    };
    let (decoy_sequences, rt) = (decoy_sequence.as_slice()?, rt.as_slice()?);
    let rt = py
        .detach(|| {
            algorithm::decoy_rt(&targets, decoy_sequences, rt, &NetworkParameters::default())
        })
        .map_err(PyValueError::new_err)?;
    Ok(rt.into_pyarray(py))
}

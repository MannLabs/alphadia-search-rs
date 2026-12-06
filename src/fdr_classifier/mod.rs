//! FDR classifier: quantile feature transform and a small fully connected network.
//!
//! The Python side keeps all state as numpy arrays (quantiles, flat network parameters), so the
//! functions here are stateless. Thus the classifiers pickle and deep-copy like any Python
//! object, and a warm start gives the previous parameters back to the training. Computation runs
//! on the rayon thread pool (`set_num_threads`) with the GIL released.

mod linear;
mod network;
pub(crate) mod quantile;
mod svm;
#[cfg(test)]
#[rustfmt::skip]
mod sklearn_fixture;
#[cfg(test)]
mod tests;

use crate::utils::require_c_contiguous;
use numpy::ndarray::Array2;
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// The default of alphaDIA's torch classifier (`_N_QUANTILES` in `alphadia/fdr/classifiers.py`),
/// so that both classifiers get the same transform. 1001 knots give 1000 equal steps, so the
/// knots are at every 0.1th percentile: the median and 0.1 %, 1 %, ... are knots. sklearn's
/// default of 1000 gives steps of 1/999 instead.
const DEFAULT_N_QUANTILES: usize = 1001;
const DEFAULT_EPOCHS: usize = 10;
const DEFAULT_BATCH_SIZE: usize = 4096;
const DEFAULT_LEARNING_RATE: f32 = 0.001;
const DEFAULT_WEIGHT_DECAY: f32 = 1e-5;

fn matrix<'a>(x: &'a PyReadonlyArray2<'_, f32>, name: &str) -> PyResult<(&'a [f32], usize, usize)> {
    require_c_contiguous(&**x, name)?;
    let shape = x.shape();
    Ok((x.as_slice()?, shape[0], shape[1]))
}

/// Fits a quantile transform with a standard normal output, like sklearn's
/// `QuantileTransformer(output_distribution="normal")`.
///
/// Returns the quantiles as `[n_features, n_quantiles]` (float64). With `subsample`, the
/// quantiles come from that many randomly chosen rows. Raises `ValueError` if `x` has a NaN or
/// infinite value.
#[pyfunction]
#[pyo3(signature = (x, n_quantiles = DEFAULT_N_QUANTILES, subsample = None, seed = 0))]
pub fn fdr_quantile_fit<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f32>,
    n_quantiles: usize,
    subsample: Option<usize>,
    seed: u64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (values, n_rows, n_features) = matrix(&x, "x")?;
    let quantiles = py
        .detach(|| quantile::fit(values, n_rows, n_features, n_quantiles, subsample, seed))
        .map_err(PyValueError::new_err)?;
    let quantiles = Array2::from_shape_vec((n_features, n_quantiles), quantiles)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(quantiles.into_pyarray(py))
}

/// Applies fitted quantiles (from `fdr_quantile_fit`) to `x` and returns float32 normal scores.
/// Raises `ValueError` if `x` has a NaN or infinite value.
///
/// `mid_rank_bounds` maps ties at the lowest / highest quantile to the middle of their tie group
/// instead of clamping them to the clip value as sklearn does (see `quantile::transform`).
#[pyfunction]
#[pyo3(signature = (x, quantiles, mid_rank_bounds = false))]
pub fn fdr_quantile_transform<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f32>,
    quantiles: PyReadonlyArray2<'py, f64>,
    mid_rank_bounds: bool,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let (values, n_rows, n_features) = matrix(&x, "x")?;
    require_c_contiguous(&*quantiles, "quantiles")?;
    if quantiles.shape()[0] != n_features {
        return Err(PyValueError::new_err(format!(
            "quantiles are fitted for {} features, x has {n_features}",
            quantiles.shape()[0]
        )));
    }
    let n_quantiles = quantiles.shape()[1];
    let quantiles = quantiles.as_slice()?;
    let out = py
        .detach(|| {
            quantile::transform(
                values,
                n_rows,
                n_features,
                quantiles,
                n_quantiles,
                mid_rank_bounds,
            )
        })
        .map_err(PyValueError::new_err)?;
    let out = Array2::from_shape_vec((n_rows, n_features), out)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(out.into_pyarray(py))
}

/// Trains the FDR network on `x` (float32 `[rows, features]`) and binary labels `y` (float32).
///
/// Returns the flat float32 parameter vector. With `params`, training continues from earlier
/// parameters (warm start). The kernels are those of the selected SIMD backend
/// (`set_simd_backend`).
#[pyfunction]
#[pyo3(signature = (
    x,
    y,
    hidden_layers,
    epochs = DEFAULT_EPOCHS,
    batch_size = DEFAULT_BATCH_SIZE,
    learning_rate = DEFAULT_LEARNING_RATE,
    weight_decay = DEFAULT_WEIGHT_DECAY,
    seed = 0,
    params = None,
    cosine_schedule = false,
    average_last_epoch = false,
))]
#[allow(clippy::too_many_arguments)]
pub fn fdr_mlp_fit<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f32>,
    y: PyReadonlyArray1<'py, f32>,
    hidden_layers: Vec<usize>,
    epochs: usize,
    batch_size: usize,
    learning_rate: f32,
    weight_decay: f32,
    seed: u64,
    params: Option<PyReadonlyArray1<'py, f32>>,
    cosine_schedule: bool,
    average_last_epoch: bool,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let (values, n_rows, n_features) = matrix(&x, "x")?;
    let labels = y.as_slice()?;
    let init = params
        .map(|p| p.as_slice().map(<[f32]>::to_vec))
        .transpose()?;
    let config = network::TrainConfig {
        hidden_layers,
        epochs,
        batch_size,
        learning_rate,
        weight_decay,
        seed,
        cosine_schedule,
        average_last_epoch,
    };
    let trained = py
        .detach(|| network::train(values, n_rows, n_features, labels, &config, init))
        .map_err(PyValueError::new_err)?;
    Ok(trained.into_pyarray(py))
}

/// The output logits (float32) of the network with `params` for every row of `x`.
#[pyfunction]
#[pyo3(signature = (x, hidden_layers, params))]
pub fn fdr_mlp_predict<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f32>,
    hidden_layers: Vec<usize>,
    params: PyReadonlyArray1<'py, f32>,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let (values, n_rows, n_features) = matrix(&x, "x")?;
    let params = params.as_slice()?;
    let logits = py
        .detach(|| network::predict(values, n_rows, n_features, &hidden_layers, params))
        .map_err(PyValueError::new_err)?;
    Ok(logits.into_pyarray(py))
}

/// Fits a semi-supervised linear discriminant on the `fit_rows` of `x` (float32
/// `[rows, features]`, usually quantile-transformed) with labels `y` (float32, 1 decoy, 0 target).
///
/// After the first fit, the discriminant is fit `iterations` more times on the decoys and the
/// targets up to `confident_qval` of the previous fit (row-level q-value). A refit stops early if
/// fewer than `min_confident_targets` targets are confident. Returns the float64 weights and the
/// offset of the decoy score `x @ weights + offset` (a higher score is more decoy-like). Raises
/// `ValueError` if a class has fewer than two rows.
#[pyfunction]
#[pyo3(signature = (
    x,
    y,
    fit_rows,
    iterations = 2,
    confident_qval = 0.05,
    min_confident_targets = 50,
    ridge = 1e-3,
))]
#[allow(clippy::too_many_arguments)]
pub fn fdr_linear_fit<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f32>,
    y: PyReadonlyArray1<'py, f32>,
    fit_rows: PyReadonlyArray1<'py, i64>,
    iterations: usize,
    confident_qval: f64,
    min_confident_targets: usize,
    ridge: f64,
) -> PyResult<(Bound<'py, PyArray1<f64>>, f64)> {
    let (values, n_rows, n_features) = matrix(&x, "x")?;
    let labels = y.as_slice()?;
    if labels.len() != n_rows {
        return Err(PyValueError::new_err(format!(
            "x has {n_rows} rows, y has {} labels",
            labels.len()
        )));
    }
    let rows: Vec<usize> = fit_rows
        .as_slice()?
        .iter()
        .map(|&r| {
            usize::try_from(r).map_err(|_| PyValueError::new_err("fit_rows must not be negative"))
        })
        .collect::<PyResult<_>>()?;
    let config = linear::LinearConfig {
        iterations,
        confident_qval,
        min_confident_targets,
        ridge,
    };
    let (weights, offset) = py
        .detach(|| linear::fit(values, n_features, labels, &rows, &config))
        .map_err(PyValueError::new_err)?;
    Ok((weights.into_pyarray(py), offset))
}

/// The decoy score `x @ weights + offset` (float32) of every row of `x`.
#[pyfunction]
#[pyo3(signature = (x, weights, offset))]
pub fn fdr_linear_score<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f32>,
    weights: PyReadonlyArray1<'py, f64>,
    offset: f64,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let (values, _, n_features) = matrix(&x, "x")?;
    let weights = weights.as_slice()?;
    if weights.len() != n_features {
        return Err(PyValueError::new_err(format!(
            "{} weights for {n_features} features",
            weights.len()
        )));
    }
    let scores = py.detach(|| linear::score(values, n_features, weights, offset));
    Ok(scores.into_pyarray(py))
}

/// Fits a semi-supervised linear SVM on the `fit_rows` of `x` (float32 `[rows, features]`,
/// usually quantile-transformed) with labels `y` (float32, 1 decoy, 0 target), as in Percolator.
///
/// The fit starts from the single feature and sign with the most targets up to `train_qval`.
/// Each of the `iterations` then fits an L2-regularised squared-hinge SVM (penalty `c` per row)
/// on the targets up to `train_qval` of the previous score (`fallback_qval` if fewer than
/// `min_positives` pass) against all decoys. Returns the float64 weights and the offset of the
/// decoy score `x @ weights + offset` (a higher score is more decoy-like). Raises `ValueError` if
/// the fit rows have no targets or no decoys.
#[pyfunction]
#[pyo3(signature = (
    x,
    y,
    fit_rows,
    iterations = 3,
    train_qval = 0.01,
    fallback_qval = 0.05,
    min_positives = 10,
    c = 1.0,
))]
#[allow(clippy::too_many_arguments)]
pub fn fdr_svm_fit<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f32>,
    y: PyReadonlyArray1<'py, f32>,
    fit_rows: PyReadonlyArray1<'py, i64>,
    iterations: usize,
    train_qval: f64,
    fallback_qval: f64,
    min_positives: usize,
    c: f64,
) -> PyResult<(Bound<'py, PyArray1<f64>>, f64)> {
    let (values, n_rows, n_features) = matrix(&x, "x")?;
    let labels = y.as_slice()?;
    if labels.len() != n_rows {
        return Err(PyValueError::new_err(format!(
            "x has {n_rows} rows, y has {} labels",
            labels.len()
        )));
    }
    let rows: Vec<usize> = fit_rows
        .as_slice()?
        .iter()
        .map(|&r| {
            usize::try_from(r).map_err(|_| PyValueError::new_err("fit_rows must not be negative"))
        })
        .collect::<PyResult<_>>()?;
    let config = svm::SvmConfig {
        iterations,
        train_qval,
        fallback_qval,
        min_positives,
        c,
    };
    let (weights, offset) = py
        .detach(|| svm::fit(values, n_features, labels, &rows, &config))
        .map_err(PyValueError::new_err)?;
    Ok((weights.into_pyarray(py), offset))
}

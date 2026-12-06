//! Semi-supervised linear support vector machine for target-decoy FDR, as in Percolator.
//!
//! The model starts from the single feature (with the sign) that gives the most targets at a
//! strict row-level q-value. Each iteration then fits an L2-regularised squared-hinge SVM on the
//! targets that are confident with the previous score against all decoys. Unlike a linear
//! discriminant, the hinge loss depends only on the rows near the decision boundary, which is
//! where a strict q-value cut is decided.

use rayon::prelude::*;

use super::linear::{confident_targets, score_rows, solve_spd};

const CHUNK_ROWS: usize = 4096;
const MAX_NEWTON_STEPS: usize = 50;
/// Newton steps stop when the gradient norm falls below this share of its start value.
const NEWTON_TOLERANCE: f64 = 1e-4;
const MAX_LINE_SEARCH_STEPS: usize = 20;

pub(crate) struct SvmConfig {
    /// Number of SVM fits after the single-feature start.
    pub iterations: usize,
    /// Targets up to this row-level q-value of the previous score are the positive class.
    pub train_qval: f64,
    /// Used instead of `train_qval` when fewer than `min_positives` targets pass it.
    pub fallback_qval: f64,
    /// Below this number of confident targets, the previous score is kept.
    pub min_positives: usize,
    /// Penalty of the squared hinge loss per row; the weights have an L2 penalty of 1/2.
    pub c: f64,
}

/// Number of targets among `rows` up to `max_qval` of `score`.
fn n_confident(score: &[f32], y: &[f32], rows: &[usize], max_qval: f64) -> usize {
    confident_targets(score, y, rows, max_qval)
        .iter()
        .filter(|&&c| c)
        .count()
}

/// The feature and sign whose decoy score `sign * x[:, j]` gives the most targets at
/// `train_qval`, then at `fallback_qval` on ties.
fn best_single_feature(
    x: &[f32],
    d: usize,
    y: &[f32],
    rows: &[usize],
    config: &SvmConfig,
) -> (usize, f64) {
    let n = x.len() / d;
    let candidates: Vec<(usize, f64)> = (0..d).flat_map(|j| [(j, 1.0), (j, -1.0)]).collect();
    let results: Vec<((usize, usize), (usize, f64))> = candidates
        .par_iter()
        .map(|&(j, sign)| {
            let mut score = vec![0.0f32; n];
            for &r in rows {
                score[r] = (sign as f32) * x[r * d + j];
            }
            let strict = n_confident(&score, y, rows, config.train_qval);
            let loose = n_confident(&score, y, rows, config.fallback_qval);
            ((strict, loose), (j, sign))
        })
        .collect();
    // most targets first; on equal counts the lower feature index and the positive sign
    results
        .into_iter()
        .max_by(|a, b| {
            a.0.cmp(&b.0)
                .then((b.1 .0, b.1 .1 < 0.0).cmp(&(a.1 .0, a.1 .1 < 0.0)))
        })
        .map(|(_, f)| f)
        .unwrap_or((0, 1.0))
}

/// Value, gradient and generalised Hessian (upper triangle filled) of the squared-hinge SVM
/// objective. Rows carry an extra bias feature of 1; `sign` is +1 for a decoy, -1 for a target.
fn objective(
    x: &[f32],
    d: usize,
    rows: &[usize],
    sign: &[f64],
    w: &[f64],
    c: f64,
    with_derivatives: bool,
) -> (f64, Vec<f64>, Vec<f64>) {
    let p = d + 1;
    let zero = || {
        (
            0.0f64,
            vec![0.0f64; if with_derivatives { p } else { 0 }],
            vec![0.0f64; if with_derivatives { p * p } else { 0 }],
        )
    };
    let (loss, mut grad, mut hess) = rows
        .par_chunks(CHUNK_ROWS)
        .zip(sign.par_chunks(CHUNK_ROWS))
        .fold(zero, |(mut loss, mut grad, mut hess), (rs, ss)| {
            let mut z = vec![0.0f64; p];
            for (&r, &s) in rs.iter().zip(ss) {
                for k in 0..d {
                    z[k] = x[r * d + k] as f64;
                }
                z[d] = 1.0;
                let f: f64 = z.iter().zip(w).map(|(a, b)| a * b).sum();
                let margin = 1.0 - s * f;
                if margin > 0.0 {
                    loss += margin * margin;
                    if with_derivatives {
                        let g = f - s; // d/df of (1 - s f)^2 / 2 with s^2 = 1
                        for k in 0..p {
                            grad[k] += g * z[k];
                            let zk = z[k];
                            for l in k..p {
                                hess[k * p + l] += zk * z[l];
                            }
                        }
                    }
                }
            }
            (loss, grad, hess)
        })
        .reduce(zero, |(l1, mut g1, mut h1), (l2, g2, h2)| {
            for (a, b) in g1.iter_mut().zip(&g2) {
                *a += b;
            }
            for (a, b) in h1.iter_mut().zip(&h2) {
                *a += b;
            }
            (l1 + l2, g1, h1)
        });
    let value = 0.5 * w.iter().map(|v| v * v).sum::<f64>() + c * loss;
    if with_derivatives {
        for k in 0..p {
            grad[k] = w[k] + 2.0 * c * grad[k];
            for l in k..p {
                hess[k * p + l] *= 2.0 * c;
                hess[l * p + k] = hess[k * p + l];
            }
            hess[k * p + k] += 1.0;
        }
    }
    (value, grad, hess)
}

/// Fits the squared-hinge SVM on `rows` by Newton steps with a backtracking line search.
/// Returns the weights of the `d` features and of the bias.
fn fit_svm(
    x: &[f32],
    d: usize,
    rows: &[usize],
    sign: &[f64],
    c: f64,
    start: Vec<f64>,
) -> Result<Vec<f64>, String> {
    let p = d + 1;
    let mut w = start;
    let (mut value, mut grad, mut hess) = objective(x, d, rows, sign, &w, c, true);
    let grad_norm_0 = grad.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-12);
    for _ in 0..MAX_NEWTON_STEPS {
        let grad_norm = grad.iter().map(|v| v * v).sum::<f64>().sqrt();
        if grad_norm <= NEWTON_TOLERANCE * grad_norm_0 {
            break;
        }
        let step = solve_spd(hess.clone(), grad.iter().map(|v| -v).collect(), p)?;
        let slope: f64 = grad.iter().zip(&step).map(|(a, b)| a * b).sum();
        let mut t = 1.0;
        let mut accepted = false;
        for _ in 0..MAX_LINE_SEARCH_STEPS {
            let trial: Vec<f64> = w.iter().zip(&step).map(|(a, b)| a + t * b).collect();
            let (trial_value, _, _) = objective(x, d, rows, sign, &trial, c, false);
            if trial_value <= value + 0.01 * t * slope {
                w = trial;
                accepted = true;
                break;
            }
            t *= 0.5;
        }
        if !accepted {
            break;
        }
        (value, grad, hess) = objective(x, d, rows, sign, &w, c, true);
    }
    Ok(w)
}

/// Fits the semi-supervised SVM on the `rows` of `x` (float32, `n x d`) with labels `y` (1 decoy,
/// 0 target). Returns the weights and the offset of the decoy score (higher is more decoy-like).
pub(crate) fn fit(
    x: &[f32],
    d: usize,
    y: &[f32],
    rows: &[usize],
    config: &SvmConfig,
) -> Result<(Vec<f64>, f64), String> {
    let n = x.len() / d.max(1);
    if d == 0 || x.len() != n * d || y.len() != n {
        return Err("linear SVM: x must be n x d and y must have n labels".into());
    }
    if rows.iter().any(|&r| r >= n) {
        return Err("linear SVM: a fit row is out of range".into());
    }
    if !rows.iter().any(|&r| y[r] > 0.5) || !rows.iter().any(|&r| y[r] <= 0.5) {
        return Err("linear SVM: the fit rows need targets and decoys".into());
    }
    let (feature, feature_sign) = best_single_feature(x, d, y, rows, config);
    let mut weights = vec![0.0f64; d];
    weights[feature] = feature_sign;
    let mut offset = 0.0f64;
    let mut start = vec![0.0f64; d + 1];

    for _ in 0..config.iterations {
        let fit_score = score_rows(x, d, rows, &weights, offset);
        let mut confident = confident_targets(&fit_score, y, rows, config.train_qval);
        if confident.iter().filter(|&&c| c).count() < config.min_positives {
            confident = confident_targets(&fit_score, y, rows, config.fallback_qval);
            if confident.iter().filter(|&&c| c).count() < config.min_positives {
                break;
            }
        }
        let (train_rows, train_sign): (Vec<usize>, Vec<f64>) = rows
            .iter()
            .zip(&confident)
            .filter(|(&r, &c)| c || y[r] > 0.5)
            .map(|(&r, &c)| (r, if c { -1.0 } else { 1.0 }))
            .unzip();
        let w = fit_svm(x, d, &train_rows, &train_sign, config.c, start)?;
        weights = w[..d].to_vec();
        offset = w[d];
        start = w;
    }
    Ok((weights, offset))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    /// Targets: `n_true` shifted in the first two features, the rest like decoys.
    fn data(
        n_true: usize,
        n_false: usize,
        n_decoys: usize,
        d: usize,
        seed: u64,
    ) -> (Vec<f32>, Vec<f32>, Vec<bool>) {
        let mut rng = StdRng::seed_from_u64(seed);
        let n = n_true + n_false + n_decoys;
        let mut x = vec![0.0f32; n * d];
        let mut y = vec![0.0f32; n];
        let mut is_true = vec![false; n];
        for i in 0..n {
            for k in 0..d {
                let u: f32 = rng.random::<f32>().max(1e-7);
                let v: f32 = rng.random::<f32>();
                x[i * d + k] = (-2.0 * u.ln()).sqrt() * (2.0 * std::f32::consts::PI * v).cos();
            }
            if i < n_true {
                is_true[i] = true;
                x[i * d] -= 4.0;
                x[i * d + 1] -= 3.0;
            } else if i >= n_true + n_false {
                y[i] = 1.0;
            }
        }
        (x, y, is_true)
    }

    fn config() -> SvmConfig {
        SvmConfig {
            iterations: 3,
            train_qval: 0.01,
            fallback_qval: 0.05,
            min_positives: 10,
            c: 1.0,
        }
    }

    #[test]
    fn test_fit_finds_true_targets_when_they_are_rare() {
        // given: 0.5% of the targets are true, as in a calibration round
        let d = 6;
        let (x, y, is_true) = data(500, 99_500, 100_000, d, 1);
        let rows: Vec<usize> = (0..y.len()).collect();

        // when
        let (w, b) = fit(&x, d, &y, &rows, &config()).unwrap();

        // then: the most target-like rows are true targets, and the weights use both shifted features
        let s = super::super::linear::score(&x, d, &w, b);
        let mut order: Vec<usize> = (0..y.len()).collect();
        order.sort_by(|&a, &c| s[a].total_cmp(&s[c]));
        let top_true = order[..400].iter().filter(|&&i| is_true[i]).count();
        assert!(
            top_true >= 380,
            "{top_true} of the top 400 are true targets"
        );
        assert!(w[0] > 0.0 && w[1] > 0.0, "weights {w:?}");
    }

    #[test]
    fn test_best_single_feature_picks_the_signed_feature() {
        // given: only the first two features carry signal, lower values are target-like
        let d = 4;
        let (x, y, _) = data(2_000, 8_000, 10_000, d, 2);
        let rows: Vec<usize> = (0..y.len()).collect();

        // when
        let (j, sign) = best_single_feature(&x, d, &y, &rows, &config());

        // then: a decoy score of +x[:, 0] (target-like values are low)
        assert_eq!((j, sign), (0, 1.0));
    }

    #[test]
    fn test_svm_gradient_vanishes_at_the_solution() {
        // given
        let d = 3;
        let (x, y, _) = data(1_000, 0, 1_000, d, 3);
        let rows: Vec<usize> = (0..y.len()).collect();
        let sign: Vec<f64> = rows
            .iter()
            .map(|&r| if y[r] > 0.5 { 1.0 } else { -1.0 })
            .collect();

        // when
        let w = fit_svm(&x, d, &rows, &sign, 1.0, vec![0.0; d + 1]).unwrap();

        // then: the gradient norm falls to the Newton tolerance of its start value
        let norm = |w: &[f64]| {
            let (_, grad, _) = objective(&x, d, &rows, &sign, w, 1.0, true);
            grad.iter().map(|v| v * v).sum::<f64>().sqrt()
        };
        let (start, end) = (norm(&vec![0.0; d + 1]), norm(&w));
        assert!(
            end <= NEWTON_TOLERANCE * start,
            "gradient norm {end} of {start} at the start"
        );
    }

    #[test]
    fn test_fit_rejects_a_missing_class() {
        let d = 2;
        let x = vec![0.0f32; 10 * d];
        let y = vec![0.0f32; 10];
        let rows: Vec<usize> = (0..10).collect();
        assert!(fit(&x, d, &y, &rows, &config()).is_err());
    }
}

//! Semi-supervised linear discriminant that scores target and decoy rows.
//!
//! The discriminant separates decoys (label 1) from targets (label 0). Most targets are false,
//! so the discriminant is fit again on the decoys and only the targets that are confident with
//! the previous fit, as in Percolator. The class statistics need one pass over the rows, so the
//! fit uses all given rows. The features are standardized with the mean and the standard
//! deviation of the fit rows before the ridge term is added, so the result is the same as for a
//! fit on standardized features.

use rayon::prelude::*;

/// Rows per rayon task of the statistics pass and the scoring pass.
const CHUNK_ROWS: usize = 4096;

/// Settings of [`fit`].
pub(crate) struct LinearConfig {
    /// Number of refits on the decoys and the confident targets.
    pub iterations: usize,
    /// A refit uses the targets up to this row-level q-value of the previous fit.
    pub confident_qval: f64,
    /// A refit needs at least this number of confident targets.
    pub min_confident_targets: usize,
    /// Ridge term added to the summed class covariances of the standardized features.
    pub ridge: f64,
}

/// Sum and sum of outer products of the rows of one class.
#[derive(Clone)]
struct ClassStats {
    n: f64,
    sum: Vec<f64>,
    /// Upper triangle in row-major order of the full `d x d` matrix (lower triangle unused).
    cross: Vec<f64>,
}

impl ClassStats {
    fn new(d: usize) -> Self {
        Self {
            n: 0.0,
            sum: vec![0.0; d],
            cross: vec![0.0; d * d],
        }
    }

    fn add_row(&mut self, row: &[f32]) {
        let d = row.len();
        self.n += 1.0;
        for i in 0..d {
            let xi = row[i] as f64;
            self.sum[i] += xi;
            let cross_row = &mut self.cross[i * d..(i + 1) * d];
            for j in i..d {
                cross_row[j] += xi * row[j] as f64;
            }
        }
    }

    fn merge(mut self, other: &Self) -> Self {
        self.n += other.n;
        self.sum
            .iter_mut()
            .zip(&other.sum)
            .for_each(|(a, b)| *a += b);
        self.cross
            .iter_mut()
            .zip(&other.cross)
            .for_each(|(a, b)| *a += b);
        self
    }
}

/// Class statistics of the `rows` of `x` (decoys, targets), in parallel.
fn class_stats(x: &[f32], d: usize, y: &[f32], rows: &[usize]) -> (ClassStats, ClassStats) {
    rows.par_chunks(CHUNK_ROWS)
        .fold(
            || (ClassStats::new(d), ClassStats::new(d)),
            |(mut decoys, mut targets), chunk| {
                for &r in chunk {
                    let row = &x[r * d..(r + 1) * d];
                    if y[r] > 0.5 {
                        decoys.add_row(row);
                    } else {
                        targets.add_row(row);
                    }
                }
                (decoys, targets)
            },
        )
        .reduce(
            || (ClassStats::new(d), ClassStats::new(d)),
            |(d1, t1), (d2, t2)| (d1.merge(&d2), t1.merge(&t2)),
        )
}

/// Solves `a x = b` for a symmetric positive definite `a` (`d x d`, row-major) by Cholesky.
pub(crate) fn solve_spd(mut a: Vec<f64>, mut b: Vec<f64>, d: usize) -> Result<Vec<f64>, String> {
    for j in 0..d {
        let mut diag = a[j * d + j];
        for k in 0..j {
            diag -= a[j * d + k] * a[j * d + k];
        }
        if diag <= 0.0 || !diag.is_finite() {
            return Err(
                "linear discriminant: the class covariance is not positive definite".into(),
            );
        }
        let diag = diag.sqrt();
        a[j * d + j] = diag;
        for i in j + 1..d {
            let mut v = a[i * d + j];
            for k in 0..j {
                v -= a[i * d + k] * a[j * d + k];
            }
            a[i * d + j] = v / diag;
        }
    }
    // forward substitution L z = b, then back substitution L^T x = z
    for i in 0..d {
        for k in 0..i {
            b[i] -= a[i * d + k] * b[k];
        }
        b[i] /= a[i * d + i];
    }
    for i in (0..d).rev() {
        for k in i + 1..d {
            b[i] -= a[k * d + i] * b[k];
        }
        b[i] /= a[i * d + i];
    }
    Ok(b)
}

/// Weights and offset of the discriminant from the class statistics. A higher score is more
/// decoy-like.
fn discriminant(
    decoys: &ClassStats,
    targets: &ClassStats,
    d: usize,
    ridge: f64,
) -> Result<(Vec<f64>, f64), String> {
    if decoys.n < 2.0 || targets.n < 2.0 {
        return Err("linear discriminant: each class needs at least two rows".into());
    }
    let n = decoys.n + targets.n;
    let mean: Vec<f64> = (0..d)
        .map(|i| (decoys.sum[i] + targets.sum[i]) / n)
        .collect();
    // population standard deviation of all fit rows, as numpy's std
    let std: Vec<f64> = (0..d)
        .map(|i| {
            let second = (decoys.cross[i * d + i] + targets.cross[i * d + i]) / n;
            (second - mean[i] * mean[i]).max(0.0).sqrt() + 1e-6
        })
        .collect();

    // covariance of each class with the n - 1 denominator (numpy's cov), on the standardized scale
    let class_cov = |c: &ClassStats, i: usize, j: usize| {
        let (lo, hi) = if i <= j { (i, j) } else { (j, i) };
        (c.cross[lo * d + hi] - c.sum[i] * c.sum[j] / c.n) / (c.n - 1.0) / (std[i] * std[j])
    };
    let mut a = vec![0.0; d * d];
    for i in 0..d {
        for j in 0..d {
            a[i * d + j] = class_cov(decoys, i, j) + class_cov(targets, i, j);
        }
        a[i * d + i] += ridge;
    }
    let b: Vec<f64> = (0..d)
        .map(|i| (decoys.sum[i] / decoys.n - targets.sum[i] / targets.n) / std[i])
        .collect();
    let w_std = solve_spd(a, b, d)?;
    let weights: Vec<f64> = (0..d).map(|i| w_std[i] / std[i]).collect();
    let offset = -(0..d).map(|i| mean[i] * weights[i]).sum::<f64>();
    Ok((weights, offset))
}

/// Score of every row of `x` (float32, `n x d`): `x @ weights + offset`, in parallel.
pub(crate) fn score(x: &[f32], d: usize, weights: &[f64], offset: f64) -> Vec<f32> {
    let w: Vec<f32> = weights.iter().map(|&v| v as f32).collect();
    let mut out = vec![0.0f32; x.len() / d.max(1)];
    out.par_chunks_mut(CHUNK_ROWS)
        .zip(x.par_chunks(CHUNK_ROWS * d))
        .for_each(|(out_chunk, x_chunk)| {
            for (o, row) in out_chunk.iter_mut().zip(x_chunk.chunks_exact(d)) {
                *o = row.iter().zip(&w).map(|(a, b)| a * b).sum::<f32>() + offset as f32;
            }
        });
    out
}

/// Whether each of `rows` is a target up to `max_qval`, with rows ranked by ascending score and
/// decoys before targets on tied scores.
pub(crate) fn confident_targets(
    score: &[f32],
    y: &[f32],
    rows: &[usize],
    max_qval: f64,
) -> Vec<bool> {
    let mut order: Vec<usize> = (0..rows.len()).collect();
    order.par_sort_unstable_by(|&a, &b| {
        let (ra, rb) = (rows[a], rows[b]);
        score[ra]
            .total_cmp(&score[rb])
            .then(y[rb].total_cmp(&y[ra]))
            .then(a.cmp(&b))
    });
    let mut fdr = vec![0.0f64; order.len()];
    let (mut n_decoys, mut n_targets) = (0.0f64, 0.0f64);
    for (k, &o) in order.iter().enumerate() {
        if y[rows[o]] > 0.5 {
            n_decoys += 1.0;
        } else {
            n_targets += 1.0;
        }
        fdr[k] = n_decoys / n_targets.max(1.0);
    }
    // q-value: the lowest FDR at this rank or below
    let mut q_min = f64::INFINITY;
    let mut confident = vec![false; rows.len()];
    for k in (0..order.len()).rev() {
        q_min = q_min.min(fdr[k]);
        let o = order[k];
        confident[o] = y[rows[o]] <= 0.5 && q_min <= max_qval;
    }
    confident
}

/// Fits the semi-supervised discriminant on the `rows` of `x` (float32, `n x d`) with labels `y`
/// (1 decoy, 0 target). Returns the weights and the offset of the decoy score.
pub(crate) fn fit(
    x: &[f32],
    d: usize,
    y: &[f32],
    rows: &[usize],
    config: &LinearConfig,
) -> Result<(Vec<f64>, f64), String> {
    let n = x.len() / d.max(1);
    if d == 0 || x.len() != n * d || y.len() != n {
        return Err("linear discriminant: x must be n x d and y must have n labels".into());
    }
    if rows.iter().any(|&r| r >= n) {
        return Err("linear discriminant: a fit row is out of range".into());
    }
    let (decoys, targets) = class_stats(x, d, y, rows);
    let (mut weights, mut offset) = discriminant(&decoys, &targets, d, config.ridge)?;

    for _ in 0..config.iterations {
        let fit_score = score_rows(x, d, rows, &weights, offset);
        let confident = confident_targets(&fit_score, y, rows, config.confident_qval);
        let n_confident = confident.iter().filter(|&&c| c).count();
        if n_confident < config.min_confident_targets {
            break;
        }
        let selected: Vec<usize> = rows
            .iter()
            .zip(&confident)
            .filter(|(&r, &c)| c || y[r] > 0.5)
            .map(|(&r, _)| r)
            .collect();
        let (decoys, targets) = class_stats(x, d, y, &selected);
        (weights, offset) = discriminant(&decoys, &targets, d, config.ridge)?;
    }
    Ok((weights, offset))
}

/// Score of all `n` rows, written at the row index (only the `rows` are computed).
pub(crate) fn score_rows(
    x: &[f32],
    d: usize,
    rows: &[usize],
    weights: &[f64],
    offset: f64,
) -> Vec<f32> {
    let n = x.len() / d;
    let mut out = vec![0.0f32; n];
    let w: Vec<f32> = weights.iter().map(|&v| v as f32).collect();
    let values: Vec<(usize, f32)> = rows
        .par_iter()
        .map(|&r| {
            let row = &x[r * d..(r + 1) * d];
            (
                r,
                row.iter().zip(&w).map(|(a, b)| a * b).sum::<f32>() + offset as f32,
            )
        })
        .collect();
    for (r, v) in values {
        out[r] = v;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    /// Targets: 20 % true (shifted in the first two features), the rest like the decoys.
    fn data(
        n_targets: usize,
        n_decoys: usize,
        d: usize,
        seed: u64,
    ) -> (Vec<f32>, Vec<f32>, Vec<bool>) {
        let mut rng = StdRng::seed_from_u64(seed);
        let n = n_targets + n_decoys;
        let mut x: Vec<f32> = (0..n * d)
            .map(|_| {
                // sum of uniforms: roughly normal
                (0..6).map(|_| rng.random_range(-1.0f32..1.0)).sum::<f32>() / 1.4
            })
            .collect();
        let mut is_true = vec![false; n];
        for r in 0..n_targets / 5 {
            is_true[r] = true;
            x[r * d] -= 3.0;
            x[r * d + 1] -= 2.0;
        }
        let y = (0..n)
            .map(|r| if r < n_targets { 0.0 } else { 1.0 })
            .collect();
        (x, y, is_true)
    }

    fn config(iterations: usize) -> LinearConfig {
        LinearConfig {
            iterations,
            confident_qval: 0.05,
            min_confident_targets: 50,
            ridge: 1e-3,
        }
    }

    #[test]
    fn test_discriminant_matches_two_pass_lda() {
        // Given data with a known direction
        let d = 3;
        let (x, y, _) = data(2000, 2000, d, 1);
        let rows: Vec<usize> = (0..y.len()).collect();

        // When fitting without refits
        let (w, b) = fit(&x, d, &y, &rows, &config(0)).unwrap();

        // Then the weights match a direct two-pass computation on standardized features
        let n = y.len() as f64;
        let xr = &x;
        let col = |j: usize| (0..y.len()).map(move |r| xr[r * d + j] as f64);
        let mean: Vec<f64> = (0..d).map(|j| col(j).sum::<f64>() / n).collect();
        let std: Vec<f64> = (0..d)
            .map(|j| (col(j).map(|v| (v - mean[j]).powi(2)).sum::<f64>() / n).sqrt() + 1e-6)
            .collect();
        let z = |r: usize, j: usize| (x[r * d + j] as f64 - mean[j]) / std[j];
        let class_mean = |c: f32, j: usize| {
            let rs: Vec<usize> = (0..y.len()).filter(|&r| y[r] == c).collect();
            rs.iter().map(|&r| z(r, j)).sum::<f64>() / rs.len() as f64
        };
        let class_cov = |c: f32, i: usize, j: usize| {
            let rs: Vec<usize> = (0..y.len()).filter(|&r| y[r] == c).collect();
            let (mi, mj) = (class_mean(c, i), class_mean(c, j));
            rs.iter()
                .map(|&r| (z(r, i) - mi) * (z(r, j) - mj))
                .sum::<f64>()
                / (rs.len() as f64 - 1.0)
        };
        let mut a = vec![0.0; d * d];
        for i in 0..d {
            for j in 0..d {
                a[i * d + j] =
                    class_cov(1.0, i, j) + class_cov(0.0, i, j) + if i == j { 1e-3 } else { 0.0 };
            }
        }
        let rhs: Vec<f64> = (0..d)
            .map(|j| class_mean(1.0, j) - class_mean(0.0, j))
            .collect();
        let w_std = solve_spd(a, rhs, d).unwrap();
        for j in 0..d {
            assert!(
                (w[j] - w_std[j] / std[j]).abs() < 1e-6 * w[j].abs().max(1.0),
                "weight {j}"
            );
        }
        let expected_b = -(0..d).map(|j| mean[j] * w_std[j] / std[j]).sum::<f64>();
        assert!((b - expected_b).abs() < 1e-6);
    }

    #[test]
    fn test_fit_ranks_true_targets_first() {
        // Given data where 20 % of the targets are true
        let d = 5;
        let (x, y, is_true) = data(20_000, 20_000, d, 2);
        let rows: Vec<usize> = (0..y.len()).collect();

        // When fitting with refits and scoring all rows
        let (w, b) = fit(&x, d, &y, &rows, &config(2)).unwrap();
        let s = score(&x, d, &w, b);

        // Then the lowest scores are mostly true targets
        let n_true = is_true.iter().filter(|&&t| t).count();
        let mut order: Vec<usize> = (0..s.len()).collect();
        order.sort_by(|&a, &b| s[a].total_cmp(&s[b]));
        let hits = order[..n_true].iter().filter(|&&r| is_true[r]).count();
        assert!(hits as f64 / n_true as f64 > 0.85);
    }

    #[test]
    fn test_score_matches_dot_product() {
        // Given
        let (x, d) = (vec![1.0f32, 2.0, 3.0, -1.0, 0.5, 2.0], 3);

        // When
        let s = score(&x, d, &[0.5, -1.0, 2.0], 0.25);

        // Then
        assert_eq!(s, vec![0.5 - 2.0 + 6.0 + 0.25, -0.5 - 0.5 + 4.0 + 0.25]);
    }

    #[test]
    fn test_fit_rejects_a_missing_class() {
        // Given only targets
        let (x, d) = (vec![0.0f32; 20], 2);
        let y = vec![0.0f32; 10];
        let rows: Vec<usize> = (0..10).collect();

        // When / Then
        assert!(fit(&x, d, &y, &rows, &config(0)).is_err());
    }
}

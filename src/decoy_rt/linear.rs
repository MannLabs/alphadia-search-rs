//! A linear RT model per length range.
//!
//! Features: the number of each amino acid, of oxidations and of N-terminal acetylations, the amino acids at the
//! first and the last three positions, and a constant.

use super::{Peptide, AMINO_ACIDS, NO_RESIDUE, RESIDUE_CODES};
use rayon::prelude::*;

/// The first length of each length range but the first.
const LENGTH_EDGES: [usize; 6] = [9, 11, 13, 16, 20, 25];
const NUM_LENGTH_RANGES: usize = LENGTH_EDGES.len() + 1;
const END_POSITIONS: usize = 3;

const OXIDATIONS: usize = AMINO_ACIDS.len();
const ACETYLATIONS: usize = OXIDATIONS + 1;
const ENDS: usize = ACETYLATIONS + 1;
const CONSTANT: usize = ENDS + 2 * END_POSITIONS * AMINO_ACIDS.len();
const NUM_FEATURES: usize = CONSTANT + 1;

/// A length range with fewer peptides is not fit, because the model has `NUM_FEATURES` weights.
pub const MIN_PEPTIDES: usize = 500;
/// The sums of a chunk are added in the order of the chunks, so the size must not depend on the number of threads.
const FIT_CHUNK_ROWS: usize = 1 << 16;
/// Relative to the mean of the diagonal. The features of an end position sum to the constant.
const RIDGE: f64 = 1e-7;

pub struct LinearRt {
    /// The weights of each length range, 0 if it is not fit.
    weights: Vec<[f64; NUM_FEATURES]>,
}

/// Calls `add` with each feature of `peptide` that is not 0, and its value. A feature can come more than once.
fn for_each_feature(peptide: &Peptide, mut add: impl FnMut(usize, f64)) {
    let sequence = peptide.sequence;
    let code = |i: usize| {
        let code = RESIDUE_CODES[sequence[i] as usize];
        (code != NO_RESIDUE).then_some(code as usize)
    };
    (0..sequence.len())
        .filter_map(code)
        .for_each(|c| add(c, 1.0));
    add(OXIDATIONS, f64::from(peptide.num_oxidations));
    add(ACETYLATIONS, f64::from(peptide.num_acetylations));
    let n = sequence.len();
    for i in 0..END_POSITIONS.min(n) {
        for (end, position) in [(i, i), (END_POSITIONS + i, n - 1 - i)] {
            if let Some(c) = code(position) {
                add(ENDS + end * AMINO_ACIDS.len() + c, 1.0);
            }
        }
    }
    add(CONSTANT, 1.0);
}

fn length_range(length: usize) -> usize {
    LENGTH_EDGES.iter().filter(|&&edge| length >= edge).count()
}

/// The sums of the normal equations of one length range.
#[derive(Clone)]
struct NormalEquations {
    num_peptides: usize,
    xx: Vec<f64>,
    xy: Vec<f64>,
}

impl NormalEquations {
    fn new() -> Self {
        Self {
            num_peptides: 0,
            xx: vec![0.0; NUM_FEATURES * NUM_FEATURES],
            xy: vec![0.0; NUM_FEATURES],
        }
    }

    fn add_peptide(&mut self, features: &[(usize, f64)], y: f64) {
        self.num_peptides += 1;
        for &(i, a) in features {
            for &(j, b) in features {
                self.xx[i * NUM_FEATURES + j] += a * b;
            }
            self.xy[i] += a * y;
        }
    }

    fn add(&mut self, other: &Self) {
        self.num_peptides += other.num_peptides;
        self.xx.iter_mut().zip(&other.xx).for_each(|(a, b)| *a += b);
        self.xy.iter_mut().zip(&other.xy).for_each(|(a, b)| *a += b);
    }

    fn solve(mut self) -> Option<[f64; NUM_FEATURES]> {
        if self.num_peptides < MIN_PEPTIDES {
            return None;
        }
        let diagonal = |i: usize| i * NUM_FEATURES + i;
        let trace: f64 = (0..NUM_FEATURES).map(|i| self.xx[diagonal(i)]).sum();
        let ridge = RIDGE * trace / NUM_FEATURES as f64;
        (0..NUM_FEATURES).for_each(|i| self.xx[diagonal(i)] += ridge);
        solve_cholesky(&mut self.xx, &mut self.xy)?;
        self.xy.try_into().ok()
    }
}

/// Solves `a x = b` for a symmetric positive definite `a`. `a` is overwritten, and `b` becomes `x`.
/// Returns `None` if `a` is not positive definite.
fn solve_cholesky(a: &mut [f64], b: &mut [f64]) -> Option<()> {
    let n = b.len();
    for j in 0..n {
        for i in j..n {
            let sum: f64 = (0..j).map(|k| a[i * n + k] * a[j * n + k]).sum();
            let rest = a[i * n + j] - sum;
            if i > j {
                a[i * n + j] = rest / a[j * n + j];
            } else if rest > 0.0 {
                a[j * n + j] = rest.sqrt();
            } else {
                return None;
            }
        }
    }
    for i in 0..n {
        let sum: f64 = (0..i).map(|k| a[i * n + k] * b[k]).sum();
        b[i] = (b[i] - sum) / a[i * n + i];
    }
    for i in (0..n).rev() {
        let sum: f64 = (i + 1..n).map(|k| a[k * n + i] * b[k]).sum();
        b[i] = (b[i] - sum) / a[i * n + i];
    }
    Some(())
}

impl LinearRt {
    /// Least squares fit of `y`, the RT of each peptide on the logit scale.
    pub fn fit(peptides: &[Peptide], y: &[f64]) -> Self {
        let chunk_sums: Vec<Vec<NormalEquations>> = peptides
            .par_chunks(FIT_CHUNK_ROWS)
            .zip(y.par_chunks(FIT_CHUNK_ROWS))
            .map(|(peptides, y)| {
                let mut sums = vec![NormalEquations::new(); NUM_LENGTH_RANGES];
                let mut features = Vec::new();
                for (peptide, &y) in peptides.iter().zip(y) {
                    features.clear();
                    for_each_feature(peptide, |i, value| features.push((i, value)));
                    sums[length_range(peptide.sequence.len())].add_peptide(&features, y);
                }
                sums
            })
            .collect();
        let mut sums = vec![NormalEquations::new(); NUM_LENGTH_RANGES];
        for chunk in &chunk_sums {
            sums.iter_mut().zip(chunk).for_each(|(a, b)| a.add(b));
        }
        let weights = sums
            .into_iter()
            .map(|sums| sums.solve().unwrap_or([0.0; NUM_FEATURES]))
            .collect();
        Self { weights }
    }

    pub fn predict(&self, peptide: &Peptide) -> f64 {
        let weights = &self.weights[length_range(peptide.sequence.len())];
        let mut sum = 0.0;
        for_each_feature(peptide, |i, value| sum += weights[i] * value);
        sum
    }
}

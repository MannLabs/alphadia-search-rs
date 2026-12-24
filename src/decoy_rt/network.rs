//! The neural network for what the linear RT model misses.
//!
//! One embedding per position and amino acid, with the position counted from the N-terminus and from the
//! C-terminus, is summed over the sequence. A dense layer of the length, the modifications and the linear
//! prediction is added. Two hidden layers and the output follow, with ReLU after each layer but the last.
//!
//! It is trained on the mean squared error with AdamW and the one-cycle learning rate, with the defaults of
//! torch. The hidden layers and the output are a [`mlp::Network`].

use super::algorithm::{Peptide, NO_RESIDUE, RESIDUE_CODES};
use crate::mlp::{self, Adam, Loss, TrainWorkspace};
use crate::simd::{get_backend, SimdBackend};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;

/// Residues that the network sees from each end of the sequence.
const POSITIONS: usize = 36;
const NUM_SLOTS: usize = 2 * POSITIONS;
const NUM_CODES: usize = NO_RESIDUE as usize + 1;
const NUM_EMBEDDINGS: usize = NUM_SLOTS * NUM_CODES;
/// Length, oxidations, acetylations and linear prediction.
const NUM_DENSE: usize = 4;
/// Peptides that pass through the network together on one thread. The gradients of the units are added in their
/// order, so the size must not depend on the number of threads.
const UNIT_ROWS: usize = 64;

const ONE_CYCLE_WARMUP: f64 = 0.3;
const ONE_CYCLE_START_DIV: f64 = 25.0;
const ONE_CYCLE_FINAL_DIV: f64 = 1e4;
/// `beta_1` is low when the learning rate is high.
const ONE_CYCLE_BETA_1: (f64, f64) = (0.85, 0.95);

pub struct NetworkParameters {
    /// Fewer peptides do not train the network well enough to improve on the linear model.
    pub min_peptides: usize,
    /// Width of the embedding, and of both hidden layers.
    pub widths: (usize, usize),
    pub epochs: usize,
    pub batch_size: usize,
    /// Peak of the one-cycle learning rate
    pub max_learning_rate: f64,
    pub weight_decay: f32,
}

impl Default for NetworkParameters {
    fn default() -> Self {
        Self {
            min_peptides: 5_000,
            widths: (256, 128),
            epochs: 10,
            batch_size: 2048,
            max_learning_rate: 3e-3,
            weight_decay: 1e-5,
        }
    }
}

/// The input of the network for some peptides.
struct Inputs {
    /// `[rows x NUM_SLOTS]`, the code of the residue at each position
    codes: Vec<u8>,
    /// `[rows x NUM_DENSE]`
    dense: Vec<f32>,
}

impl Inputs {
    fn new(peptides: &[Peptide], linear: &[f64]) -> Self {
        let mut codes = vec![NO_RESIDUE; peptides.len() * NUM_SLOTS];
        let mut dense = vec![0.0; peptides.len() * NUM_DENSE];
        codes
            .par_chunks_mut(NUM_SLOTS)
            .zip(dense.par_chunks_mut(NUM_DENSE))
            .zip(peptides.par_iter().zip(linear))
            .with_min_len(UNIT_ROWS)
            .for_each(|((codes, dense), (peptide, &linear))| {
                let (from_start, from_end) = codes.split_at_mut(POSITIONS);
                let residues = || {
                    peptide
                        .sequence
                        .iter()
                        .map(|&aa| RESIDUE_CODES[aa as usize])
                };
                from_start
                    .iter_mut()
                    .zip(residues())
                    .for_each(|(c, r)| *c = r);
                from_end
                    .iter_mut()
                    .zip(residues().rev())
                    .for_each(|(c, r)| *c = r);
                dense.copy_from_slice(&[
                    peptide.sequence.len() as f32 / 20.0,
                    f32::from(peptide.num_oxidations),
                    f32::from(peptide.num_acetylations),
                    linear as f32 / 4.0,
                ]);
            });
        Self { codes, dense }
    }

    fn len(&self) -> usize {
        self.dense.len() / NUM_DENSE
    }

    fn codes(&self, row: u32) -> &[u8] {
        &self.codes[row as usize * NUM_SLOTS..][..NUM_SLOTS]
    }

    fn dense(&self, row: u32) -> &[f32] {
        &self.dense[row as usize * NUM_DENSE..][..NUM_DENSE]
    }
}

pub struct Network {
    /// Width of the embedding
    width: usize,
    /// The embeddings, the weights `[NUM_DENSE x width]` of the dense layer, and its bias
    input: Vec<f32>,
    /// The layers after the sum of the embeddings and the dense layer
    hidden: mlp::Network,
}

/// The buffers of one unit of rows.
struct Unit {
    /// The input of the hidden layers `[rows x width]`
    a0: Vec<f32>,
    hidden: TrainWorkspace,
    /// The gradients of the dense layer and of the hidden layers
    dense_grad: Vec<f32>,
    hidden_grad: Vec<f32>,
}

fn add(sum: &mut [f32], values: &[f32]) {
    sum.iter_mut().zip(values).for_each(|(s, v)| *s += v);
}

impl Network {
    /// The initial parameters are those of torch for the dense layers, and `N(0, 0.05)` for the embeddings.
    fn new((h0, h1): (usize, usize), rng: &mut StdRng) -> Self {
        let mut normal = || {
            // Box-Muller transform
            let (u1, u2): (f32, f32) = (rng.random_range(f32::EPSILON..1.0), rng.random());
            0.05 * (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
        };
        let mut input: Vec<f32> = (0..NUM_EMBEDDINGS * h0).map(|_| normal()).collect();
        let dims = [h0, h1, h1, 1];
        input.extend(mlp::Network::init_params(&[NUM_DENSE, h0], rng));
        Self {
            width: h0,
            input,
            hidden: mlp::Network::new(&dims, &mlp::Network::init_params(&dims, rng)),
        }
    }

    /// The input of the hidden layers for the rows `rows` of `x`: the sum of the embeddings and the dense layer.
    fn embed(&self, x: &Inputs, rows: &[u32], a0: &mut [f32]) {
        let h0 = self.width;
        let (embeddings, dense) = self.input.split_at(NUM_EMBEDDINGS * h0);
        let (weights, bias) = dense.split_at(NUM_DENSE * h0);
        for (&row, a0) in rows.iter().zip(a0.chunks_exact_mut(h0)) {
            a0.copy_from_slice(bias);
            for (&value, weights) in x.dense(row).iter().zip(weights.chunks_exact(h0)) {
                a0.iter_mut()
                    .zip(weights)
                    .for_each(|(a, w)| *a += value * w);
            }
            for (slot, &code) in x.codes(row).iter().enumerate() {
                let embedding = &embeddings[(slot * NUM_CODES + code as usize) * h0..][..h0];
                add(a0, embedding);
            }
            a0.iter_mut().for_each(|a| *a = a.max(0.0));
        }
    }

    /// The gradient of `loss_scale / 2 * sum((output - y)^2)` over the rows `rows`: for the dense layer and the
    /// hidden layers in `unit`, and for the sum of the embeddings of each row in `d0` `[rows x width]`.
    #[allow(clippy::too_many_arguments)]
    fn gradient(
        &self,
        kernels: &dyn SimdBackend,
        x: &Inputs,
        y: &[f32],
        rows: &[u32],
        loss_scale: f32,
        unit: &mut Unit,
        d0: &mut [f32],
    ) {
        let (m, h0) = (rows.len(), self.width);
        let a0 = &mut unit.a0[..m * h0];
        self.embed(x, rows, a0);
        let y: Vec<f32> = rows.iter().map(|&row| y[row as usize]).collect();
        let (loss, ws, grad) = (Loss::SquaredError, &mut unit.hidden, &mut unit.hidden_grad);
        grad.fill(0.0);
        self.hidden
            .train_chunk(kernels, loss, a0, &y, loss_scale, ws, grad, Some(d0));
        let dense: Vec<f32> = rows.iter().flat_map(|&row| x.dense(row)).copied().collect();
        unit.dense_grad.fill(0.0);
        let (wt, b) = unit.dense_grad.split_at_mut(NUM_DENSE * h0);
        kernels.mlp_dense_weight_grad(&dense, m, NUM_DENSE, d0, h0, wt, b);
    }

    fn unit(&self) -> Unit {
        Unit {
            a0: vec![0.0; UNIT_ROWS * self.width],
            hidden: TrainWorkspace::new(&self.hidden),
            dense_grad: vec![0.0; (NUM_DENSE + 1) * self.width],
            hidden_grad: vec![0.0; self.hidden.params().len()],
        }
    }

    /// Trains the network on the difference of `y` to the linear prediction `linear`.
    pub fn fit(
        peptides: &[Peptide],
        y: &[f64],
        linear: &[f64],
        parameters: &NetworkParameters,
        seed: u64,
    ) -> Self {
        let kernels = get_backend();
        let x = Inputs::new(peptides, linear);
        let y: Vec<f32> = y.iter().zip(linear).map(|(y, l)| (y - l) as f32).collect();
        let mut rng = StdRng::seed_from_u64(seed);
        let mut network = Self::new(parameters.widths, &mut rng);
        let h0 = network.width;

        let batch_size = parameters.batch_size.min(x.len());
        let num_steps = x.len() / batch_size * parameters.epochs;
        let loss_scale = 2.0 / batch_size as f32;
        let mut units: Vec<Unit> = (0..batch_size.div_ceil(UNIT_ROWS))
            .map(|_| network.unit())
            .collect();
        let mut d0 = vec![0.0; batch_size * h0];
        let mut input_grad = vec![0.0; network.input.len()];
        let mut hidden_grad = vec![0.0; network.hidden.params().len()];
        let mut input_adam = Adam::new(input_grad.len(), 0.0);
        let mut hidden_adam = Adam::new(hidden_grad.len(), 0.0);
        let mut order: Vec<u32> = (0..x.len() as u32).collect();
        let mut step = 0;
        for _ in 0..parameters.epochs {
            order.shuffle(&mut rng);
            for batch in order.chunks_exact(batch_size) {
                units
                    .par_iter_mut()
                    .zip(batch.par_chunks(UNIT_ROWS))
                    .zip(d0.par_chunks_mut(UNIT_ROWS * h0))
                    .for_each(|((unit, rows), d0)| {
                        network.gradient(kernels, &x, &y, rows, loss_scale, unit, d0);
                    });
                let (embedding_grad, dense_grad) = input_grad.split_at_mut(NUM_EMBEDDINGS * h0);
                embedding_gradient(&x, batch, &d0, h0, embedding_grad);
                dense_grad.fill(0.0);
                hidden_grad.fill(0.0);
                for unit in &units {
                    add(dense_grad, &unit.dense_grad);
                    add(&mut hidden_grad, &unit.hidden_grad);
                }
                let (rate, beta_1) = one_cycle(step, num_steps, parameters.max_learning_rate);
                // the weight decay of AdamW is not a part of the gradient
                let decay = 1.0 - rate * parameters.weight_decay;
                network.input.iter_mut().for_each(|p| *p *= decay);
                input_adam.step(rate, beta_1, &mut network.input, &input_grad);
                network.hidden.update(|params| {
                    params.iter_mut().for_each(|p| *p *= decay);
                    hidden_adam.step(rate, beta_1, params, &hidden_grad);
                });
                step += 1;
            }
        }
        network
    }

    pub fn predict(&self, peptides: &[Peptide], linear: &[f64]) -> Vec<f32> {
        let x = Inputs::new(peptides, linear);
        let rows: Vec<u32> = (0..x.len() as u32).collect();
        let mut a0 = vec![0.0; x.len() * self.width];
        self.embed(&x, &rows, &mut a0);
        let mut out = vec![0.0; x.len()];
        self.hidden.logits(get_backend(), &a0, &mut out);
        out
    }
}

/// The gradient of the embeddings. Each position has its own embeddings, so the positions are computed in parallel.
fn embedding_gradient(x: &Inputs, rows: &[u32], d0: &[f32], h0: usize, grad: &mut [f32]) {
    grad.par_chunks_mut(NUM_CODES * h0)
        .enumerate()
        .for_each(|(slot, grad)| {
            grad.fill(0.0);
            for (&row, d0) in rows.iter().zip(d0.chunks_exact(h0)) {
                let code = x.codes(row)[slot] as usize;
                let embedding = &mut grad[code * h0..][..h0];
                embedding.iter_mut().zip(d0).for_each(|(g, d)| *g += d);
            }
        });
}

/// The learning rate and `beta_1` of `torch.optim.lr_scheduler.OneCycleLR` at `step`.
fn one_cycle(step: usize, num_steps: usize, max_learning_rate: f64) -> (f32, f32) {
    let anneal = |start: f64, end: f64, share: f64| {
        end + (start - end) / 2.0 * ((std::f64::consts::PI * share).cos() + 1.0)
    };
    let initial = max_learning_rate / ONE_CYCLE_START_DIV;
    let last = initial / ONE_CYCLE_FINAL_DIV;
    let (low_beta, high_beta) = ONE_CYCLE_BETA_1;
    let warmup_end = (ONE_CYCLE_WARMUP * num_steps as f64 - 1.0).max(0.0);
    let end = (num_steps as f64 - 1.0).max(1.0);
    let step = step as f64;
    let (rate, beta) = if step < warmup_end {
        let share = step / warmup_end;
        (
            anneal(initial, max_learning_rate, share),
            anneal(high_beta, low_beta, share),
        )
    } else {
        let share = (step - warmup_end) / (end - warmup_end);
        (
            anneal(max_learning_rate, last, share),
            anneal(low_beta, high_beta, share),
        )
    };
    (rate as f32, beta as f32)
}

#[cfg(test)]
mod tests;

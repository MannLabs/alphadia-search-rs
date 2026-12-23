//! The neural network for what the linear RT model misses.
//!
//! One embedding per position and amino acid, with the position counted from the N-terminus and from the
//! C-terminus, is summed over the sequence. A dense layer of the length, the modifications and the linear
//! prediction is added. Two hidden layers and the output follow, with ReLU after each layer but the last.
//!
//! It is trained on the mean squared error with AdamW and the one-cycle learning rate, with the defaults of
//! torch. [`crate::mlp::Network`] is not used, because it has another loss and no embedding. The hidden layers use
//! the same kernels.

use super::linear::LinearRt;
use super::{Peptide, NO_RESIDUE, RESIDUE_CODES};
use crate::simd::SimdBackend;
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

const ADAM_BETA_2: f32 = 0.999;
const ADAM_EPS: f32 = 1e-8;
const ADAM_CHUNK: usize = 1 << 14;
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
    fn new(peptides: &[Peptide], linear: &LinearRt) -> Self {
        let mut codes = vec![NO_RESIDUE; peptides.len() * NUM_SLOTS];
        let mut dense = vec![0.0; peptides.len() * NUM_DENSE];
        codes
            .par_chunks_mut(NUM_SLOTS)
            .zip(dense.par_chunks_mut(NUM_DENSE))
            .zip(peptides)
            .with_min_len(UNIT_ROWS)
            .for_each(|((codes, dense), peptide)| {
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
                    linear.predict(peptide) as f32 / 4.0,
                ]);
            });
        Self { codes, dense }
    }

    fn len(&self) -> usize {
        self.dense.len() / NUM_DENSE
    }
}

/// Where the parameters of each layer start in one vector. `wt` are weights `[inputs x outputs]`, `b` biases.
#[derive(Clone, Copy)]
struct Layout {
    /// Width of the embedding
    h0: usize,
    /// Width of the hidden layers
    h1: usize,
}

impl Layout {
    fn dense_wt(&self) -> usize {
        NUM_EMBEDDINGS * self.h0
    }
    fn dense_b(&self) -> usize {
        self.dense_wt() + NUM_DENSE * self.h0
    }
    fn hidden_1_wt(&self) -> usize {
        self.dense_b() + self.h0
    }
    fn hidden_1_b(&self) -> usize {
        self.hidden_1_wt() + self.h0 * self.h1
    }
    fn hidden_2_wt(&self) -> usize {
        self.hidden_1_b() + self.h1
    }
    fn hidden_2_b(&self) -> usize {
        self.hidden_2_wt() + self.h1 * self.h1
    }
    fn output_wt(&self) -> usize {
        self.hidden_2_b() + self.h1
    }
    fn output_b(&self) -> usize {
        self.output_wt() + self.h1
    }
    fn len(&self) -> usize {
        self.output_b() + 1
    }
}

pub struct Network {
    layout: Layout,
    params: Vec<f32>,
    /// The weights of the hidden layers as `[outputs x inputs]`, for the backward pass
    hidden_1_w: Vec<f32>,
    hidden_2_w: Vec<f32>,
}

/// The activations and the gradients of one unit of rows.
struct Unit {
    dense: Vec<f32>,
    a0: Vec<f32>,
    a1: Vec<f32>,
    a2: Vec<f32>,
    out: Vec<f32>,
    d1: Vec<f32>,
    d2: Vec<f32>,
    /// The gradient of all parameters but the embeddings
    grad: Vec<f32>,
}

impl Unit {
    fn new(layout: Layout) -> Self {
        let Layout { h0, h1 } = layout;
        Self {
            dense: vec![0.0; UNIT_ROWS * NUM_DENSE],
            a0: vec![0.0; UNIT_ROWS * h0],
            a1: vec![0.0; UNIT_ROWS * h1],
            a2: vec![0.0; UNIT_ROWS * h1],
            out: vec![0.0; UNIT_ROWS],
            d1: vec![0.0; UNIT_ROWS * h1],
            d2: vec![0.0; UNIT_ROWS * h1],
            grad: vec![0.0; layout.len() - layout.dense_wt()],
        }
    }
}

fn add_scaled(sum: &mut [f32], values: &[f32], scale: f32) {
    sum.iter_mut()
        .zip(values)
        .for_each(|(s, v)| *s += scale * v);
}

fn transpose(wt: &[f32], w: &mut [f32], inputs: usize, outputs: usize) {
    for (i, row) in wt[..inputs * outputs].chunks_exact(outputs).enumerate() {
        for (o, &weight) in row.iter().enumerate() {
            w[o * inputs + i] = weight;
        }
    }
}

impl Network {
    /// The initial parameters are those of torch for the dense layers, and `N(0, 0.05)` for the embeddings.
    fn new((h0, h1): (usize, usize), rng: &mut StdRng) -> Self {
        let layout = Layout { h0, h1 };
        let mut params = vec![0.0f32; layout.len()];
        for p in &mut params[..layout.dense_wt()] {
            // Box-Muller transform
            let (u1, u2): (f32, f32) = (rng.random_range(f32::EPSILON..1.0), rng.random());
            *p = 0.05 * (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos();
        }
        for (range, inputs) in [
            (layout.dense_wt()..layout.hidden_1_wt(), NUM_DENSE),
            (layout.hidden_1_wt()..layout.hidden_2_wt(), h0),
            (layout.hidden_2_wt()..layout.output_wt(), h1),
            (layout.output_wt()..layout.len(), h1),
        ] {
            let bound = 1.0 / (inputs as f32).sqrt();
            for p in &mut params[range] {
                *p = rng.random_range(-bound..bound);
            }
        }
        let mut network = Self {
            layout,
            params,
            hidden_1_w: vec![0.0; h0 * h1],
            hidden_2_w: vec![0.0; h1 * h1],
        };
        network.update_transposed();
        network
    }

    fn update_transposed(&mut self) {
        let Layout { h0, h1 } = self.layout;
        let (wt_1, wt_2) = (self.layout.hidden_1_wt(), self.layout.hidden_2_wt());
        transpose(&self.params[wt_1..], &mut self.hidden_1_w, h0, h1);
        transpose(&self.params[wt_2..], &mut self.hidden_2_w, h1, h1);
    }

    /// Writes the output of the rows `rows` of `x` to `unit.out`.
    fn forward(&self, kernels: &dyn SimdBackend, x: &Inputs, rows: &[u32], unit: &mut Unit) {
        let (l, m) = (self.layout, rows.len());
        let Layout { h0, h1 } = l;
        let p = &self.params[..];
        for (r, &row) in rows.iter().enumerate() {
            let row = row as usize;
            let dense = &x.dense[row * NUM_DENSE..][..NUM_DENSE];
            unit.dense[r * NUM_DENSE..][..NUM_DENSE].copy_from_slice(dense);
            let a0 = &mut unit.a0[r * h0..][..h0];
            a0.copy_from_slice(&p[l.dense_b()..][..h0]);
            for (i, &value) in dense.iter().enumerate() {
                add_scaled(a0, &p[l.dense_wt() + i * h0..], value);
            }
            let codes = &x.codes[row * NUM_SLOTS..][..NUM_SLOTS];
            for (slot, &code) in codes.iter().enumerate() {
                let embedding = &p[(slot * NUM_CODES + code as usize) * h0..][..h0];
                a0.iter_mut().zip(embedding).for_each(|(a, e)| *a += e);
            }
            a0.iter_mut().for_each(|a| *a = a.max(0.0));
        }
        let (wt_1, b_1) = (&p[l.hidden_1_wt()..], &p[l.hidden_1_b()..]);
        kernels.mlp_dense_forward(&unit.a0, m, h0, wt_1, h1, b_1, &mut unit.a1);
        let (wt_2, b_2) = (&p[l.hidden_2_wt()..], &p[l.hidden_2_b()..]);
        kernels.mlp_dense_forward(&unit.a1, m, h1, wt_2, h1, b_2, &mut unit.a2);
        let (w_out, b_out) = (&p[l.output_wt()..], p[l.output_b()]);
        kernels.mlp_output_layer_logits(&unit.a2, m, h1, w_out, b_out, &mut unit.out);
    }

    /// The gradient of `loss_scale / 2 * sum((output - y)^2)` over the rows `rows`: for the parameters after the
    /// embedding in `unit.grad`, and for the sum of the embeddings of each row in `d0` `[rows x h0]`.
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
        self.forward(kernels, x, rows, unit);
        let (l, m) = (self.layout, rows.len());
        let Layout { h0, h1 } = l;
        let start = l.dense_wt();
        unit.grad.fill(0.0);
        let w_out = &self.params[l.output_wt()..][..h1];
        for (r, &row) in rows.iter().enumerate() {
            let d = (unit.out[r] - y[row as usize]) * loss_scale;
            let a2 = &unit.a2[r * h1..][..h1];
            unit.grad[l.output_b() - start] += d;
            add_scaled(&mut unit.grad[l.output_wt() - start..], a2, d);
            let d2 = &mut unit.d2[r * h1..][..h1];
            for ((d2, &a), &w) in d2.iter_mut().zip(a2).zip(w_out) {
                *d2 = if a > 0.0 { d * w } else { 0.0 };
            }
        }
        let (wt, b) = unit.grad[l.hidden_2_wt() - start..].split_at_mut(h1 * h1);
        kernels.mlp_dense_weight_grad(&unit.a1, m, h1, &unit.d2, h1, wt, &mut b[..h1]);
        kernels.mlp_dense_backward_input(
            &unit.d2,
            m,
            h1,
            &self.hidden_2_w,
            h1,
            &unit.a1,
            &mut unit.d1,
        );
        let (wt, b) = unit.grad[l.hidden_1_wt() - start..].split_at_mut(h0 * h1);
        kernels.mlp_dense_weight_grad(&unit.a0, m, h0, &unit.d1, h1, wt, &mut b[..h1]);
        kernels.mlp_dense_backward_input(&unit.d1, m, h1, &self.hidden_1_w, h0, &unit.a0, d0);
        let (wt, b) = unit.grad.split_at_mut(NUM_DENSE * h0);
        kernels.mlp_dense_weight_grad(&unit.dense, m, NUM_DENSE, d0, h0, wt, &mut b[..h0]);
    }

    /// Trains the network on the difference of `y` to the linear prediction.
    pub fn fit(
        peptides: &[Peptide],
        y: &[f64],
        linear: &LinearRt,
        parameters: &NetworkParameters,
        seed: u64,
    ) -> Self {
        let kernels = crate::simd::get_backend();
        let x = Inputs::new(peptides, linear);
        let y: Vec<f32> = peptides
            .par_iter()
            .zip(y)
            .map(|(peptide, y)| (y - linear.predict(peptide)) as f32)
            .collect();
        let mut rng = StdRng::seed_from_u64(seed);
        let mut network = Self::new(parameters.widths, &mut rng);
        let layout = network.layout;
        let h0 = layout.h0;

        let batch_size = parameters.batch_size.min(x.len());
        let num_steps = x.len() / batch_size * parameters.epochs;
        let mut units: Vec<Unit> = (0..batch_size.div_ceil(UNIT_ROWS))
            .map(|_| Unit::new(layout))
            .collect();
        let mut d0 = vec![0.0; batch_size * h0];
        let mut grad = vec![0.0; layout.len()];
        let mut optimizer = AdamW::new(layout.len(), parameters.weight_decay);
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
                        let loss_scale = 2.0 / batch_size as f32;
                        network.gradient(kernels, &x, &y, rows, loss_scale, unit, d0);
                    });
                let (embedding_grad, rest_grad) = grad.split_at_mut(layout.dense_wt());
                embedding_gradient(&x, batch, &d0, h0, embedding_grad);
                rest_grad.fill(0.0);
                for unit in &units {
                    add_scaled(rest_grad, &unit.grad, 1.0);
                }
                let (rate, beta_1) = one_cycle(step, num_steps, parameters.max_learning_rate);
                optimizer.step(rate, beta_1, &mut network.params, &grad);
                network.update_transposed();
                step += 1;
            }
        }
        network
    }

    pub fn predict(&self, peptides: &[Peptide], linear: &LinearRt) -> Vec<f32> {
        let kernels = crate::simd::get_backend();
        let x = Inputs::new(peptides, linear);
        let mut unit = Unit::new(self.layout);
        let rows: Vec<u32> = (0..x.len() as u32).collect();
        rows.chunks(UNIT_ROWS)
            .flat_map(|rows| {
                self.forward(kernels, &x, rows, &mut unit);
                unit.out[..rows.len()].to_vec()
            })
            .collect()
    }
}

/// The gradient of the embeddings. Each position has its own embeddings, so the positions are computed in parallel.
fn embedding_gradient(x: &Inputs, rows: &[u32], d0: &[f32], h0: usize, grad: &mut [f32]) {
    grad.par_chunks_mut(NUM_CODES * h0)
        .enumerate()
        .for_each(|(slot, grad)| {
            grad.fill(0.0);
            for (&row, d0) in rows.iter().zip(d0.chunks_exact(h0)) {
                let code = x.codes[row as usize * NUM_SLOTS + slot] as usize;
                let embedding = &mut grad[code * h0..][..h0];
                embedding.iter_mut().zip(d0).for_each(|(g, d)| *g += d);
            }
        });
}

/// `torch.optim.AdamW`, with a `beta_1` that changes from step to step.
struct AdamW {
    m: Vec<f32>,
    v: Vec<f32>,
    num_steps: i32,
    weight_decay: f32,
}

impl AdamW {
    fn new(num_params: usize, weight_decay: f32) -> Self {
        Self {
            m: vec![0.0; num_params],
            v: vec![0.0; num_params],
            num_steps: 0,
            weight_decay,
        }
    }

    fn step(&mut self, learning_rate: f32, beta_1: f32, params: &mut [f32], grad: &[f32]) {
        self.num_steps += 1;
        let step_size = learning_rate / (1.0 - beta_1.powi(self.num_steps));
        let v_scale = 1.0 / (1.0 - ADAM_BETA_2.powi(self.num_steps)).sqrt();
        let decay = 1.0 - learning_rate * self.weight_decay;
        params
            .par_chunks_mut(ADAM_CHUNK)
            .zip(self.m.par_chunks_mut(ADAM_CHUNK))
            .zip(self.v.par_chunks_mut(ADAM_CHUNK))
            .zip(grad.par_chunks(ADAM_CHUNK))
            .for_each(|(((params, m), v), grad)| {
                for (((p, m), v), &g) in params.iter_mut().zip(m).zip(v).zip(grad) {
                    *m = beta_1 * *m + (1.0 - beta_1) * g;
                    *v = ADAM_BETA_2 * *v + (1.0 - ADAM_BETA_2) * g * g;
                    *p = *p * decay - step_size * *m / (v.sqrt() * v_scale + ADAM_EPS);
                }
            });
    }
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
mod tests {
    use super::super::tests::synthetic;
    use super::*;

    #[test]
    fn test_one_cycle_is_that_of_torch() {
        // torch.optim.lr_scheduler.OneCycleLR(optimizer, 3e-3, total_steps=100)
        for (step, rate, beta) in [(0, 1.2e-4, 0.95), (29, 3e-3, 0.85), (99, 1.2e-8, 0.95)] {
            let (r, b) = one_cycle(step, 100, 3e-3);
            assert!((r - rate).abs() < 1e-6 * rate, "rate of step {step}: {r}");
            assert!((b - beta).abs() < 1e-6, "beta of step {step}: {b}");
        }
    }

    #[test]
    fn test_gradient_is_the_finite_difference_of_the_loss() {
        // Given: a small network with random parameters
        let library = synthetic(UNIT_ROWS, 2);
        let targets = library.peptides();
        let peptides: Vec<Peptide> = (0..UNIT_ROWS).map(|i| targets.get(i)).collect();
        let linear = LinearRt::fit(&[], &[]);
        let x = Inputs::new(&peptides, &linear);
        let y = &library.rt;
        let rows: Vec<u32> = (0..UNIT_ROWS as u32).collect();
        let kernels = crate::simd::get_backend();
        let mut network = Network::new((16, 8), &mut StdRng::seed_from_u64(3));
        let l = network.layout;
        let mut unit = Unit::new(l);

        // When: the gradient is computed
        let mut d0 = vec![0.0; UNIT_ROWS * l.h0];
        network.gradient(kernels, &x, y, &rows, 1.0, &mut unit, &mut d0);
        let mut grad = vec![0.0; l.dense_wt()];
        embedding_gradient(&x, &rows, &d0, l.h0, &mut grad);
        grad.extend(&unit.grad);

        // Then: it is the finite difference, for one parameter of each layer
        let mut loss = |network: &Network| -> f64 {
            network.forward(kernels, &x, &rows, &mut unit);
            let errors = unit.out.iter().zip(y);
            errors
                .map(|(&out, &y)| 0.5 * f64::from(out - y).powi(2))
                .sum()
        };
        for i in [
            x.codes[0] as usize * l.h0 + 2,
            l.dense_wt() + 5,
            l.dense_b() + 1,
            l.hidden_1_wt() + 7,
            l.hidden_1_b() + 2,
            l.hidden_2_wt() + 9,
            l.hidden_2_b() + 3,
            l.output_wt() + 4,
            l.output_b(),
        ] {
            let step = 1e-2;
            let original = network.params[i];
            let mut loss_at = |value: f32| {
                network.params[i] = value;
                loss(&network)
            };
            let expected =
                (loss_at(original + step) - loss_at(original - step)) / (2.0 * f64::from(step));
            loss_at(original);
            assert!(
                (expected - f64::from(grad[i])).abs() < 2e-2 * (1.0 + expected.abs()),
                "parameter {i}: {} is not {expected}",
                grad[i]
            );
        }
    }
}

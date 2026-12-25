//! The Adam optimizer.

use rayon::prelude::*;

const BETA_2: f32 = 0.999;
const EPS: f32 = 1e-8;
/// Parameters that one rayon task updates.
const CHUNK: usize = 1 << 14;

/// Adam with torch semantics: L2 weight decay added to the gradient.
pub struct Adam {
    m: Vec<f32>,
    v: Vec<f32>,
    steps: i32,
    weight_decay: f32,
}

impl Adam {
    pub fn new(n_params: usize, weight_decay: f32) -> Self {
        Adam {
            m: vec![0.0; n_params],
            v: vec![0.0; n_params],
            steps: 0,
            weight_decay,
        }
    }

    /// One step with `learning_rate` and `beta_1` on `params` with their gradient `grad`.
    pub fn step(&mut self, learning_rate: f32, beta_1: f32, params: &mut [f32], grad: &[f32]) {
        self.steps += 1;
        let step_size = learning_rate / (1.0 - beta_1.powi(self.steps));
        let inv_bias_c2_sqrt = 1.0 / (1.0 - BETA_2.powi(self.steps)).sqrt();
        let moments = self
            .m
            .par_chunks_mut(CHUNK)
            .zip(self.v.par_chunks_mut(CHUNK));
        params
            .par_chunks_mut(CHUNK)
            .zip(moments)
            .zip(grad.par_chunks(CHUNK))
            .for_each(|((params, (m, v)), grad)| {
                for (((p, m), v), &g) in params.iter_mut().zip(m).zip(v).zip(grad) {
                    let g = g + self.weight_decay * *p;
                    *m = beta_1 * *m + (1.0 - beta_1) * g;
                    *v = BETA_2 * *v + (1.0 - BETA_2) * g * g;
                    *p -= step_size * *m / (v.sqrt() * inv_bias_c2_sqrt + EPS);
                }
            });
    }
}

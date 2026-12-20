//! The selection score of a run with high-confidence precursors: a small network pretrained on many labelled runs
//! (alphadiafast's second-stage ranker without its first-stage inputs), fitted to the run.
//!
//! The network scores every peak from its apex features (`apex_features`) and two retention time inputs, the
//! distance of the apex to the precursor RT in units of the run's RT spread and its square. The features are put on
//! the scale of the peaks of the run's decoys, as in the training. From the pretrained weights the network is then
//! fitted to the run on the high-confidence precursors against the decoys: each precursor is represented by its peak
//! that the network scores best, both classes weigh the same, and a penalty holds the weights near the pretrained
//! ones. A peak is scored by a network that was fitted without its elution group.

use rayon::prelude::*;

use crate::mlp::{AlignedBuf, Network, TrainWorkspace};
use crate::simd::get_backend;

use super::apex_features::{ApexFeatures, NAMES, RT_ERROR};

const WEIGHTS: &[u8] = include_bytes!("../../../resources/selection_ranker.f32");
const INPUTS: &str = include_str!("../../../resources/selection_ranker.inputs");
const NUM_INPUTS: usize = NAMES.len() + 2;

/// The elution groups are split into this many folds. A peak is scored by a network that was fitted without its fold.
const NUM_FOLDS: usize = 2;
/// The network is fitted only with at least this many precursors of each class in the other folds.
const MIN_EXAMPLES_PER_CLASS: usize = 50;
/// Adam steps of a fit, each over all its examples.
const STEPS: usize = 60;
const LEARNING_RATE: f32 = 2e-3;
/// Weight of the squared distance from the pretrained weights.
const PENALTY: f32 = 1e-3;
const ADAM_BETA_1: f32 = 0.9;
const ADAM_BETA_2: f32 = 0.999;
const ADAM_EPS: f32 = 1e-8;
/// The decoys of a fit: those the pretrained network scores best, and as many at random.
const HARD_DECOYS: usize = 50_000;
const RANDOM_DECOYS: usize = 50_000;
/// Standardised inputs are clipped to this many spreads, as in the training.
const CLIP: f32 = 6.0;
const MIN_SPREAD: f32 = 1e-6;
/// The retention time error is capped in seconds and in spreads, as in the training.
const RT_CAP_SECONDS: f32 = 120.0;
const RT_CAP_SIGMAS: f32 = 6.0;
const MIN_RT_SIGMA: f32 = 0.1;
/// Examples per task of a gradient; the sums of the tasks are added in order, so a fit does not depend on the threads.
const CHUNK: usize = 1024;
const SEED: u64 = 0x9E37_79B9_7F4A_7C15;

/// The fold of the precursors of an elution group. A target and its decoy share the elution group, and thus the fold.
pub fn fold_of(elution_group_idx: usize) -> usize {
    elution_group_idx % NUM_FOLDS
}

/// What the ranker learns from a precursor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Label {
    HighConfidence,
    Decoy,
    Unlabelled,
}

/// The peaks of precursors: precursor `p` has the peaks `first[p]..first[p + 1]`.
pub struct Peaks<'a> {
    pub features: &'a [ApexFeatures],
    pub first: &'a [usize],
    pub labels: &'a [Label],
    pub folds: &'a [usize],
}

/// The pretrained ranker, fitted to a run.
pub struct Ranker {
    /// `networks[fold]` was fitted without the precursors of `fold`
    networks: Vec<Network>,
    /// mean and spread of each input among the peaks of decoys
    scale: Vec<(f32, f32)>,
    rt_sigma: f32,
}

fn pretrained() -> Network {
    let names: Vec<&str> = INPUTS.lines().collect();
    let expected: Vec<&str> = NAMES
        .iter()
        .copied()
        .chain(["rt_sigmas", "rt_sigmas_squared"])
        .collect();
    assert_eq!(names, expected, "the ranker was trained on other inputs");
    let params: Vec<f32> = WEIGHTS
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().expect("chunks of four bytes")))
        .collect();
    let hidden = (params.len() - 1) / (NUM_INPUTS + 2);
    let dims = [NUM_INPUTS, hidden, 1];
    assert_eq!(params.len(), Network::param_count(&dims));
    Network::new(&dims, &params)
}

/// A small deterministic generator for the random decoys of a fit.
struct Random(u64);

impl Random {
    fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

impl Ranker {
    /// The inputs of a peak before standardisation.
    fn raw_inputs(features: &ApexFeatures, rt_sigma: f32) -> [f32; NUM_INPUTS] {
        let mut inputs = [0f32; NUM_INPUTS];
        inputs[..NAMES.len()].copy_from_slice(&features.0);
        let rt_error = features.0[RT_ERROR];
        inputs[RT_ERROR] = rt_error.min(RT_CAP_SECONDS);
        let sigmas = (rt_error / rt_sigma).min(RT_CAP_SIGMAS);
        inputs[NAMES.len()] = sigmas;
        inputs[NAMES.len() + 1] = sigmas * sigmas;
        inputs
    }

    fn inputs(&self, features: &ApexFeatures) -> [f32; NUM_INPUTS] {
        let mut inputs = Self::raw_inputs(features, self.rt_sigma);
        for (value, (mean, spread)) in inputs.iter_mut().zip(&self.scale) {
            *value = ((*value - mean) / spread).clamp(-CLIP, CLIP);
        }
        inputs
    }

    /// The ranker fitted to the peaks of a sample of precursors, or None if the other folds of a fold have fewer than
    /// MIN_EXAMPLES_PER_CLASS precursors of a class. `rt_sigma` is the RT spread of the run in seconds.
    pub fn fit(peaks: &Peaks, rt_sigma: f32) -> Option<Self> {
        let rt_sigma = rt_sigma.max(MIN_RT_SIGMA);
        let num_precursors = peaks.labels.len();
        let decoy_rows: Vec<usize> = (0..num_precursors)
            .filter(|&p| peaks.labels[p] == Label::Decoy)
            .flat_map(|p| peaks.first[p]..peaks.first[p + 1])
            .collect();
        let n = decoy_rows.len().max(1) as f64;
        let scale: Vec<(f32, f32)> = (0..NUM_INPUTS)
            .map(|column| {
                let values = || {
                    decoy_rows
                        .iter()
                        .map(|&row| Self::raw_inputs(&peaks.features[row], rt_sigma)[column] as f64)
                };
                let mean = values().sum::<f64>() / n;
                let spread = (values().map(|v| (v - mean).powi(2)).sum::<f64>() / n).sqrt();
                (mean as f32, (spread as f32).max(MIN_SPREAD))
            })
            .collect();
        let start = pretrained();
        let mut ranker = Self {
            networks: vec![start.clone(); NUM_FOLDS],
            scale,
            rt_sigma,
        };
        let inputs: Vec<f32> = peaks
            .features
            .par_iter()
            .flat_map_iter(|f| ranker.inputs(f))
            .collect();
        let pretrained_value = best_values(&start, &inputs, peaks.first);
        let mut random = Random(SEED);
        for held_out in 0..NUM_FOLDS {
            let fitted = |p: &usize| {
                peaks.folds[*p] != held_out && peaks.first[*p + 1] > peaks.first[*p]
            };
            let positives: Vec<usize> = (0..num_precursors)
                .filter(fitted)
                .filter(|&p| peaks.labels[p] == Label::HighConfidence)
                .collect();
            let mut decoys: Vec<usize> = (0..num_precursors)
                .filter(fitted)
                .filter(|&p| peaks.labels[p] == Label::Decoy)
                .collect();
            if positives.len().min(decoys.len()) < MIN_EXAMPLES_PER_CLASS {
                return None;
            }
            decoys.sort_unstable_by(|&a, &b| {
                pretrained_value[b]
                    .total_cmp(&pretrained_value[a])
                    .then(a.cmp(&b))
            });
            let easy = decoys.split_off(HARD_DECOYS.min(decoys.len()));
            let share = RANDOM_DECOYS as f64 / easy.len().max(1) as f64;
            decoys.extend(easy.into_iter().filter(|_| random.uniform() <= share));
            let network = &mut ranker.networks[held_out];
            fit_network(
                network,
                start.params(),
                &Examples::of(&inputs, peaks.first, &positives),
                &Examples::of(&inputs, peaks.first, &decoys),
            );
            println!(
                "Selection ranker, fold {held_out}: fitted on {} high-confidence precursors and {} decoys",
                positives.len(),
                decoys.len()
            );
        }
        Some(ranker)
    }

    /// The selection scores of peaks of `fold`.
    pub fn scores(&self, features: &[ApexFeatures], fold: usize) -> Vec<f32> {
        let inputs: Vec<f32> = features.iter().flat_map(|f| self.inputs(f)).collect();
        let mut values = vec![0f32; features.len()];
        self.networks[fold].logits(get_backend(), &inputs, &mut values);
        values
    }
}

/// Per precursor the value of its best peak under `network` (negative infinity without peaks).
fn best_values(network: &Network, inputs: &[f32], first: &[usize]) -> Vec<f32> {
    let mut values = vec![0f32; inputs.len() / NUM_INPUTS];
    network.logits(get_backend(), inputs, &mut values);
    first
        .windows(2)
        .map(|rows| {
            values[rows[0]..rows[1]]
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max)
        })
        .collect()
}

/// The peaks of some precursors, precursor `i` with the rows `first[i]..first[i + 1]` of `inputs`.
struct Examples {
    inputs: Vec<f32>,
    first: Vec<usize>,
}

impl Examples {
    fn of(inputs: &[f32], first: &[usize], precursors: &[usize]) -> Self {
        let mut rows = Vec::new();
        let mut starts = vec![0];
        for &p in precursors {
            rows.extend_from_slice(&inputs[first[p] * NUM_INPUTS..first[p + 1] * NUM_INPUTS]);
            starts.push(rows.len() / NUM_INPUTS);
        }
        Self {
            inputs: rows,
            first: starts,
        }
    }

    /// The inputs of the best peak of each precursor under `network`.
    fn best(&self, network: &Network) -> Vec<f32> {
        let mut values = vec![0f32; self.inputs.len() / NUM_INPUTS];
        network.logits(get_backend(), &self.inputs, &mut values);
        let mut best = vec![0f32; (self.first.len() - 1) * NUM_INPUTS];
        best.par_chunks_mut(NUM_INPUTS)
            .zip(self.first.par_windows(2))
            .for_each(|(out, rows)| {
                let row = (rows[0]..rows[1])
                    .max_by(|&a, &b| values[a].total_cmp(&values[b]))
                    .expect("only precursors with peaks are examples");
                out.copy_from_slice(&self.inputs[row * NUM_INPUTS..(row + 1) * NUM_INPUTS]);
            });
        best
    }
}

/// Adds the gradient of the mean cross entropy of rows that all have one label, times `weight`.
fn add_gradient(network: &Network, rows: &[f32], label: f32, weight: f32, gradient: &mut [f32]) {
    let scale = weight / (rows.len() / NUM_INPUTS) as f32;
    let parts: Vec<AlignedBuf> = rows
        .par_chunks(CHUNK * NUM_INPUTS)
        .map_init(
            || TrainWorkspace::new(network),
            |workspace, rows| {
                let mut part = AlignedBuf::zeros(gradient.len());
                let labels = vec![label; rows.len() / NUM_INPUTS];
                network.train_chunk(get_backend(), rows, &labels, scale, workspace, &mut part);
                part
            },
        )
        .collect();
    for part in parts {
        gradient.iter_mut().zip(part.iter()).for_each(|(g, p)| *g += p);
    }
}

/// The network fitted on from its present weights by Adam, both classes weighing the same, and held near `start`.
fn fit_network(network: &mut Network, start: &[f32], positives: &Examples, negatives: &Examples) {
    let (mut m, mut v) = (vec![0f32; start.len()], vec![0f32; start.len()]);
    for step in 1..=STEPS as i32 {
        // the gradient of a precursor's best peak is that peak's: the other peaks do not move its value
        let mut gradient = vec![0f32; start.len()];
        for (examples, label) in [(positives, 1.0), (negatives, 0.0)] {
            add_gradient(network, &examples.best(network), label, 0.5, &mut gradient);
        }
        let rate = LEARNING_RATE / (1.0 - ADAM_BETA_1.powi(step));
        let correction = (1.0 - ADAM_BETA_2.powi(step)).sqrt();
        network.update(|params| {
            for (i, p) in params.iter_mut().enumerate() {
                let g = gradient[i] + 2.0 * PENALTY * (*p - start[i]);
                m[i] = ADAM_BETA_1 * m[i] + (1.0 - ADAM_BETA_1) * g;
                v[i] = ADAM_BETA_2 * v[i] + (1.0 - ADAM_BETA_2) * g * g;
                *p -= rate * m[i] / (v[i].sqrt() / correction + ADAM_EPS);
            }
        });
    }
}

#[cfg(test)]
mod tests;

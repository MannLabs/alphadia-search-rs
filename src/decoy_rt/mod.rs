//! A retention time for decoys, from a model that is fit on the targets of the library.
//!
//! A decoy has the library RT of its target, although its sequence would elute at another time. Here it gets
//! `decoy RT = target RT + model(decoy) - model(target)`, on the logit scale of [`RtScale`]. The model learns the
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

mod linear;
mod network;
#[cfg(test)]
mod tests;

use linear::LinearRt;
use network::{Network, NetworkParameters};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use rayon::prelude::*;

/// More peptides improve the model little. A random part of a larger library is used, to limit the run time.
const MAX_PEPTIDES: usize = 4_000_000;
const SEED: u64 = 0;
/// Precursors that one thread predicts together.
const PREDICT_CHUNK_ROWS: usize = 4096;

const AMINO_ACIDS: &[u8; 20] = b"ACDEFGHIKLMNPQRSTVWY";
/// The code of an unknown amino acid, or of a position outside of the sequence.
const NO_RESIDUE: u8 = AMINO_ACIDS.len() as u8;

/// The code of each ASCII character: the index in `AMINO_ACIDS`, or `NO_RESIDUE`.
const RESIDUE_CODES: [u8; 256] = {
    let mut codes = [NO_RESIDUE; 256];
    let mut i = 0;
    while i < AMINO_ACIDS.len() {
        codes[AMINO_ACIDS[i] as usize] = i as u8;
        i += 1;
    }
    codes
};

/// Sequences in rows of `sequence_width` bytes, with the modifications that the model uses.
#[derive(Clone, Copy)]
pub struct Peptides<'a> {
    pub sequences: &'a [u8],
    pub sequence_width: usize,
    pub naa: &'a [u8],
    pub num_oxidations: &'a [u8],
    pub num_acetylations: &'a [u8],
}

/// One peptide. The order of the fields is the order in which the peptides are sorted.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Peptide<'a> {
    sequence: &'a [u8],
    num_oxidations: u8,
    num_acetylations: u8,
}

impl<'a> Peptides<'a> {
    fn len(&self) -> usize {
        self.naa.len()
    }

    fn get(&self, i: usize) -> Peptide<'a> {
        Peptide {
            sequence: &self.sequences[i * self.sequence_width..][..self.naa[i] as usize],
            num_oxidations: self.num_oxidations[i],
            num_acetylations: self.num_acetylations[i],
        }
    }

    fn validate(&self) -> Result<(), String> {
        let n = self.len();
        if self.sequences.len() != n * self.sequence_width
            || self.num_oxidations.len() != n
            || self.num_acetylations.len() != n
        {
            return Err("The peptide columns must have the same length".to_string());
        }
        if self.naa.iter().any(|&l| l as usize > self.sequence_width) {
            return Err("A sequence is longer than its row".to_string());
        }
        Ok(())
    }
}

/// The logit of the share of the library RT range, because predicted RTs accumulate at both ends of the range.
#[derive(Clone, Copy, Debug)]
struct RtScale {
    lower: f64,
    upper: f64,
}

/// Shares are clipped to `[LOGIT_EDGE, 1 - LOGIT_EDGE]`.
const LOGIT_EDGE: f64 = 0.005;

impl RtScale {
    /// The range is from 0, or the 0.1 % quantile if it is negative, to the 99.9 % quantile of the RT.
    /// Returns `None` if all RTs are the same, or if this range is empty.
    fn fit(rt: impl Iterator<Item = f32>) -> Option<Self> {
        let mut sorted: Vec<f32> = rt.collect();
        sorted.par_sort_unstable_by(f32::total_cmp);
        if sorted.first()? == sorted.last()? {
            return None;
        }
        let last = (sorted.len() - 1) as f64;
        // the quantile of numpy: linear between the neighbours
        let quantile = |q: f64| {
            let at = q * last;
            let low = f64::from(sorted[at.floor() as usize]);
            low + at.fract() * (f64::from(sorted[at.ceil() as usize]) - low)
        };
        let scale = Self {
            lower: quantile(0.001).min(0.0),
            upper: quantile(0.999),
        };
        (scale.upper > scale.lower).then_some(scale)
    }

    fn logit(&self, rt: f32) -> f64 {
        let share = (f64::from(rt) - self.lower) / (self.upper - self.lower);
        let share = share.clamp(LOGIT_EDGE, 1.0 - LOGIT_EDGE);
        (share / (1.0 - share)).ln()
    }

    fn rt(&self, logit: f64) -> f64 {
        self.lower + (self.upper - self.lower) / (1.0 + (-logit).exp())
    }

    /// Moves `rt` by `shift` on the logit scale. An RT that `logit` clips keeps its distance to the clipped value.
    fn shifted(&self, rt: f32, shift: f64) -> f32 {
        let start = self.logit(rt);
        (f64::from(rt) + self.rt(start + shift) - self.rt(start)) as f32
    }
}

struct RtModel {
    scale: RtScale,
    linear: LinearRt,
    network: Option<Network>,
}

impl RtModel {
    /// Fits the model on the targets with a finite RT, or returns `None` if they do not have different RTs.
    fn fit(targets: &Peptides, rt: &[f32], parameters: &NetworkParameters) -> Option<Self> {
        let mut fit: Vec<(Peptide, f32)> = (0..targets.len())
            .into_par_iter()
            .filter(|&i| rt[i].is_finite())
            .map(|i| (targets.get(i), rt[i]))
            .collect();
        // The precursors of a peptide with the same RT are one row. The sort makes the fit independent of their order.
        fit.par_sort_unstable_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
        fit.dedup();
        let scale = RtScale::fit(fit.iter().map(|&(_, rt)| rt))?;
        fit.shuffle(&mut StdRng::seed_from_u64(SEED));
        fit.truncate(MAX_PEPTIDES);

        let (peptides, y): (Vec<Peptide>, Vec<f64>) = fit
            .into_iter()
            .map(|(peptide, rt)| (peptide, scale.logit(rt)))
            .unzip();
        let linear = LinearRt::fit(&peptides, &y);
        let network = (peptides.len() >= parameters.min_peptides)
            .then(|| Network::fit(&peptides, &y, &linear, parameters, SEED));
        Some(Self {
            scale,
            linear,
            network,
        })
    }

    /// The predictions on the logit scale.
    fn predict(&self, peptides: &[Peptide]) -> Vec<f64> {
        let linear = peptides.iter().map(|p| self.linear.predict(p));
        match &self.network {
            None => linear.collect(),
            Some(network) => linear
                .zip(network.predict(peptides, &self.linear))
                .map(|(linear, rest)| linear + f64::from(rest))
                .collect(),
        }
    }
}

/// The RT of the decoy of each target. Row i of `decoy_sequences` is the decoy of target i, and has its length
/// and its modifications.
///
/// A decoy keeps the RT of its target if this is not finite, or if all targets have the same RT.
pub fn decoy_rt(
    targets: &Peptides,
    decoy_sequences: &[u8],
    target_rt: &[f32],
) -> Result<Vec<f32>, String> {
    decoy_rt_with(
        targets,
        decoy_sequences,
        target_rt,
        &NetworkParameters::default(),
    )
}

fn decoy_rt_with(
    targets: &Peptides,
    decoy_sequences: &[u8],
    target_rt: &[f32],
    parameters: &NetworkParameters,
) -> Result<Vec<f32>, String> {
    targets.validate()?;
    if decoy_sequences.len() != targets.sequences.len() || target_rt.len() != targets.len() {
        return Err("The decoys and the RT must have one row per target".to_string());
    }
    let mut rt = target_rt.to_vec();
    let Some(model) = RtModel::fit(targets, target_rt, parameters) else {
        return Ok(rt);
    };
    let decoys = Peptides {
        sequences: decoy_sequences,
        ..*targets
    };
    rt.par_chunks_mut(PREDICT_CHUNK_ROWS)
        .enumerate()
        .for_each(|(chunk, rt)| {
            let rows = chunk * PREDICT_CHUNK_ROWS..chunk * PREDICT_CHUNK_ROWS + rt.len();
            let predict = |peptides: &Peptides| {
                let peptides: Vec<Peptide> = rows.clone().map(|i| peptides.get(i)).collect();
                model.predict(&peptides)
            };
            let shifts = predict(&decoys)
                .into_iter()
                .zip(predict(targets))
                .map(|(decoy, target)| decoy - target);
            for (rt, shift) in rt.iter_mut().zip(shifts).filter(|(rt, _)| rt.is_finite()) {
                *rt = model.scale.shifted(*rt, shift);
            }
        });
    Ok(rt)
}

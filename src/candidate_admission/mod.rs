//! Which of the selected candidates are scored.
//!
//! Candidate selection finds several candidates per precursor, and most of them are noise. Scoring all of them
//! costs time and memory. A cutoff on the selection score removes noise, but the selection score grows with the
//! intensity: the cutoff also removes the weak precursors, whatever their fragment traces show.
//!
//! The admission rule chooses the candidates differently, and it does not take their number from a score cutoff:
//! - It admits the candidates with an evidence weight above a minimum, see `evidence_weight`. The evidence weight
//!   combines the selection score with the selection evidence, which does not scale with intensity. It is learned
//!   in each run from the precursors that the calibration identified and from the decoys.
//! - The minimum is the one that admits a fixed number of candidates for each precursor that the evidence weight
//!   identifies by itself, see `evidence_identifications`. A cutoff from the scores of the weakest identified
//!   precursors differs from search to search of the same file. The number of precursors that the evidence weight
//!   identifies does not.
//!
//! The rule is fitted on the candidates of a sample of the library. Selection then applies it to each candidate
//! of the other precursors as soon as it is found. Only the candidates of the sample are held before the
//! admission, whatever the size of the library.

mod evidence_identifications;
mod evidence_weight;
mod logistic_regression;
#[cfg(test)]
mod tests;

use std::collections::HashMap;

use crate::candidate::Candidate;
use evidence_identifications::{num_identified, PrecursorWeight};
use evidence_weight::EvidenceWeight;
pub use evidence_weight::{fold_of, Example};

/// The representative part of the sample has about this many precursors. It gives the decoy examples and the
/// minimum weight. More precursors make both more precise, and more candidates are held until the rule is fitted.
pub const NUM_REPRESENTATIVE_PRECURSORS: usize = 1_000_000;

/// A precursor counts as identified by its evidence weight down to the weight at which the decoys reach this share
/// of the targets.
const EVIDENCE_FDR: f64 = 0.05;

/// Number of candidates that are admitted for each precursor that the evidence weight identifies. Scoring identifies
/// precursors far below those in the ranking by evidence weight. In searches that admitted a given number of
/// candidates, fewer than this lost identifications and more gained none.
const CANDIDATES_PER_IDENTIFICATION: usize = 55;

/// The fitted rule that says which candidates are admitted to scoring.
pub struct AdmissionRule {
    evidence_weight: EvidenceWeight,
    min_weight: f64,
}

impl AdmissionRule {
    /// Fits the rule on the candidates of a sample of the library, or returns None if the sample has too few
    /// examples or the evidence weight identifies no precursor.
    ///
    /// `examples[i]`, `folds[i]` and `is_representative[i]` belong to `sample[i]`. The examples fit the evidence
    /// weight. The representative candidates are those of precursors that were sampled whatever they are, and every
    /// candidate of a decoy among them has to be a `Decoy` example. `CANDIDATES_PER_IDENTIFICATION` of them are
    /// admitted for each of their precursors that the evidence weight identifies. The other candidates of the
    /// sample are there only as examples.
    pub fn fit(
        sample: &[Candidate],
        examples: &[Example],
        folds: &[usize],
        is_representative: &[bool],
    ) -> Option<Self> {
        let evidence_weight = EvidenceWeight::fit(sample, examples, folds)?;
        let representative: Vec<usize> = (0..sample.len())
            .filter(|&i| is_representative[i])
            .collect();
        let mut weights: Vec<f64> = representative
            .iter()
            .map(|&i| evidence_weight.of(&sample[i], folds[i]))
            .collect();

        let mut best_of_precursor: HashMap<usize, PrecursorWeight> = HashMap::new();
        for (&i, &weight) in representative.iter().zip(&weights) {
            best_of_precursor
                .entry(sample[i].precursor_idx)
                .and_modify(|best| best.weight = best.weight.max(weight))
                .or_insert(PrecursorWeight {
                    weight,
                    is_decoy: examples[i] == Example::Decoy,
                });
        }
        let num_identified_precursors =
            num_identified(best_of_precursor.into_values().collect(), EVIDENCE_FDR);
        if num_identified_precursors == 0 {
            return None;
        }

        let num_admitted =
            (CANDIDATES_PER_IDENTIFICATION * num_identified_precursors).min(weights.len());
        weights.sort_unstable_by(|a, b| b.total_cmp(a));
        let min_weight = weights[num_admitted - 1];
        println!(
            "Admission rule: the evidence weight identifies {num_identified_precursors} precursors of the sample; an evidence \
             weight of at least {min_weight:.3} admits {num_admitted} of {} sampled candidates",
            weights.len()
        );
        Some(Self {
            evidence_weight,
            min_weight,
        })
    }

    /// Whether a candidate of `fold` is admitted to scoring.
    pub fn admits(&self, candidate: &Candidate, fold: usize) -> bool {
        self.evidence_weight.of(candidate, fold) >= self.min_weight
    }
}

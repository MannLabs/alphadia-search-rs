//! How many precursors the evidence weight identifies without any further scoring.
//!
//! The number measures how much there is to find in a run. It comes from the part of the ranking where targets
//! clearly outnumber decoys, so it rests on many precursors and is nearly the same in every search of a file.

/// The highest evidence weight among the candidates of a precursor.
pub struct PrecursorWeight {
    pub weight: f64,
    pub is_decoy: bool,
}

/// The number of targets down to the lowest weight at which the decoys are at most `fdr` of the targets with at
/// least that weight.
pub fn num_identified(mut precursors: Vec<PrecursorWeight>, fdr: f64) -> usize {
    // Of precursors with the same weight the decoys come first, so that a tie never adds identifications.
    precursors.sort_unstable_by(|a, b| {
        b.weight
            .total_cmp(&a.weight)
            .then(b.is_decoy.cmp(&a.is_decoy))
    });
    let mut num_targets = 0;
    let mut num_decoys = 0;
    let mut num_identified = 0;
    for precursor in &precursors {
        if precursor.is_decoy {
            num_decoys += 1;
        } else {
            num_targets += 1;
        }
        if num_decoys as f64 <= fdr * num_targets as f64 {
            num_identified = num_targets;
        }
    }
    num_identified
}

#[cfg(test)]
mod tests {
    use super::{num_identified, PrecursorWeight};

    fn precursors(weights_and_decoy_flags: &[(f64, bool)]) -> Vec<PrecursorWeight> {
        weights_and_decoy_flags
            .iter()
            .map(|&(weight, is_decoy)| PrecursorWeight { weight, is_decoy })
            .collect()
    }

    #[test]
    fn test_num_identified_counts_the_targets_above_the_decoys() {
        // given: 4 targets, then a decoy, then a target
        let precursors = precursors(&[
            (2.0, false),
            (5.0, false),
            (1.0, true),
            (4.0, false),
            (0.0, false),
            (3.0, false),
        ]);

        // when / then: one decoy is more than 10 % of 5 targets
        assert_eq!(num_identified(precursors, 0.1), 4);
    }

    #[test]
    fn test_num_identified_goes_below_a_decoy_while_the_fdr_holds() {
        // given: 4 targets, then a decoy, then a target
        let precursors = precursors(&[
            (5.0, false),
            (4.0, false),
            (3.0, false),
            (2.0, false),
            (1.0, true),
            (0.0, false),
        ]);

        // when / then: one decoy is 20 % of 5 targets
        assert_eq!(num_identified(precursors, 0.2), 5);
    }

    #[test]
    fn test_num_identified_puts_a_decoy_before_a_target_of_the_same_weight() {
        // given
        let precursors = precursors(&[(1.0, false), (1.0, true)]);

        // when / then
        assert_eq!(num_identified(precursors, 0.5), 0);
    }
}

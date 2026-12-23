//! Decoys whose residues are drawn from the amino acid composition of the targets.
//!
//! One or two inner residues of a target are replaced. A replacement is drawn with the frequency that the
//! amino acid has at the inner positions of the target sequences, so the decoys keep the composition of the
//! targets, while the fixed map of the DIA-NN decoys makes most of the replaced residues leucine.
//!
//! alphabase does not have this scheme. The decoy of a sequence depends on the sequence and the composition
//! only, not on the order of the targets or the number of threads.

use super::Targets;
use std::collections::HashSet;

/// The amino acids that are replaced and drawn. The order decides which one a draw selects.
///
/// Not among them: K, R and H set the charge and the fragmentation, P shapes the fragmentation, and C has the
/// fixed modification.
const REPLACEABLE_AAS: &[u8; 15] = b"ADEFGILMNQSTVWY";

/// Replacements that are not drawn: the fragments of I and L are the same, N to D and Q to E are the mass
/// shift of a deamidation.
const EXCLUDED_REPLACEMENTS: [(u8, u8); 6] = [
    (b'I', b'L'),
    (b'L', b'I'),
    (b'N', b'D'),
    (b'D', b'N'),
    (b'Q', b'E'),
    (b'E', b'Q'),
];

/// Sequences of up to this length get one replacement, sequences of `MIN_TWO_SITE_LENGTH` or more get two, and
/// the share with two rises linearly in between. Two replacements change more of a short peptide than of a long one.
const MAX_SINGLE_SITE_LENGTH: usize = 10;
const MIN_TWO_SITE_LENGTH: usize = 20;

/// The amino acids that may replace one amino acid, with their cumulative probabilities.
#[derive(Clone, Debug, Default)]
struct Replacements {
    amino_acids: Vec<u8>,
    cumulative: Vec<f64>,
}

/// The replacements of each amino acid of `REPLACEABLE_AAS`, for one set of targets.
#[derive(Clone, Debug)]
pub struct CompositionDecoys {
    replacements: Vec<Replacements>,
}

impl CompositionDecoys {
    /// Counts the amino acids at the inner positions of the distinct sequences of `targets`.
    pub fn fit(targets: &Targets) -> Self {
        let sequences: HashSet<&[u8]> = (0..targets.len()).map(|i| targets.sequence(i)).collect();
        let mut composition = [0u64; REPLACEABLE_AAS.len()];
        for sequence in sequences.into_iter().filter(|s| s.len() > 2) {
            for amino_acid in &sequence[1..sequence.len() - 1] {
                if let Some(i) = index_of(*amino_acid) {
                    composition[i] += 1;
                }
            }
        }
        Self::from_composition(&composition)
    }

    fn from_composition(composition: &[u64; REPLACEABLE_AAS.len()]) -> Self {
        let replacements = REPLACEABLE_AAS
            .iter()
            .map(|&original| {
                let mut replacements = Replacements::default();
                let mut total = 0.0;
                for (&amino_acid, &count) in REPLACEABLE_AAS.iter().zip(composition) {
                    if count > 0
                        && amino_acid != original
                        && !EXCLUDED_REPLACEMENTS.contains(&(original, amino_acid))
                    {
                        total += count as f64;
                        replacements.amino_acids.push(amino_acid);
                        replacements.cumulative.push(total);
                    }
                }
                replacements.cumulative.iter_mut().for_each(|c| *c /= total);
                replacements
            })
            .collect();
        Self { replacements }
    }

    fn replacements(&self, amino_acid: u8) -> Option<&Replacements> {
        index_of(amino_acid)
            .map(|i| &self.replacements[i])
            .filter(|r| !r.amino_acids.is_empty())
    }

    /// Returns the decoy of `sequence`, or `None` if no inner residue can be replaced.
    ///
    /// The sites are the third and the third-to-last residue. A residue that cannot be replaced moves its site
    /// inwards. The second and the second-to-last residue are used only if there is no site between them. A
    /// single replacement is at the last site, where it shifts all y ions except the shortest two.
    pub fn decoy(&self, sequence: &[u8]) -> Option<Vec<u8>> {
        let n = sequence.len();
        let is_site = |&i: &usize| self.replacements(sequence[i]).is_some();
        let sites = |offset: usize| {
            let mut inner = offset..n.saturating_sub(offset);
            let first = inner.find(is_site)?;
            Some((first, inner.rfind(is_site).unwrap_or(first)))
        };
        let (first, last) = sites(2).or_else(|| sites(1))?;

        let [two_sites_draw, first_draw, _, last_draw] = uniform_draws(sequence);
        let share_two_sites = (n as f64 - MAX_SINGLE_SITE_LENGTH as f64)
            / (MIN_TWO_SITE_LENGTH - MAX_SINGLE_SITE_LENGTH) as f64;
        let mut decoy = sequence.to_vec();
        // the draw of a single replacement is `first_draw`, also if it is at the last site
        if two_sites_draw < share_two_sites {
            decoy[first] = self.draw(sequence[first], first_draw);
            if last > first {
                decoy[last] = self.draw(sequence[last], last_draw);
            }
        } else {
            decoy[last] = self.draw(sequence[last], first_draw);
        }
        Some(decoy)
    }

    fn draw(&self, amino_acid: u8, uniform: f64) -> u8 {
        let replacements = self
            .replacements(amino_acid)
            .expect("a site has an amino acid that can be replaced");
        let i = replacements.cumulative.partition_point(|&c| c <= uniform);
        replacements.amino_acids[i.min(replacements.amino_acids.len() - 1)]
    }
}

fn index_of(amino_acid: u8) -> Option<usize> {
    REPLACEABLE_AAS.iter().position(|&aa| aa == amino_acid)
}

/// Four numbers in [0, 1) that depend on `sequence` only: a polynomial hash, mixed by splitmix64.
fn uniform_draws(sequence: &[u8]) -> [f64; 4] {
    const HASH_BASE: u64 = 0x0000_0100_0000_01B3;
    let (mut hash, mut power) = (0u64, 1u64);
    for &amino_acid in sequence {
        power = power.wrapping_mul(HASH_BASE);
        hash = hash.wrapping_add(u64::from(amino_acid).wrapping_mul(power));
    }
    let mut state = hash ^ splitmix64(0);
    [(); 4].map(|()| {
        state = splitmix64(state);
        (state >> 11) as f64 / (1u64 << 53) as f64
    })
}

fn splitmix64(value: u64) -> u64 {
    let mut z = value.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

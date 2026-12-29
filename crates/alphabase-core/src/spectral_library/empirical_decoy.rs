//! Decoys whose residues are drawn from the amino acid composition of the library.
//!
//! One or two inner residues of a target are replaced. A replacement is drawn with the frequency that it has at
//! the inner positions of the target sequences, so the decoys keep the composition of the targets, while the
//! fixed map of the DIA-NN decoys makes most of the replaced residues leucine.
//!
//! alphabase does not have this scheme. The decoy of a sequence depends on the sequence and on the composition,
//! so a part of a library has other decoys than the whole library.

use super::Targets;
use rayon::prelude::*;

/// The amino acids that are replaced and drawn. The order decides which one a draw selects.
///
/// Not among them: K, R and H set the charge and the fragmentation, P shapes the fragmentation, and C has the
/// fixed modification.
const REPLACEABLE: &[u8; 15] = b"ADEFGILMNQSTVWY";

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

/// The amino acids that may replace one amino acid, with their cumulative counts.
struct Replacements {
    amino_acids: Vec<u8>,
    cumulative: Vec<u64>,
}

impl Replacements {
    fn new(original: u8, counts: &[u64; 256]) -> Self {
        let mut total = 0;
        let (amino_acids, cumulative) = REPLACEABLE
            .iter()
            .filter(|&&amino_acid| {
                amino_acid != original
                    && counts[amino_acid as usize] > 0
                    && !EXCLUDED_REPLACEMENTS.contains(&(original, amino_acid))
            })
            .map(|&amino_acid| {
                total += counts[amino_acid as usize];
                (amino_acid, total)
            })
            .unzip();
        Self {
            amino_acids,
            cumulative,
        }
    }

    fn draw(&self, uniform: f64) -> u8 {
        let total = self.cumulative[self.cumulative.len() - 1] as f64;
        let i = self
            .cumulative
            .partition_point(|&c| c as f64 / total <= uniform);
        self.amino_acids[i]
    }
}

/// Counts the inner residues, which are all but the first and the last one, of the sequences of `targets`.
///
/// A sequence is counted once. Otherwise M would be drawn too often, because a peptide with M has more
/// precursors, those with oxidations.
pub fn inner_residue_counts(targets: &Targets) -> [u64; 256] {
    let mut sequences: Vec<&[u8]> = (0..targets.len()).map(|i| targets.sequence(i)).collect();
    sequences.par_sort_unstable();
    sequences.dedup();
    let mut counts = [0; 256];
    for sequence in sequences {
        let inner = sequence.get(1..sequence.len().saturating_sub(1));
        for &amino_acid in inner.unwrap_or_default() {
            counts[amino_acid as usize] += 1;
        }
    }
    counts
}

/// Makes the decoys of one library.
pub struct EmpiricalDecoys {
    /// The replacements of each amino acid of `REPLACEABLE`, in its order
    replacements: Vec<Replacements>,
}

impl EmpiricalDecoys {
    /// `counts` holds the number of each amino acid, by its ASCII code.
    pub fn new(counts: &[u64; 256]) -> Self {
        Self {
            replacements: REPLACEABLE
                .iter()
                .map(|&original| Replacements::new(original, counts))
                .collect(),
        }
    }

    /// The replacements of `amino_acid`, or `None` if it is not replaced, or if the library has no replacement.
    fn replacements(&self, amino_acid: u8) -> Option<&Replacements> {
        let i = REPLACEABLE.iter().position(|&r| r == amino_acid)?;
        Some(&self.replacements[i]).filter(|r| !r.amino_acids.is_empty())
    }

    /// Returns the decoy of `sequence`, which is `sequence` itself if no inner residue can be replaced.
    ///
    /// The sites are the third and the third-to-last residue. A residue that cannot be replaced moves its site
    /// inwards. The second and the second-to-last residue are used only if there is no site between them. A
    /// single replacement is at the last site, where it shifts all y ions except the shortest two.
    pub fn decoy(&self, sequence: &[u8]) -> Vec<u8> {
        let n = sequence.len();
        let mut decoy = sequence.to_vec();
        let is_site = |&i: &usize| self.replacements(sequence[i]).is_some();
        let sites = |offset: usize| {
            let mut inner = offset..n.saturating_sub(offset);
            let first = inner.find(is_site)?;
            Some((first, inner.rfind(is_site).unwrap_or(first)))
        };
        let Some((first, last)) = sites(2).or_else(|| sites(1)) else {
            return decoy;
        };
        let mut replace = |site: usize, uniform: f64| {
            if let Some(replacements) = self.replacements(sequence[site]) {
                decoy[site] = replacements.draw(uniform);
            }
        };

        // The third number is not used. Without it, the last site would get other replacements than in the
        // libraries that the scheme was tested with.
        let [two_sites_draw, first_draw, _, last_draw] = uniform_draws(sequence);
        let share_two_sites = (n as f64 - MAX_SINGLE_SITE_LENGTH as f64)
            / (MIN_TWO_SITE_LENGTH - MAX_SINGLE_SITE_LENGTH) as f64;
        // the draw of a single replacement is `first_draw`, also if it is at the last site
        if two_sites_draw < share_two_sites {
            replace(first, first_draw);
            if last > first {
                replace(last, last_draw);
            }
        } else {
            replace(last, first_draw);
        }
        decoy
    }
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

//! Decoys whose residues are drawn from the amino acid composition of human tryptic peptides.
//!
//! One or two inner residues of a target are replaced. A replacement is drawn with the frequency in
//! `COMPOSITION`, so the decoys keep the composition of the targets, while the fixed map of the DIA-NN decoys
//! makes most of the replaced residues leucine.
//!
//! alphabase does not have this scheme. The decoy of a sequence depends on the sequence only, so a part of a
//! library, as in the second search of match between runs, has the decoys of the whole library.

use std::sync::LazyLock;

/// The amino acids that are replaced and drawn, with how often each is an inner residue (not the first or the
/// last one) of human tryptic peptides. The order decides which one a draw selects.
///
/// Provisional: the counts are to be replaced by a table for general use. They are from the 1,416,275 distinct
/// target sequences of one library: human Swiss-Prot with isoforms (June 2023), trypsin, 7 to 30 residues,
/// charge 1 to 4, precursor m/z 380 to 980, predicted by alphaDIA 2.7.0. A change of the table changes the decoys.
///
/// Not among them: K, R and H set the charge and the fragmentation, P shapes the fragmentation, and C has the
/// fixed modification.
const COMPOSITION: [(u8, u32); 15] = [
    (b'A', 1_357_303),
    (b'D', 945_253),
    (b'E', 1_448_939),
    (b'F', 715_985),
    (b'G', 1_265_531),
    (b'I', 850_907),
    (b'L', 1_983_422),
    (b'M', 381_292),
    (b'N', 710_784),
    (b'Q', 957_927),
    (b'S', 1_623_282),
    (b'T', 1_023_470),
    (b'V', 1_166_795),
    (b'W', 246_259),
    (b'Y', 515_790),
];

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
struct Replacements {
    amino_acids: Vec<u8>,
    cumulative: Vec<f64>,
}

impl Replacements {
    fn new(original: u8) -> Self {
        let allowed = COMPOSITION.iter().filter(|(amino_acid, _)| {
            *amino_acid != original && !EXCLUDED_REPLACEMENTS.contains(&(original, *amino_acid))
        });
        let mut total = 0.0;
        let (amino_acids, mut cumulative): (Vec<u8>, Vec<f64>) = allowed
            .map(|&(amino_acid, count)| {
                total += f64::from(count);
                (amino_acid, total)
            })
            .unzip();
        cumulative.iter_mut().for_each(|c| *c /= total);
        Self {
            amino_acids,
            cumulative,
        }
    }

    fn draw(&self, uniform: f64) -> u8 {
        let i = self.cumulative.partition_point(|&c| c <= uniform);
        self.amino_acids[i.min(self.amino_acids.len() - 1)]
    }
}

/// The replacements of each amino acid of `COMPOSITION`, in its order.
static REPLACEMENTS: LazyLock<Vec<Replacements>> = LazyLock::new(|| {
    COMPOSITION
        .iter()
        .map(|&(original, _)| Replacements::new(original))
        .collect()
});

/// The replacements of `amino_acid`, or `None` if it is not replaced.
fn replacements(amino_acid: u8) -> Option<&'static Replacements> {
    COMPOSITION
        .iter()
        .position(|&(replaceable, _)| replaceable == amino_acid)
        .map(|i| &REPLACEMENTS[i])
}

/// Returns the decoy of `sequence`, which is `sequence` itself if no inner residue can be replaced.
///
/// The sites are the third and the third-to-last residue. A residue that cannot be replaced moves its site
/// inwards. The second and the second-to-last residue are used only if there is no site between them. A
/// single replacement is at the last site, where it shifts all y ions except the shortest two.
pub fn composition_decoy(sequence: &[u8]) -> Vec<u8> {
    let n = sequence.len();
    let mut decoy = sequence.to_vec();
    let is_site = |&i: &usize| replacements(sequence[i]).is_some();
    let sites = |offset: usize| {
        let mut inner = offset..n.saturating_sub(offset);
        let first = inner.find(is_site)?;
        Some((first, inner.rfind(is_site).unwrap_or(first)))
    };
    let Some((first, last)) = sites(2).or_else(|| sites(1)) else {
        return decoy;
    };
    let mut replace = |site: usize, uniform: f64| {
        if let Some(replacements) = replacements(sequence[site]) {
            decoy[site] = replacements.draw(uniform);
        }
    };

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

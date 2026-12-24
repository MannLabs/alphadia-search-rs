//! The peptides of the library, and the codes of their residues.

pub const AMINO_ACIDS: &[u8; 20] = b"ACDEFGHIKLMNPQRSTVWY";
/// The code of an unknown amino acid, or of a position outside of the sequence.
pub const NO_RESIDUE: u8 = AMINO_ACIDS.len() as u8;

/// The code of each ASCII character: the index in `AMINO_ACIDS`, or `NO_RESIDUE`.
pub const RESIDUE_CODES: [u8; 256] = {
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
pub struct Peptide<'a> {
    pub sequence: &'a [u8],
    pub num_oxidations: u8,
    pub num_acetylations: u8,
}

impl<'a> Peptides<'a> {
    pub fn len(&self) -> usize {
        self.naa.len()
    }

    pub fn get(&self, i: usize) -> Peptide<'a> {
        Peptide {
            sequence: &self.sequences[i * self.sequence_width..][..self.naa[i] as usize],
            num_oxidations: self.num_oxidations[i],
            num_acetylations: self.num_acetylations[i],
        }
    }

    pub fn validate(&self) -> Result<(), String> {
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

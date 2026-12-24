//! Mirrors `alphabase.spectral_library.decoy`, compared with alphabase 1.11.0, and adds the scheme of
//! `empirical_decoy`.

use super::empirical_decoy::{inner_residue_counts, EmpiricalDecoys};
use super::Targets;
use crate::peptide::mass_calc::{MassConstants, ModificationPatterns};
use crate::peptide::precursor::precursor_mz;
use rayon::prelude::*;
use std::collections::HashSet;

/// A decoy scheme, with the names of the alphabase decoy registry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecoyType {
    /// `PseudoReverseDecoyGenerator`: the sequence without its last amino acid is reversed.
    PseudoReverse,
    /// `DIANNDecoyGenerator`: the second and the second-to-last amino acids are mutated.
    Diann,
    /// `DIANNKeepProlineDecoyGenerator`
    DiannKeepProline,
    /// `DIANNInnerDecoyGenerator`
    DiannInner,
    /// Inner amino acids are replaced by draws from the composition of the targets, see `empirical_decoy`.
    Empirical,
}

impl DecoyType {
    /// Returns the decoy scheme with the name that alphabase registers, or `Err` for an unknown name.
    pub fn parse(name: &str) -> Result<Self, String> {
        match name.to_lowercase().as_str() {
            "pseudo_reverse" => Ok(Self::PseudoReverse),
            "diann" => Ok(Self::Diann),
            "diann_keep_proline" => Ok(Self::DiannKeepProline),
            "diann_inner" => Ok(Self::DiannInner),
            "empirical" => Ok(Self::Empirical),
            _ => Err(format!("Unknown decoy type '{name}'")),
        }
    }

    /// Whether a decoy that is a target up to I and L is removed. alphabase compares the sequences as they are.
    fn equates_isoleucine_and_leucine(self) -> bool {
        self == Self::Empirical
    }
}

/// Makes the decoys of one library.
pub struct DecoyGenerator {
    decoy_type: DecoyType,
    empirical: EmpiricalDecoys,
}

impl DecoyGenerator {
    /// `targets` are all targets of the library, because empirical decoys depend on them.
    pub fn new(targets: &Targets, decoy_type: DecoyType) -> Self {
        // the other schemes do not use the counts
        let counts = match decoy_type {
            DecoyType::Empirical => inner_residue_counts(targets),
            _ => [0; 256],
        };
        Self {
            decoy_type,
            empirical: EmpiricalDecoys::new(&counts),
        }
    }

    /// Returns the decoy of `sequence`, which has the same length.
    ///
    /// Returns `Err` if `sequence` has fewer than 4 amino acids, because some alphabase decoys of shorter
    /// sequences have another length, or if a DIA-NN scheme has no mutation for an amino acid.
    pub fn decoy(&self, sequence: &[u8]) -> Result<Vec<u8>, String> {
        let n = sequence.len();
        if n < MIN_DECOY_LENGTH {
            return Err(format!(
                "The sequence '{}' is shorter than {MIN_DECOY_LENGTH} amino acids",
                String::from_utf8_lossy(sequence)
            ));
        }
        let mut decoy = sequence.to_vec();
        match self.decoy_type {
            DecoyType::PseudoReverse => decoy[..n - 1].reverse(),
            DecoyType::Diann => diann_mutate(sequence, &mut decoy, 1, n - 2)?,
            DecoyType::DiannKeepProline => keep_proline(sequence, &mut decoy)?,
            DecoyType::DiannInner => {
                if n < 7 {
                    keep_proline(sequence, &mut decoy)?;
                } else {
                    let (mut first, mut second) = (2, n - 3);
                    if sequence[second] == b'P' {
                        second -= 1;
                    }
                    if sequence[first] == b'P' && first + 1 < second {
                        first += 1;
                    }
                    diann_mutate(sequence, &mut decoy, first, second)?;
                }
            }
            DecoyType::Empirical => return Ok(self.empirical.decoy(sequence)),
        }
        Ok(decoy)
    }
}

/// The sequences of the targets, to remove the decoys that are a target.
struct TargetSequences {
    sequences: HashSet<Vec<u8>>,
    decoy_type: DecoyType,
}

impl TargetSequences {
    fn new(targets: &Targets, decoy_type: DecoyType) -> Self {
        let sequences = (0..targets.len())
            .map(|i| Self::comparable(targets.sequence(i), decoy_type))
            .collect();
        Self {
            sequences,
            decoy_type,
        }
    }

    fn contains(&self, decoy: &[u8]) -> bool {
        self.sequences
            .contains(&Self::comparable(decoy, self.decoy_type))
    }

    fn comparable(sequence: &[u8], decoy_type: DecoyType) -> Vec<u8> {
        if decoy_type.equates_isoleucine_and_leucine() {
            isoleucine_as_leucine(sequence)
        } else {
            sequence.to_vec()
        }
    }
}

/// The decoy sequence of each target, in rows as `Targets::sequences`, and whether the decoy is kept, see
/// `decoy_precursors`.
pub fn decoy_sequences(
    targets: &Targets,
    decoy_type: DecoyType,
) -> Result<(Vec<u8>, Vec<bool>), String> {
    let target_sequences = TargetSequences::new(targets, decoy_type);
    let generator = DecoyGenerator::new(targets, decoy_type);
    let mut sequences = vec![0u8; targets.sequences.len()];
    let keep = sequences
        .par_chunks_mut(targets.sequence_width.max(1))
        .enumerate()
        .map(|(i, row)| {
            let decoy = generator.decoy(targets.sequence(i))?;
            row[..decoy.len()].copy_from_slice(&decoy);
            Ok(!target_sequences.contains(&decoy))
        })
        .collect::<Result<_, String>>()?;
    Ok((sequences, keep))
}

fn isoleucine_as_leucine(sequence: &[u8]) -> Vec<u8> {
    let equate = |&aa: &u8| if aa == b'I' { b'L' } else { aa };
    sequence.iter().map(equate).collect()
}

/// The shortest sequence that `DecoyGenerator::decoy` takes.
pub const MIN_DECOY_LENGTH: usize = 4;

/// The amino acids that the DIA-NN decoys mutate, and the amino acids they become.
const RAW_AAS: &[u8] = b"GAVLIFMPWSCTYHKRQENDBJOUXZsty";
const MUTATED_AAS: &[u8] = b"LLLVVLLLLTSSSSLLNDQEVVVVVVtss";

fn mutate(amino_acid: u8) -> Result<u8, String> {
    RAW_AAS
        .iter()
        .position(|&raw| raw == amino_acid)
        .map(|i| MUTATED_AAS[i])
        .ok_or_else(|| {
            format!(
                "The amino acid '{}' has no DIA-NN decoy mutation",
                amino_acid as char
            )
        })
}

/// Mutates the amino acids `first` and `second` of `sequence` into `decoy`.
fn diann_mutate(
    sequence: &[u8],
    decoy: &mut [u8],
    first: usize,
    second: usize,
) -> Result<(), String> {
    decoy[first] = mutate(sequence[first])?;
    decoy[second] = mutate(sequence[second])?;
    Ok(())
}

/// `DIANNKeepProlineDecoyGenerator`: a proline before the C-terminal amino acid is kept, and the amino acid
/// before it is mutated instead.
fn keep_proline(sequence: &[u8], decoy: &mut [u8]) -> Result<(), String> {
    let n = sequence.len();
    if n < 5 || sequence[n - 2] != b'P' {
        diann_mutate(sequence, decoy, 1, n - 2)
    } else {
        diann_mutate(sequence, decoy, 1, n - 3)
    }
}

/// For each target, whether its decoy is kept, and the precursor m/z of the decoy.
///
/// The decoy of a target is removed if its sequence is the sequence of a target, as alphabase
/// `SpecLibDecoy._remove_target_seqs` does. The m/z is that of `update_precursor_mz`, also for a decoy
/// that is removed.
pub fn decoy_precursors(
    targets: &Targets,
    patterns: &ModificationPatterns,
    constants: &MassConstants,
    decoy_type: DecoyType,
) -> Result<(Vec<bool>, Vec<f64>), String> {
    patterns.validate()?;
    targets.validate(patterns)?;
    let target_sequences = TargetSequences::new(targets, decoy_type);
    let generator = DecoyGenerator::new(targets, decoy_type);
    let decoys: Vec<(bool, f64)> = (0..targets.len())
        .into_par_iter()
        .map(|i| {
            let decoy = generator.decoy(targets.sequence(i))?;
            let mz = precursor_mz(
                &decoy,
                targets.charge[i],
                patterns,
                targets.modification[i] as usize,
                constants,
            )?;
            Ok((!target_sequences.contains(&decoy), mz))
        })
        .collect::<Result<_, String>>()?;
    Ok(decoys.into_iter().unzip())
}

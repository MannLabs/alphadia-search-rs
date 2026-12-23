use super::decoy::{decoy_precursors, decoy_sequences, DecoyType};
use super::flat::{flatten, DenseFragments, FlatPrecursors, FlattenParameters};
use super::Targets;
use crate::peptide::fragment::fragment_mz;
use crate::test_fixtures::{b_z1, constants, no_modifications, targets, y_z1, G, K, L, V};

#[test]
fn test_diann_decoy_mutates_the_second_and_the_second_to_last_amino_acid() {
    // Given: a target sequence
    let sequence = b"GAKLK";

    // When: the DIA-NN decoy is made
    let decoy = DecoyType::Diann.decoy(sequence).unwrap();

    // Then: A becomes L and L becomes V
    assert_eq!(decoy, b"GLKVK");
}

#[test]
fn test_diann_keep_proline_decoy_keeps_a_proline_before_the_c_terminus() {
    // Given: a sequence with a proline before the C-terminus, and a sequence without
    let with_proline = b"GAKLPK";
    let without_proline = b"GAKLK";

    // When: the decoys are made
    let decoys = [
        DecoyType::DiannKeepProline.decoy(with_proline).unwrap(),
        DecoyType::DiannKeepProline.decoy(without_proline).unwrap(),
    ];

    // Then: the proline stays, and the amino acid before it is mutated
    assert_eq!(decoys[0], b"GLKVPK");
    assert_eq!(decoys[1], b"GLKVK");
}

#[test]
fn test_diann_inner_decoy_mutates_the_third_and_the_third_to_last_amino_acid() {
    // Given: a sequence without proline, and a sequence with a proline at both mutated positions
    let without_proline = b"GAKLAKGK";
    let with_proline = b"GAPLAPGK";

    // When: the decoys are made
    let decoys = [
        DecoyType::DiannInner.decoy(without_proline).unwrap(),
        DecoyType::DiannInner.decoy(with_proline).unwrap(),
    ];

    // Then: a proline moves the mutation to the inside of the sequence
    assert_eq!(decoys[0], b"GALLALGK");
    assert_eq!(decoys[1], b"GAPVLPGK");
}

#[test]
fn test_pseudo_reverse_decoy_reverses_all_but_the_last_amino_acid() {
    // Given: a target sequence
    let sequence = b"GAKLK";

    // When: the pseudo-reverse decoy is made
    let decoy = DecoyType::PseudoReverse.decoy(sequence).unwrap();

    // Then: the sequence without the C-terminal amino acid is reversed
    assert_eq!(decoy, b"LKAGK");
}

#[test]
fn test_decoy_of_a_short_sequence_or_an_unknown_amino_acid_is_an_error() {
    // Given: a sequence of 3 amino acids, an unknown amino acid and an unknown decoy type
    let short_sequence = b"GAK";
    let unknown_amino_acid = b"G!KLK";

    // When: the decoys are made and the decoy type is parsed
    let short = DecoyType::Diann.decoy(short_sequence);
    let unknown = DecoyType::Diann.decoy(unknown_amino_acid);
    let unknown_type = DecoyType::parse("unknown");

    // Then: each is an error
    assert!(short.is_err());
    assert!(unknown.is_err());
    assert!(unknown_type.is_err());
}

#[test]
fn test_decoy_precursors_removes_decoys_with_a_target_sequence() {
    // Given: GLKVK is the decoy of GAKLK, and a target
    let t = targets(b"GAKLKGLKVK", &[5, 5], &[2, 3], &[0, 0]);
    let c = constants();

    // When: the decoy precursors are made
    let (keep, mz) = decoy_precursors(&t, &no_modifications(), &c, DecoyType::Diann).unwrap();

    // Then: the decoy of GAKLK is removed. Its m/z is that of GLKVK.
    assert_eq!(keep, [false, true]);
    let mass = -0.0 + G + L + K + V + K + c.h2o + 0.0;
    assert_eq!(mz[0], mass / 2.0 + c.proton);
}

#[test]
fn test_flatten_keeps_the_top_k_fragments_and_counts_equal_fragments_of_the_elution_group() {
    // Given: two targets of one elution group with the same sequence and the charges 2 and 3, and their
    // decoys. Each target has 4 rows of the types b_z1 and y_z1.
    let t = targets(b"GAKLKGAKLK", &[5, 5], &[2, 3], &[0, 0]);
    let types = [b_z1(), y_z1()];
    let c = constants();
    let (mut masses, mut row_mz) = (Vec::new(), Vec::new());
    fragment_mz(
        b"GAKLK",
        2,
        &no_modifications(),
        0,
        &types,
        &c,
        &mut masses,
        &mut row_mz,
    )
    .unwrap();
    let mz = [row_mz.clone(), row_mz.clone()].concat();
    let intensity: Vec<f32> = [0.1, 0.9, 0.5, 0.0, 0.3, 0.7, 0.2, 0.6].repeat(2);
    let dense = DenseFragments {
        mz: &mz,
        intensity: &intensity,
        num_types: 2,
        frag_start_idx: &[0, 4],
        frag_stop_idx: &[4, 8],
    };
    let precursors = FlatPrecursors {
        source: &[0, 1, 1, 0],
        decoy: &[0, 1, 0, 1],
        elution_group_idx: &[7, 7, 7, 7],
    };
    let parameters = FlattenParameters {
        top_k: 3,
        min_fragment_intensity: 0.05,
        decoy_type: DecoyType::Diann,
    };

    // When: the library is flattened with the 3 most intense fragments
    let flat = flatten(
        &precursors,
        &t,
        &no_modifications(),
        &types,
        &dense,
        &c,
        parameters,
    )
    .unwrap();

    // Then: the targets come first, each with its 3 most intense fragments in dense order
    assert_eq!(flat.flat_frag_start_idx, [0, 9, 3, 6]);
    assert_eq!(flat.flat_frag_stop_idx, [3, 12, 6, 9]);
    assert_eq!(flat.intensity[..3], [0.9, 0.7, 0.6]);
    assert_eq!(flat.position[..3], [0, 2, 3]);
    assert_eq!(flat.number[..3], [4, 2, 1]);
    assert_eq!(flat.fragment_type[..3], [b'y', b'y', b'y']);
    assert_eq!(flat.mz[..3], [mz[1], mz[5], mz[7]]);
    // the two targets have the same fragments, and so have the two decoys
    assert_eq!(flat.cardinality, [2; 12]);
    // the decoy fragments are those of the decoy sequence
    fragment_mz(
        b"GLKVK",
        2,
        &no_modifications(),
        0,
        &types,
        &c,
        &mut masses,
        &mut row_mz,
    )
    .unwrap();
    assert_eq!(flat.mz[6..9], [row_mz[1], row_mz[5], row_mz[7]]);
}

#[test]
fn test_flatten_of_unsorted_elution_groups_is_an_error() {
    // Given: two precursors with the elution groups 2 and 1
    let t = targets(b"GAKLK", &[5], &[2], &[0]);
    let dense = DenseFragments {
        mz: &[1.0; 4],
        intensity: &[1.0; 4],
        num_types: 1,
        frag_start_idx: &[0],
        frag_stop_idx: &[4],
    };
    let precursors = FlatPrecursors {
        source: &[0, 0],
        decoy: &[0, 1],
        elution_group_idx: &[2, 1],
    };
    let parameters = FlattenParameters {
        top_k: 3,
        min_fragment_intensity: 0.0,
        decoy_type: DecoyType::Diann,
    };

    // When: the library is flattened
    let result = flatten(
        &precursors,
        &t,
        &no_modifications(),
        &[b_z1()],
        &dense,
        &constants(),
        parameters,
    );

    // Then: the order of the elution groups is an error
    assert!(result.is_err());
}

/// The sequences as the rows of `Targets::sequences`, their width and their lengths.
fn sequence_rows(sequences: &[&str]) -> (Vec<u8>, usize, Vec<u8>) {
    let width = sequences.iter().map(|s| s.len()).max().unwrap();
    let mut rows = vec![0; sequences.len() * width];
    for (row, sequence) in rows.chunks_mut(width).zip(sequences) {
        row[..sequence.len()].copy_from_slice(sequence.as_bytes());
    }
    (
        rows,
        width,
        sequences.iter().map(|s| s.len() as u8).collect(),
    )
}

/// The composition decoys of `sequences`, and whether each is kept.
fn composition_decoys(sequences: &[&str]) -> (Vec<String>, Vec<bool>) {
    let (rows, sequence_width, naa) = sequence_rows(sequences);
    let zeros = vec![0; sequences.len()];
    let charge = vec![2; sequences.len()];
    let t = Targets {
        sequences: &rows,
        sequence_width,
        naa: &naa,
        charge: &charge,
        modification: &zeros,
    };
    let decoy_type = DecoyType::parse("proteome_inner_keep_krh_by_length").unwrap();
    let (decoys, keep) = decoy_sequences(&t, decoy_type).unwrap();
    let decoys = decoys
        .chunks(sequence_width)
        .map(|row| String::from_utf8(row.iter().copied().filter(|&aa| aa > 0).collect()).unwrap())
        .collect();
    let (keep_precursor, _) =
        decoy_precursors(&t, &no_modifications(), &constants(), decoy_type).unwrap();
    assert_eq!(keep, keep_precursor);
    (decoys, keep)
}

#[test]
fn test_composition_decoys_are_those_of_the_reference() {
    // Given: targets and decoys of the library that was used to test the scheme, made by an alphabase branch
    let reference: Vec<Vec<&str>> = include_str!("composition_decoy_reference.tsv")
        .lines()
        .map(|line| line.split('\t').collect())
        .collect();
    let targets: Vec<&str> = reference.iter().map(|row| row[0]).collect();

    // When: the decoys are made
    let (decoys, keep) = composition_decoys(&targets);

    // Then: the sequences are the same, and no decoy is a target
    for (row, decoy) in reference.iter().zip(&decoys) {
        assert_eq!(decoy, row[1], "decoy of {}", row[0]);
    }
    assert!(keep.iter().all(|&keep| keep));
}

#[test]
fn test_composition_decoys_do_not_depend_on_the_other_targets() {
    // Given: targets, and a part of them
    let targets = ["AEDFGHIK", "SVTLNGAEDWYIMQFSTAGR", "LLGDFFR", "TPEPTIDEPK"];

    // When: the decoys are made
    let (all, _) = composition_decoys(&targets);
    let (part, _) = composition_decoys(&targets[1..3]);

    // Then: the part has the same decoys
    assert_eq!(part, all[1..3]);
}

#[test]
fn test_composition_decoy_that_is_a_target_up_to_leucine_and_isoleucine_is_removed() {
    // Given: a target, and its decoy with I and L exchanged as another target
    let target = "LLGDFFR";
    let decoy = composition_decoys(&[target]).0.remove(0);
    let exchanged = decoy.replace('L', "I");
    assert_ne!(exchanged, decoy);

    // When: the decoys are made
    let (_, keep) = composition_decoys(&[target, &exchanged]);

    // Then: the decoy of the target is removed
    assert!(!keep[0]);
}

#[test]
fn test_composition_decoys_replace_neither_basic_residues_nor_proline_nor_cysteine() {
    // Given: a target without a residue that can be replaced, and others
    let targets = ["AKRHPCKR", "AEDFGHIK", "LLGDFFR"];

    // When: the decoys are made
    let (decoys, keep) = composition_decoys(&targets);

    // Then: it has no decoy, and the others have one replacement
    assert_eq!(decoys[0], targets[0]);
    assert_eq!(keep, [false, true, true]);
    for (target, decoy) in targets.iter().zip(&decoys).skip(1) {
        let changed: Vec<usize> = (0..target.len())
            .filter(|&i| target.as_bytes()[i] != decoy.as_bytes()[i])
            .collect();
        assert_eq!(changed.len(), 1);
    }
}

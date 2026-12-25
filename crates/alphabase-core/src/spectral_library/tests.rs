use super::decoy::{decoy_precursors, decoy_sequences, DecoyGenerator, DecoyType};
use super::empirical_decoy::EmpiricalDecoys;
use super::flat::{flatten, DenseFragments, FlatPrecursors, FlattenParameters};
use super::Targets;
use crate::peptide::fragment::fragment_mz;
use crate::test_fixtures::{b_z1, constants, no_modifications, targets, y_z1, G, K, L, V};

/// The decoy of `sequence`, which is the only target.
fn decoy_of(decoy_type: DecoyType, sequence: &[u8]) -> Result<Vec<u8>, String> {
    let naa = [sequence.len() as u8];
    let t = Targets {
        sequences: sequence,
        sequence_width: sequence.len(),
        naa: &naa,
        charge: &[2],
        modification: &[0],
    };
    DecoyGenerator::new(&t, decoy_type).decoy(sequence)
}

#[test]
fn test_diann_decoy_mutates_the_second_and_the_second_to_last_amino_acid() {
    // Given: a target sequence
    let sequence = b"GAKLK";

    // When: the DIA-NN decoy is made
    let decoy = decoy_of(DecoyType::Diann, sequence).unwrap();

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
        decoy_of(DecoyType::DiannKeepProline, with_proline).unwrap(),
        decoy_of(DecoyType::DiannKeepProline, without_proline).unwrap(),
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
        decoy_of(DecoyType::DiannInner, without_proline).unwrap(),
        decoy_of(DecoyType::DiannInner, with_proline).unwrap(),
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
    let decoy = decoy_of(DecoyType::PseudoReverse, sequence).unwrap();

    // Then: the sequence without the C-terminal amino acid is reversed
    assert_eq!(decoy, b"LKAGK");
}

#[test]
fn test_decoy_of_a_short_sequence_or_an_unknown_amino_acid_is_an_error() {
    // Given: a sequence of 3 amino acids, an unknown amino acid and an unknown decoy type
    let short_sequence = b"GAK";
    let unknown_amino_acid = b"G!KLK";

    // When: the decoys are made and the decoy type is parsed
    let short = decoy_of(DecoyType::Diann, short_sequence);
    let unknown = decoy_of(DecoyType::Diann, unknown_amino_acid);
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

/// The empirical decoys of `sequences`, and whether each is kept.
fn empirical_decoys(sequences: &[&str]) -> (Vec<String>, Vec<bool>) {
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
    let decoy_type = DecoyType::parse("empirical").unwrap();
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

/// Counts of each amino acid that is replaced, at the inner positions of the library of the reference decoys.
const REFERENCE_COUNTS: [(u8, u64); 15] = [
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

/// Targets of 7 to 30 amino acids and their decoys with `REFERENCE_COUNTS`. Every amino acid that can be replaced is
/// replaced and drawn.
///
/// The values are fixed because the scheme was tested in searches with these decoys, so they must not change. They are
/// from the prototype in Python, `proteome_inner_keep_krh_by_length` of a local alphabase branch (commit 42796b0).
const REFERENCE_DECOYS: [(&str, &str); 25] = [
    ("LSQHCIR", "LSFHCIR"),
    ("SFSAKSLK", "SFSAKTLK"),
    ("IIDTPQFQR", "IIDTPQWQR"),
    ("LGQEATGIVR", "LGQEATGAVR"),
    ("WMPGSVPNHPK", "WMPLSVPEHPK"),
    ("EDKTASCNQWSR", "EDKTASCNQYSR"),
    ("LNESTFDTQITKK", "LNTSTFDTQIIKK"),
    ("TRLQMVCVFVMNR", "TRMQMVCVFVINR"),
    ("GHVCQVVICDQYRK", "GHQCQVVICDQNRK"),
    ("ASPSTGQPPCHPVCR", "ASPSTGQPPCHPWCR"),
    ("PGAAAIGSARGQSTGK", "PGAAAIGSARGQSDGK"),
    ("PGPPEEPPRELESVPSK", "PGPPLEPPRELESDPSK"),
    ("EGDTGSTSGTSSPPAPCR", "EGATGSTSGTSSPPGPCR"),
    ("LVLVNAVYFRGNWDEQFDK", "LVLVNAVYFRGNWDEQSDK"),
    ("AALVPLVAGLVICLVVCIQR", "AAAVPLVAGLVICLVVCSQR"),
    ("IYWGTATTGKPHVAYFVPMSK", "IYLGTATTGKPHVAYFVPASK"),
    ("RDLDPNEVWEIVGELGDGAFGK", "RDADPNEVWEIVGELGDGANGK"),
    ("VNSTLTLECESWAVPPPTIRWYK", "VNVTLTLECESWAVPPPTIRLYK"),
    ("FPEGLITGSLPASCQQALPPGSAR", "FPVGLITGSLPASCQQALPPGDAR"),
    ("REQTVAIQALWAGGAESLQMTFLGR", "REWTVAIQALWAGGAESLQMTFYGR"),
    ("GTITIQDTGIGMTQEELVSNLGTIAR", "GTETIQDTGIGMTQEELVSNLGTNAR"),
    ("LVKAFQYVETHGEVCPANWTPDSPTIK", "LVKTFQYVETHGEVCPANWTPDSPGIK"),
    (
        "ASIFHQQELPDVTEEALNVFVVPGQGDR",
        "ASVFHQQELPDVTEEALNVFVVPGQADR",
    ),
    (
        "PEATEVSPNKGTLSVMEDSAQEIATCNSR",
        "PESTEVSPNKGTLSVMEDSAQEIATCESR",
    ),
    (
        "VAIFGGTHGNELTGVFLVKHWLENGAEIQR",
        "VAMFGGTHGNELTGVFLVKHWLENGAEGQR",
    ),
];

#[test]
fn test_empirical_decoys_are_those_of_the_reference() {
    // Given: the composition of the library that was used to test the scheme
    let mut counts = [0; 256];
    for (amino_acid, count) in REFERENCE_COUNTS {
        counts[amino_acid as usize] = count;
    }
    let decoys = EmpiricalDecoys::new(&counts);

    // When: the decoys of some of its targets are made
    // Then: they are the decoys of the reference
    for (target, expected) in REFERENCE_DECOYS {
        let decoy = decoys.decoy(target.as_bytes());
        assert_eq!(String::from_utf8(decoy).unwrap(), expected, "{target}");
    }
}

#[test]
fn test_empirical_decoys_are_drawn_from_the_inner_residues_of_the_targets() {
    // Given: targets with S and T at the inner positions, and other amino acids at the ends
    let targets = ["ASTSTSTK", "WTTSSTSR", "GSSTTSTK"];

    // When: the decoys are made
    let (decoys, _) = empirical_decoys(&targets);

    // Then: S and T, which are the only ones to draw, replace each other
    for (target, decoy) in targets.iter().zip(&decoys) {
        assert_ne!(decoy, target);
        assert!(decoy[1..7].bytes().all(|aa| aa == b'S' || aa == b'T'));
    }
}

#[test]
fn test_empirical_decoys_do_not_depend_on_the_order_and_the_number_of_the_precursors() {
    // Given: targets, and the same sequences in another order with one of them twice
    let targets = ["AEDFGHIK", "SVTLNGAEDWYIMQFSTAGR", "LLGDFFR"];
    let precursors = [targets[1], targets[0], targets[2], targets[1]];

    // When: the decoys are made
    let (decoys, _) = empirical_decoys(&targets);
    let (precursor_decoys, _) = empirical_decoys(&precursors);

    // Then: each sequence has the same decoy
    let expected = [&decoys[1], &decoys[0], &decoys[2], &decoys[1]];
    assert!(precursor_decoys.iter().eq(expected));
}

#[test]
fn test_empirical_decoy_without_a_possible_replacement_is_not_kept() {
    // Given: I and L, which do not replace each other, as the only inner residues of the library
    let targets = ["AILILILK"];

    // When: the decoys are made
    let (decoys, keep) = empirical_decoys(&targets);

    // Then: the sequence stays, and is removed as a target
    assert_eq!(decoys, targets);
    assert_eq!(keep, [false]);
}

#[test]
fn test_empirical_decoy_that_is_a_target_up_to_leucine_and_isoleucine_is_removed() {
    // Given: S and T are the only residues that can be drawn, and the second target has I for the first L
    let targets = ["LPPPPSPK", "IPPPPTPK"];

    // When: the decoys are made
    let (decoys, keep) = empirical_decoys(&targets);

    // Then: the decoy of the first target is removed
    assert_eq!(decoys[0], "LPPPPTPK");
    assert!(!keep[0]);
}

#[test]
fn test_empirical_decoys_replace_neither_basic_residues_nor_proline_nor_cysteine() {
    // Given: a target without a residue that can be replaced, and others
    let targets = ["AKRHPCKR", "AEDFGHIK", "LLGDFFR"];

    // When: the decoys are made
    let (decoys, keep) = empirical_decoys(&targets);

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

use super::algorithm::{Adaptation, Identification};

const LETTERS: [u8; 6] = *b"ACDEFK";

/// `n` different sequences of 8 residues, padded to 10
fn sequences(n: usize) -> Vec<[u8; 10]> {
    let mut state = 1u64;
    let mut next = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        LETTERS[(state >> 33) as usize % LETTERS.len()]
    };
    (0..n)
        .map(|_| {
            let mut sequence = [0; 10];
            sequence[..8].iter_mut().for_each(|letter| *letter = next());
            sequence
        })
        .collect()
}

/// Seconds that the library is off: 3 per F, -5 for an A at the start
fn error_of(sequence: &[u8]) -> f64 {
    let phenylalanines = sequence.iter().filter(|&&letter| letter == b'F').count() as f64;
    3.0 * phenylalanines - 5.0 * f64::from(sequence[0] == b'A')
}

fn identifications(
    sequences: &[[u8; 10]],
    error: impl Fn(usize) -> f64,
) -> Vec<Identification<'_>> {
    sequences
        .iter()
        .enumerate()
        .map(|(i, sequence)| Identification {
            sequence,
            rt: i as f64,
            residual: error(i),
        })
        .collect()
}

#[test]
fn test_learns_the_error_of_the_sequence() {
    // Given: identifications whose RT error depends on the sequence only
    let sequences = sequences(1000);
    let identifications = identifications(&sequences, |i| error_of(&sequences[i]));

    // When
    let (adaptation, out_of_fold) = Adaptation::fit(&identifications).unwrap();

    // Then: unseen sequences and the identifications without their own fold get their error
    let unseen = adaptation.adapt(b"FAFCDEEK\0\0", 500.0);
    assert!((unseen - 506.0).abs() < 0.5, "{unseen}");
    for (identification, rt) in identifications.iter().zip(&out_of_fold) {
        assert!((rt - identification.rt - identification.residual).abs() < 1.0);
    }
}

#[test]
fn test_the_padding_has_no_effect() {
    let sequences = sequences(500);
    let identifications = identifications(&sequences, |i| error_of(&sequences[i]));
    let (adaptation, _) = Adaptation::fit(&identifications).unwrap();
    let padded = adaptation.adapt(b"FACDEEFK\0\0", 100.0);
    assert_eq!(padded, adaptation.adapt(b"FACDEEFK", 100.0));
}

#[test]
fn test_the_correction_is_not_used_where_it_does_not_hold() {
    // Given: in the last fifth of the run, all peptides elute as calibrated
    let sequences = sequences(1000);
    let error = |i: usize| {
        if i < 800 {
            error_of(&sequences[i])
        } else {
            0.0
        }
    };

    // When
    let (adaptation, _) = Adaptation::fit(&identifications(&sequences, error)).unwrap();

    // Then
    let shift = |rt: f64| adaptation.adapt(b"FFFCDEEK\0\0", rt) - rt;
    assert!(shift(300.0) > 6.0, "{}", shift(300.0));
    assert!(shift(950.0).abs() < 0.5, "{}", shift(950.0));
}

#[test]
fn test_no_adaptation_without_an_effect_of_the_sequence() {
    let sequences = sequences(1000);
    let identifications = identifications(&sequences, |i| (i * 7919 % 101) as f64 - 50.0);
    assert!(Adaptation::fit(&identifications).is_none());
}

#[test]
fn test_no_adaptation_from_a_few_or_no_identifications() {
    assert!(Adaptation::fit(&[]).is_none());
    let sequences = sequences(100);
    let identifications = identifications(&sequences, |i| error_of(&sequences[i]));
    assert!(Adaptation::fit(&identifications).is_none());
}

#[test]
fn test_the_order_of_the_identifications_has_no_effect() {
    let sequences = sequences(500);
    let fit = |reverse: bool| {
        let mut identifications = identifications(&sequences, |i| error_of(&sequences[i]));
        if reverse {
            identifications.reverse();
        }
        let (adaptation, _) = Adaptation::fit(&identifications).unwrap();
        adaptation.adapt(b"FACDEEFK", 100.0)
    };
    assert!((fit(false) - fit(true)).abs() < 1e-9);
}

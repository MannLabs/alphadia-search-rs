use super::sequence::SequenceCorrection;

const LETTERS: [u8; 6] = *b"ACDEFK";

/// `n` different sequences of 8 residues
fn sequences(n: usize) -> Vec<[u8; 8]> {
    let mut state = 1u64;
    let mut next = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        LETTERS[(state >> 33) as usize % LETTERS.len()]
    };
    (0..n)
        .map(|_| {
            let mut sequence = [0; 8];
            sequence.iter_mut().for_each(|letter| *letter = next());
            sequence
        })
        .collect()
}

/// Seconds that the library is off: 3 per F, -5 for an A at the start
fn error_of(sequence: &[u8]) -> f64 {
    let phenylalanines = sequence.iter().filter(|&&letter| letter == b'F').count() as f64;
    3.0 * phenylalanines - 5.0 * f64::from(sequence[0] == b'A')
}

/// Fits the correction of identifications at the RT 0, 1, 2, ... of the curve, which `error` seconds are missing to
fn fit(sequences: &[[u8; 8]], error: impl Fn(usize) -> f64) -> Option<SequenceCorrection> {
    let letters: Vec<&[u8]> = sequences.iter().map(|sequence| &sequence[..]).collect();
    let rt: Vec<f32> = (0..sequences.len()).map(|i| i as f32).collect();
    let observed: Vec<f32> = (0..rt.len()).map(|i| rt[i] + error(i) as f32).collect();
    SequenceCorrection::fit(&letters, &rt, &observed)
}

#[test]
fn test_learns_the_error_of_the_sequence() {
    // Given: identifications whose RT error depends on the sequence only
    let sequences = sequences(1000);

    // When
    let correction = fit(&sequences, |i| error_of(&sequences[i])).unwrap();

    // Then: unseen sequences and the identifications get their error
    let unseen = correction.of(b"FAFCDEEK", 500.0);
    assert!((unseen - 6.0).abs() < 0.5, "{unseen}");
    for (i, sequence) in sequences.iter().enumerate() {
        assert!((correction.of(sequence, i as f64) - error_of(sequence)).abs() < 1.0);
    }
}

#[test]
fn test_an_identification_does_not_learn_its_own_error() {
    // Given: errors of the sequence, and one identification that is off for another reason
    let sequences = sequences(1000);
    let correct = |i: usize| error_of(&sequences[i]);
    let one_wrong = |i: usize| correct(i) + if i == 500 { 10.0 } else { 0.0 };

    // When
    let of = |correction: SequenceCorrection| correction.of(&sequences[500], 1e9);
    let expected = of(fit(&sequences, correct).unwrap());
    let corrected = of(fit(&sequences, one_wrong).unwrap());

    // Then: its correction stays, since it comes from a fit without it
    assert!(
        (corrected - expected).abs() < 1e-3,
        "{corrected} {expected}"
    );
}

#[test]
fn test_the_correction_is_not_used_where_it_does_not_hold() {
    // Given: in the last fifth of the run, the curve is right for all peptides
    let sequences = sequences(1000);
    let error = |i: usize| {
        if i < 800 {
            error_of(&sequences[i])
        } else {
            0.0
        }
    };

    // When
    let correction = fit(&sequences, error).unwrap();

    // Then
    let shift = |rt: f64| correction.of(b"FFFCDEEK", rt);
    assert!(shift(300.0) > 6.0, "{}", shift(300.0));
    assert!(shift(950.0).abs() < 0.5, "{}", shift(950.0));
}

#[test]
fn test_no_correction_without_an_effect_of_the_sequence() {
    let sequences = sequences(1000);

    assert!(fit(&sequences, |i| (i * 7919 % 101) as f64 - 50.0).is_none());
}

#[test]
fn test_no_correction_from_a_few_or_no_identifications() {
    let sequences = sequences(100);

    assert!(fit(&[], |_| 0.0).is_none());
    assert!(fit(&sequences, |i| error_of(&sequences[i])).is_none());
}

#[test]
fn test_the_order_of_the_identifications_has_no_effect() {
    // Given: identifications of which two each have the same RT, with an error that the sequence does not explain fully
    let sequences = sequences(502);
    let fit = |reverse: bool| {
        let mut rows: Vec<(&[u8], f32, f32)> = (0..sequences.len())
            .map(|i| {
                let error = error_of(&sequences[i]) + (i * 7919 % 101) as f64 / 20.0;
                let rt = i.div_ceil(2) as f32;
                (&sequences[i][..], rt, rt + error as f32)
            })
            .collect();
        if reverse {
            rows.reverse();
        }
        let letters: Vec<&[u8]> = rows.iter().map(|row| row.0).collect();
        let rt: Vec<f32> = rows.iter().map(|row| row.1).collect();
        let observed: Vec<f32> = rows.iter().map(|row| row.2).collect();

        // When
        let correction = SequenceCorrection::fit(&letters, &rt, &observed).unwrap();
        [50.0, 100.0, 150.0, 200.0].map(|rt| correction.of(b"FACDEEFK", rt))
    };

    // Then
    for (forward, reverse) in fit(false).iter().zip(fit(true)) {
        assert!((forward - reverse).abs() < 1e-9, "{forward} {reverse}");
    }
}

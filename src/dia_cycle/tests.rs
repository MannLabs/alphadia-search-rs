use super::*;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

/// `n` ascending windows of `width` from `lower`, overlapping by `overlap`.
fn ascending_windows(lower: f32, width: f32, n: usize, overlap: f32) -> Vec<[f32; 2]> {
    (0..n)
        .map(|i| {
            let lo = lower + i as f32 * width;
            [lo - overlap, lo + width + overlap]
        })
        .collect()
}

/// `num_cycles` cycles of 100 windows of 10 m/z, each shifted by 10 / num_cycles m/z.
fn offset_cycles(num_cycles: usize, overlap: f32) -> Vec<[f32; 2]> {
    (0..num_cycles)
        .flat_map(|s| {
            ascending_windows(
                400.0 + s as f32 * 10.0 / num_cycles as f32,
                10.0,
                100,
                overlap,
            )
        })
        .collect()
}

fn repeat(sequence: &[[f32; 2]], num: usize) -> Vec<[f32; 2]> {
    sequence
        .iter()
        .copied()
        .cycle()
        .take(sequence.len() * num)
        .collect()
}

fn detect(windows: &[[f32; 2]]) -> Result<DiaCycle, String> {
    let lower: Vec<f32> = windows.iter().map(|w| w[0]).collect();
    let upper: Vec<f32> = windows.iter().map(|w| w[1]).collect();
    detect_dia_cycle(&lower, &upper)
}

fn random_windows(rng: &mut StdRng, n: usize) -> Vec<[f32; 2]> {
    (0..n)
        .map(|_| {
            let lo = rng.random_range(300.0f32..1200.0).round();
            [lo, lo + rng.random_range(2.0f32..30.0).round()]
        })
        .collect()
}

/// The cycle starts of `cycle`: the positions where the cycle index changes, padding excluded.
fn boundaries(cycle: &DiaCycle) -> Vec<usize> {
    let mut previous = None;
    let mut result = vec![];
    for (i, &c) in cycle.cycle_idx.iter().enumerate() {
        if c.is_some() && c != previous {
            result.push(i);
        }
        if c.is_some() {
            previous = c;
        }
    }
    result
}

#[test]
fn test_standard_dia_with_constant_padding_before() {
    // given: the cases of the Python cycle detection, constant padding (0) before a repeating cycle
    for (start, len, num_cycles) in [(0, 5, 10), (3, 5, 4), (17, 7, 12), (99, 9, 49), (50, 6, 30)] {
        let mut windows = vec![[0.0, 0.0]; start];
        windows.extend(repeat(
            &ascending_windows(400.0, 25.0, len, 0.0),
            num_cycles,
        ));

        // when
        let cycle = detect(&windows).unwrap();

        // then
        assert_eq!(cycle.segments[0].cycle_len, len as f32);
        assert_eq!(cycle.start, start);
        assert_eq!(cycle.stop, windows.len());
        assert_eq!(cycle.num_cycles(), num_cycles);
        let expected: Vec<Option<u32>> = (0..windows.len())
            .map(|i| (i >= start).then(|| ((i - start) / len) as u32))
            .collect();
        assert_eq!(cycle.cycle_idx, expected);
    }
}

#[test]
fn test_a_constant_signature_is_an_error() {
    let error = detect(&[[1.0, 2.0]; 12]).unwrap_err();
    assert!(error.contains("step 1"), "{error}");
}

#[test]
fn test_a_signature_without_repeat_is_an_error() {
    let mut rng = StdRng::seed_from_u64(1);
    let error = detect(&random_windows(&mut rng, 200)).unwrap_err();
    assert!(error.contains("step 1"), "{error}");
}

#[test]
fn test_four_cycles_of_offset_windows_are_four_cycles() {
    for overlap in [0.0, 1.0] {
        // given
        let windows = repeat(&offset_cycles(4, overlap), 20);

        // when
        let cycle = detect(&windows).unwrap();

        // then
        assert_eq!(cycle.segments[0].cycle_len, 100.0);
        assert_eq!(cycle.num_cycles(), 80);
        assert_eq!(
            boundaries(&cycle),
            (0..80).map(|c| c * 100).collect::<Vec<_>>()
        );
    }
}

#[test]
fn test_a_priority_window_twice_per_cycle_does_not_start_a_cycle() {
    // given: a priority window in the middle of the m/z range and one below it, each inserted twice per cycle
    for priority in [[650.0, 652.0], [380.0, 382.0]] {
        let mut sequence = vec![];
        for s in 0..4 {
            let mut one_cycle = ascending_windows(400.0 + s as f32 * 2.5, 10.0, 100, 1.0);
            one_cycle.insert(70, priority);
            one_cycle.insert(20, priority);
            sequence.extend(one_cycle);
        }
        let windows = repeat(&sequence, 10);

        // when
        let cycle = detect(&windows).unwrap();

        // then
        assert_eq!(cycle.segments[0].cycle_len, 102.0);
        assert_eq!(
            boundaries(&cycle),
            (0..40).map(|c| c * 102).collect::<Vec<_>>()
        );
    }
}

#[test]
fn test_padding_before_and_after_and_a_start_mid_cycle_are_dropped() {
    // given: constant and random padding, then the method starting mid-cycle, then random padding
    let mut rng = StdRng::seed_from_u64(1);
    let sequence = offset_cycles(4, 1.0);
    let mut windows = vec![[0.0, 0.0]; 300];
    windows.extend(random_windows(&mut rng, 1500));
    let method_start = windows.len();
    windows.extend(repeat(&sequence, 30).into_iter().skip(163));
    let method_stop = windows.len();
    windows.extend(random_windows(&mut rng, 300));

    // when
    let cycle = detect(&windows).unwrap();

    // then: the incomplete cycle at the start (37 spectra) is padding
    assert_eq!(cycle.segments[0].cycle_len, 100.0);
    assert_eq!(cycle.start, method_start + 37);
    assert_eq!(cycle.stop, method_stop);
    assert!(cycle.cycle_idx[..cycle.start].iter().all(Option::is_none));
    assert!(cycle.cycle_idx[cycle.stop..].iter().all(Option::is_none));
    // 120 cycles minus the incomplete first one
    assert_eq!(cycle.num_cycles(), 118);
    let expected: Vec<usize> = (0..118).map(|c| cycle.start + c * 100).collect();
    assert_eq!(boundaries(&cycle), expected);
}

#[test]
fn test_the_incomplete_last_cycle_is_kept() {
    // given
    let sequence = ascending_windows(400.0, 25.0, 10, 0.0);
    let mut windows = repeat(&sequence, 5);
    windows.extend_from_slice(&sequence[..4]);

    // when
    let cycle = detect(&windows).unwrap();

    // then
    assert_eq!(cycle.stop, 54);
    assert_eq!(cycle.num_cycles(), 6);
    assert_eq!(cycle.cycle_idx[53], Some(5));
}

#[test]
fn test_an_interruption_in_the_middle_gives_two_segments_with_the_same_windows() {
    // given: 30 cycles, 7 other spectra, 10 cycles
    let mut rng = StdRng::seed_from_u64(1);
    let sequence = ascending_windows(400.0, 25.0, 10, 0.0);
    let mut windows = repeat(&sequence, 30);
    windows.extend(random_windows(&mut rng, 7));
    windows.extend(repeat(&sequence, 10));

    // when
    let cycle = detect(&windows).unwrap();

    // then: the cycles continue after the interruption, which is padding
    assert_eq!(cycle.segments.len(), 2);
    assert_eq!(cycle.num_cycles(), 40);
    assert_eq!(cycle.cycle_idx[299], Some(29));
    assert!(cycle.cycle_idx[300..307].iter().all(Option::is_none));
    assert_eq!(cycle.cycle_idx[307], Some(30));
}

#[test]
fn test_scheduled_windows_are_an_error() {
    // given: the windows move by 1 m/z every 2 cycles
    let windows: Vec<[f32; 2]> = (0..50)
        .flat_map(|block| repeat(&ascending_windows(400.0 + block as f32, 10.0, 31, 0.0), 2))
        .collect();

    // when / then
    assert!(detect(&windows).is_err());
}

#[test]
fn test_four_time_segments_have_one_cycle_axis() {
    // given: four window sets one after the other over the gradient, each starting mid-cycle after the set before,
    // with 15 to 40 cycles and 8 to 30 windows
    let window_sets = [
        (ascending_windows(400.0, 25.0, 8, 0.0), 40),
        (ascending_windows(400.0, 10.0, 20, 1.0), 15),
        (ascending_windows(380.0, 20.0, 30, 0.0), 25),
        (ascending_windows(400.0, 12.5, 16, 0.5), 30),
    ];
    let mut windows = Vec::new();
    let mut expected_starts = Vec::new();
    for (i, (sequence, num)) in window_sets.iter().enumerate() {
        if i > 0 {
            // the last cycle of the set before is cut short
            windows.truncate(windows.len() - 3);
        }
        expected_starts.push(windows.len());
        windows.extend(repeat(sequence, *num));
    }

    // when
    let cycle = detect(&windows).unwrap();

    // then: one segment per window set, the cycles numbered across them
    assert_eq!(cycle.segments.len(), 4);
    let starts: Vec<usize> = cycle.segments.iter().map(|s| s.start).collect();
    assert_eq!(starts, expected_starts);
    let cycle_lens: Vec<f32> = cycle.segments.iter().map(|s| s.cycle_len).collect();
    assert_eq!(cycle_lens, vec![8.0, 20.0, 30.0, 16.0]);
    let num_cycles: Vec<usize> = cycle.segments.iter().map(|s| s.num_cycles).collect();
    assert_eq!(num_cycles, vec![40, 15, 25, 30]);
    let first_cycles: Vec<usize> = cycle.segments.iter().map(|s| s.first_cycle).collect();
    assert_eq!(first_cycles, vec![0, 40, 55, 80]);
    assert_eq!(cycle.num_cycles(), 110);
    let mut previous = None;
    for c in cycle.cycle_idx.iter().flatten() {
        assert!(
            previous.is_none_or(|p| *c == p || *c == p + 1),
            "{c} after {previous:?}"
        );
        previous = Some(*c);
    }
}

#[test]
fn test_a_change_of_the_windows_gives_two_segments() {
    // given: the method changes from cycles of 5 windows to cycles of 8 windows in the second quarter
    let mut windows = repeat(&ascending_windows(300.0, 10.0, 5, 0.0), 20);
    windows.extend(repeat(&ascending_windows(400.0, 25.0, 8, 0.0), 40));

    // when
    let cycle = detect(&windows).unwrap();

    // then
    assert_eq!(cycle.segments.len(), 2);
    assert_eq!(cycle.num_cycles(), 60);
    assert_eq!(boundaries(&cycle)[20], 100);
}

#[test]
fn test_padding_that_repeats_fewer_than_four_times_is_an_error() {
    // given: three cycles of 5 windows before 40 cycles of 8 windows
    let mut windows = repeat(&ascending_windows(300.0, 10.0, 5, 0.0), 3);
    windows.extend(repeat(&ascending_windows(400.0, 25.0, 8, 0.0), 40));

    // when
    let error = detect(&windows).unwrap_err();

    // then
    assert!(error.contains("step 2"), "{error}");
    assert!(error.contains("lag 5"), "{error}");
}

#[test]
fn test_lengths_must_agree() {
    assert!(detect_dia_cycle(&[1.0], &[]).is_err());
}

#[test]
fn test_detection_is_fast_on_a_whole_run() {
    // given: 4 cycles of offset windows with overlaps, 1,546 cycles, as the simulated run
    let windows = repeat(&offset_cycles(4, 1.0), 1546 / 4);

    // when
    let time = std::time::Instant::now();
    let cycle = detect(&windows).unwrap();

    // then
    assert_eq!(cycle.num_cycles(), 1544);
    assert!(time.elapsed().as_secs_f32() < 2.0);
}

#[test]
fn test_two_interleaved_halves_of_the_windows_are_one_cycle() {
    // given: 300 windows of 2 m/z that tile 380 to 980, measured as two rising halves of alternating windows,
    // as on an Orbitrap Astral method
    let tiles = ascending_windows(380.0, 2.0, 300, 0.0);
    let sequence: Vec<[f32; 2]> = tiles
        .iter()
        .step_by(2)
        .chain(tiles.iter().skip(1).step_by(2))
        .copied()
        .collect();
    let windows = repeat(&sequence, 10);

    // when
    let cycle = detect(&windows).unwrap();

    // then: a cycle holds both halves, so every window is measured once per cycle
    assert_eq!(cycle.segments[0].cycle_len, 300.0);
    assert_eq!(cycle.start, 0);
    assert_eq!(cycle.num_cycles(), 10);
}

#[test]
fn test_a_cycle_lasts_until_its_windows_cover_the_range() {
    // given: all windows, then the upper and the lower half of the range in two ascending runs, then all windows
    let full = ascending_windows(400.0, 10.0, 60, 0.0);
    let mut sequence = full.clone();
    sequence.extend(ascending_windows(700.0, 10.0, 30, 0.0));
    sequence.extend(ascending_windows(400.0, 10.0, 30, 0.0));
    sequence.extend(ascending_windows(400.5, 10.0, 60, 0.0));
    let windows = repeat(&sequence, 8);

    // when
    let cycle = detect(&windows).unwrap();

    // then: three cycles per repeat, the two halves one cycle
    assert_eq!(cycle.segments[0].cycle_len, 60.0);
    assert_eq!(&boundaries(&cycle)[..4], &[0, 60, 120, 180]);
}

#[test]
fn test_covered_length_merges_overlapping_windows() {
    assert_eq!(covered_length(&[(0.0, 2.0), (1.0, 3.0), (5.0, 6.0)]), 4.0);
    assert_eq!(covered_length(&[]), 0.0);
}

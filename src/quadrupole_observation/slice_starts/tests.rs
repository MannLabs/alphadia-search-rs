use super::*;

fn from_positions(positions: &[u32]) -> SliceStarts {
    let mut starts = SliceStarts::with_capacity(positions.len());
    for &p in positions {
        starts.push(p);
    }
    starts
}

#[test]
fn test_get_returns_the_pushed_positions() {
    // Given: positions with empty and non-empty bins over several words, including large jumps
    let mut positions = vec![0u32];
    let mut state = 12345u64;
    for _ in 0..5000 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let step = match state >> 60 {
            0 => 100_000,
            1..=3 => (state >> 40) as u32 % 5,
            _ => 0,
        };
        positions.push(positions.last().unwrap() + step);
    }

    // When: the positions are pushed
    let starts = from_positions(&positions);

    // Then: each position is returned unchanged
    assert_eq!(starts.len(), positions.len());
    assert_eq!(starts.to_vec(), positions);
}

#[test]
fn test_get_handles_no_positions_after_the_first_and_all_empty_bins() {
    // Given: one position, 200 equal positions, and empty bins before the only bin with peaks
    let single = [0];
    let all_empty = [7; 200];
    let empty_then_peaks = [0, 0, 3];

    // When: the positions are pushed
    let starts = [
        from_positions(&single),
        from_positions(&all_empty),
        from_positions(&empty_then_peaks),
    ];

    // Then: each position is returned unchanged
    assert_eq!(starts[0].to_vec(), single.to_vec());
    assert_eq!(starts[1].to_vec(), all_empty.to_vec());
    assert_eq!(starts[2].to_vec(), empty_then_peaks.to_vec());
}

#[test]
fn test_only_bins_with_peaks_store_a_position() {
    // Given: 6400 bins of which 10 have peaks
    let positions: Vec<u32> = (0..=6400).map(|i| (i / 640) as u32).collect();

    // When: the positions are pushed
    let starts = from_positions(&positions);

    // Then: one bit per bin, a rank per 64 bins and 10 start positions
    assert_eq!(starts.to_vec(), positions);
    assert_eq!(starts.memory_footprint_bytes(), 100 * 8 + 100 * 4 + 10 * 4);
}

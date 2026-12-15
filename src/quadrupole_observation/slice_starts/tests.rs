use super::*;

fn from_positions(positions: &[u32]) -> SliceStarts {
    let mut starts = SliceStarts::with_capacity(positions.len(), 0);
    for &p in positions {
        starts.push(p);
    }
    starts
}

#[test]
fn test_get_returns_the_pushed_positions() {
    // Given: positions with empty and non-empty bins over several words, a single position, only empty bins, and
    // empty bins before the only bin with peaks
    let steps = [0, 0, 2, 0, 4, 1, 0];
    let mut mixed = vec![0u32];
    for i in 0..5000 {
        let step = if i % 500 == 0 {
            100_000
        } else {
            steps[i % steps.len()]
        };
        mixed.push(mixed.last().unwrap() + step);
    }
    let cases = [mixed, vec![0], vec![7; 200], vec![0, 0, 3]];

    for positions in cases {
        // When: the positions are pushed
        let starts = from_positions(&positions);

        // Then: each position is returned unchanged, and each bin spans the positions from its start to the next
        assert_eq!(starts.len(), positions.len());
        assert_eq!(starts.to_vec(), positions);
        for (bin, pair) in positions.windows(2).enumerate() {
            let expected = if pair[0] == pair[1] {
                0..0
            } else {
                pair[0] as usize..pair[1] as usize
            };
            assert_eq!(starts.range(bin), expected, "bin {bin}");
        }
    }
}

#[test]
fn test_only_bins_with_peaks_store_a_position() {
    // Given: 6400 bins of which 10 have peaks
    let positions: Vec<u32> = (0..=6400).map(|i| (i / 640) as u32).collect();

    // When: the positions are pushed
    let starts = from_positions(&positions);

    // Then: one bit per bin, a rank per 64 bins, and 10 starts plus the end
    assert_eq!(starts.to_vec(), positions);
    assert_eq!(starts.memory_footprint_bytes(), 100 * 8 + 100 * 4 + 11 * 4);
}

#[test]
fn test_the_number_of_bins_with_peaks_allocates_the_index_exactly() {
    // Given: 6400 bins of which 10 have peaks, and that number
    let positions: Vec<u32> = (0..=6400).map(|i| (i / 640) as u32).collect();

    // When: the index is built with the number of positions and of bins with peaks
    let mut starts = SliceStarts::with_capacity(positions.len(), 10);
    for &position in &positions {
        starts.push(position);
    }

    // Then: no array holds more than it uses
    assert!(starts.is_allocated_exactly());
}

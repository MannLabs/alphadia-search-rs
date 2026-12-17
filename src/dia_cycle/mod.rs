//! Detection of the DIA cycle from the isolation windows of the MS2 spectra of a whole run.
//!
//! The MS2 signature is the isolation window of each MS2 spectrum in acquisition order. A run consists of one or more
//! time segments, each with its own acquisition scheme. In each segment, the detection finds the shortest sequence of
//! windows that repeats exactly (the pattern), the positions where it repeats without a break (the regular region of
//! the segment), and the cycles (sweeps across the m/z range) in one pattern. MS2 spectra outside the segments are
//! padding. The cycles of all segments form one cycle axis, in acquisition order.
//!
//! The steps:
//!
//! 1. Segments: the smallest lag `L` whose two blocks at an anchor position are equal and not constant, grown into a
//!    region in both directions. A region of at least `MIN_SEGMENT_PATTERNS` patterns is a segment. The spectra
//!    before and after it are searched for more segments in the same way. The anchor is the middle of the spectra
//!    searched first, then their quarters and eighths and sixteenths.
//! 2. Padding check: the spectra outside the segments hold no exact repeat of any lag `k <= L` that is not constant,
//!    for the largest `L` of the segments.
//! 3. Cycle starts, for each segment: in one pattern, the positions where the window centre falls back and stays down
//!    (sweeps). Consecutive sweeps that each cover only part of the m/z range of the pattern are merged into one
//!    cycle, so that every cycle isolates every precursor m/z. The segment start moves to the first cycle start; the
//!    skipped spectra are an incomplete cycle and count as padding.
//! 4. Cycle index of each spectrum of the segments.

#[cfg(test)]
mod tests;

/// Number of patterns that a regular region must hold to be a segment.
const MIN_SEGMENT_PATTERNS: usize = 4;
/// Anchor positions per searched span: the middle, then the quarters, eighths and sixteenths.
const ANCHOR_LEVELS: u32 = 4;

/// One time segment of a run: a range of MS2 spectra with one acquisition scheme.
#[derive(Debug, Clone, PartialEq)]
pub struct DiaSegment {
    /// first MS2 spectrum of the segment, the first spectrum of its first cycle
    pub start: usize,
    /// end (exclusive) of the segment
    pub stop: usize,
    /// number of MS2 spectra in one pattern
    pub pattern_len: usize,
    /// number of cycles in one pattern
    pub cycles_per_pattern: usize,
    /// cycle index of the first cycle of the segment
    pub first_cycle: usize,
    /// number of cycles of the segment
    pub num_cycles: usize,
}

/// The DIA cycle of a run, see `detect_dia_cycle`.
#[derive(Debug, Clone, PartialEq)]
pub struct DiaCycle {
    /// cycle index of each MS2 spectrum, None for padding, [num_ms2]
    pub cycle_idx: Vec<Option<u32>>,
    /// the time segments of the run, in acquisition order
    pub segments: Vec<DiaSegment>,
    /// number of MS2 spectra in one pattern of the segment with the most cycles
    pub pattern_len: usize,
    /// number of cycles in one pattern of the segment with the most cycles
    pub cycles_per_pattern: usize,
    /// first MS2 spectrum of the first segment, the first spectrum of cycle 0
    pub start: usize,
    /// end (exclusive) of the last segment
    pub stop: usize,
}

impl DiaCycle {
    /// Number of cycles of the run.
    pub fn num_cycles(&self) -> usize {
        self.segments.iter().map(|segment| segment.num_cycles).sum()
    }
}

/// Detects the DIA cycle from the isolation window `[lower, upper)` of each MS2 spectrum of a run, in acquisition
/// order. See the module documentation for the steps.
///
/// Returns `Err` naming the step if no pattern repeats in a regular region (step 1), or if the padding repeats
/// (step 2), which means that a part of the run has a scheme that repeats too few times to be a segment.
pub fn detect_dia_cycle(
    isolation_lower: &[f32],
    isolation_upper: &[f32],
) -> Result<DiaCycle, String> {
    if isolation_lower.len() != isolation_upper.len() {
        return Err(format!(
            "isolation_lower and isolation_upper must have one length, got {} and {}",
            isolation_lower.len(),
            isolation_upper.len()
        ));
    }
    // exact comparison of the windows: the bits of both limits
    let signature: Vec<u64> = isolation_lower
        .iter()
        .zip(isolation_upper)
        .map(|(&lower, &upper)| (u64::from(lower.to_bits()) << 32) | u64::from(upper.to_bits()))
        .collect();
    let centre: Vec<f32> = isolation_lower
        .iter()
        .zip(isolation_upper)
        .map(|(&lower, &upper)| 0.5 * (lower + upper))
        .collect();

    let mut regions = Vec::new();
    find_regions(&signature, 0, signature.len(), &mut regions);
    if regions.is_empty() {
        return Err(format!(
            "DIA cycle detection, step 1: no pattern repeats {MIN_SEGMENT_PATTERNS} times in a regular region of \
             the {} MS2 spectra",
            signature.len()
        ));
    }
    regions.sort_unstable_by_key(|&(_, start, _)| start);
    let max_lag = regions.iter().map(|&(lag, _, _)| lag).max().unwrap_or(0);
    let mut padding_start = 0;
    for &(_, start, stop) in
        regions
            .iter()
            .chain(std::iter::once(&(0, signature.len(), signature.len())))
    {
        check_padding(&signature[padding_start..start], padding_start, max_lag)?;
        padding_start = stop;
    }

    let mut cycle_idx = vec![None; signature.len()];
    let mut segments = Vec::with_capacity(regions.len());
    let mut first_cycle = 0;
    for &(pattern_len, region_start, stop) in &regions {
        let segment = segment_cycles(
            isolation_lower,
            isolation_upper,
            &centre,
            pattern_len,
            region_start,
            stop,
            first_cycle,
            &mut cycle_idx,
        )?;
        first_cycle += segment.num_cycles;
        segments.push(segment);
    }

    let main = segments
        .iter()
        .max_by_key(|segment| segment.num_cycles)
        .expect("there is at least one segment");
    Ok(DiaCycle {
        cycle_idx,
        pattern_len: main.pattern_len,
        cycles_per_pattern: main.cycles_per_pattern,
        start: segments[0].start,
        stop: segments[segments.len() - 1].stop,
        segments,
    })
}

/// Steps 3 and 4 for the regular region `[region_start, stop)` with the pattern length `pattern_len`: sets the cycle
/// index of its spectra, from `first_cycle` on, and returns the segment.
#[allow(clippy::too_many_arguments)]
fn segment_cycles(
    isolation_lower: &[f32],
    isolation_upper: &[f32],
    centre: &[f32],
    pattern_len: usize,
    region_start: usize,
    stop: usize,
    first_cycle: usize,
    cycle_idx: &mut [Option<u32>],
) -> Result<DiaSegment, String> {
    let pattern = &centre[region_start..region_start + pattern_len];
    let starts = cycle_starts(pattern);
    let first_start = starts.first().copied().unwrap_or(0);
    let start = region_start + first_start;
    // offsets of the cycle starts relative to the new region start, ascending, the first one 0
    let mut offsets: Vec<usize> = starts
        .iter()
        .map(|&s| (s + pattern_len - first_start) % pattern_len)
        .collect();
    offsets.sort_unstable();
    if offsets.is_empty() {
        offsets.push(0);
    }
    let offsets = merge_partial_sweeps(
        &isolation_lower[start..start + pattern_len],
        &isolation_upper[start..start + pattern_len],
        &offsets,
    );
    let cycles_per_pattern = offsets.len();
    // cycle of each offset of the pattern within its pattern
    let mut cycle_of_offset = vec![0usize; pattern_len];
    let mut cycle = 0;
    for (offset, slot) in cycle_of_offset.iter_mut().enumerate() {
        if offsets.get(cycle + 1) == Some(&offset) {
            cycle += 1;
        }
        *slot = cycle;
    }

    let mut num_cycles = 0;
    for (q, slot) in cycle_idx[start..stop].iter_mut().enumerate() {
        let cycle = (q / pattern_len) * cycles_per_pattern + cycle_of_offset[q % pattern_len];
        num_cycles = cycle + 1;
        let global = first_cycle + cycle;
        *slot = Some(u32::try_from(global).map_err(|_| format!("{global} cycles do not fit u32"))?);
    }
    Ok(DiaSegment {
        start,
        stop,
        pattern_len,
        cycles_per_pattern,
        first_cycle,
        num_cycles,
    })
}

/// Step 1: adds the regular regions `(L, start, stop)` of `signature[from..to]` to `regions`.
fn find_regions(
    signature: &[u64],
    from: usize,
    to: usize,
    regions: &mut Vec<(usize, usize, usize)>,
) {
    let Some((lag, start, stop)) =
        anchors(to - from).find_map(|anchor| region_at(&signature[from..to], anchor))
    else {
        return;
    };
    let (start, stop) = (from + start, from + stop);
    regions.push((lag, start, stop));
    find_regions(signature, from, start, regions);
    find_regions(signature, stop, to, regions);
}

/// The anchor positions in a span of `n` spectra: the middle, then the quarters, eighths and sixteenths.
fn anchors(n: usize) -> impl Iterator<Item = usize> {
    (1..=ANCHOR_LEVELS).flat_map(move |level| {
        let parts = 1usize << level;
        (1..parts).step_by(2).map(move |i| i * n / parts)
    })
}

/// The regular region `(L, start, stop)` of the smallest lag `L` whose two blocks at `anchor` are equal and not
/// constant, if it holds at least `MIN_SEGMENT_PATTERNS` patterns.
fn region_at(signature: &[u64], anchor: usize) -> Option<(usize, usize, usize)> {
    let n = signature.len();
    for lag in 1..=n / MIN_SEGMENT_PATTERNS {
        if anchor + 2 * lag > n {
            break;
        }
        let block = &signature[anchor..anchor + lag];
        if block != &signature[anchor + lag..anchor + 2 * lag] || is_constant(block) {
            continue;
        }
        let mut stop = anchor + 2 * lag;
        while stop < n && signature[stop] == signature[stop - lag] {
            stop += 1;
        }
        // first i with signature[j] == signature[j - lag] for all i <= j < stop
        let mut first_match = anchor + lag;
        while first_match > lag && signature[first_match - 1] == signature[first_match - 1 - lag] {
            first_match -= 1;
        }
        let start = first_match - lag;
        if stop - start >= MIN_SEGMENT_PATTERNS * lag {
            return Some((lag, start, stop));
        }
    }
    None
}

/// Step 2: the padding `padding`, which starts at MS2 spectrum `offset`, holds no exact repeat of any lag up to
/// `max_lag`.
fn check_padding(padding: &[u64], offset: usize, max_lag: usize) -> Result<(), String> {
    if let Some(lag) = (1..=max_lag).find(|&lag| repeat_lag(padding, lag)) {
        return Err(format!(
            "DIA cycle detection, step 2: the {} MS2 spectra from spectrum {offset} on are outside the segments but \
             repeat with lag {lag}; a part of the run repeats its scheme fewer than {MIN_SEGMENT_PATTERNS} times",
            padding.len()
        ));
    }
    Ok(())
}

/// Whether `s` holds an exact repeat of lag `lag`: `lag` consecutive `s[i] == s[i - lag]` over a window that is not
/// constant.
fn repeat_lag(s: &[u64], lag: usize) -> bool {
    if s.len() < 2 * lag {
        return false;
    }
    let mut run = 0;
    // last i with s[i] != s[i - 1]
    let mut last_change = 0;
    for i in 1..s.len() {
        if s[i] != s[i - 1] {
            last_change = i;
        }
        if i < lag {
            continue;
        }
        if s[i] == s[i - lag] {
            run += 1;
            // the window s[i + 1 - lag..=i] is not constant if it holds a change
            if run >= lag && last_change > i + 1 - lag {
                return true;
            }
        } else {
            run = 0;
        }
    }
    false
}

fn is_constant(s: &[u64]) -> bool {
    s.iter().all(|&x| x == s[0])
}

/// Step 3: the offsets in one pattern (cyclic) where a cycle starts: the window centre falls back below the previous
/// one and stays down (`t[p] < t[p-1]`, `t[p+1] < t[p-1]`), and is also below the one before (`t[p] < t[p-2]`), so
/// that a single spectrum above its neighbours (a priority window) does not start a cycle. Of two adjacent starts,
/// only the later one is kept. Ascending.
fn cycle_starts(t: &[f32]) -> Vec<usize> {
    let len = t.len();
    let at = |p: usize, back: usize| t[(p + len - back) % len];
    let is_start: Vec<bool> = (0..len)
        .map(|p| {
            let prev = at(p, 1);
            t[p] < prev && t[(p + 1) % len] < prev && t[p] < at(p, 2)
        })
        .collect();
    (0..len)
        .filter(|&p| is_start[p] && !is_start[(p + 1) % len])
        .collect()
}

/// Share of the m/z range of the pattern that the windows of a cycle must cover.
const MIN_CYCLE_COVERAGE: f64 = 0.9;

/// Merges consecutive sweeps into cycles that cover the m/z range of the pattern.
///
/// `lower` and `upper` are the windows of one pattern from its first sweep start; `starts` are the sweep starts in
/// it, ascending, the first one 0. From the first sweep on, sweeps are joined until their windows cover
/// `MIN_CYCLE_COVERAGE` of the m/z range that the windows of the whole pattern cover; then the next cycle starts.
/// Sweeps at the end of the pattern that do not reach it join the last cycle. Returns the cycle starts, ascending,
/// the first one 0.
fn merge_partial_sweeps(lower: &[f32], upper: &[f32], starts: &[usize]) -> Vec<usize> {
    let all: Vec<(f32, f32)> = lower.iter().copied().zip(upper.iter().copied()).collect();
    let total = covered_length(&all);
    let mut cycle_starts = vec![0];
    let mut cycle_windows: Vec<(f32, f32)> = Vec::new();
    for (i, &sweep_start) in starts.iter().enumerate() {
        let sweep_stop = starts.get(i + 1).copied().unwrap_or(all.len());
        cycle_windows.extend_from_slice(&all[sweep_start..sweep_stop]);
        if covered_length(&cycle_windows) >= MIN_CYCLE_COVERAGE * total {
            cycle_windows.clear();
            if sweep_stop < all.len() {
                cycle_starts.push(sweep_stop);
            }
        }
    }
    if !cycle_windows.is_empty() && cycle_starts.len() > 1 {
        // the last cycle does not cover the range: it joins the cycle before
        cycle_starts.pop();
    }
    cycle_starts
}

/// The length of the m/z range that the windows `[lower, upper)` cover together.
fn covered_length(windows: &[(f32, f32)]) -> f64 {
    let mut sorted: Vec<(f64, f64)> = windows
        .iter()
        .map(|&(lower, upper)| (f64::from(lower), f64::from(upper)))
        .collect();
    sorted.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut length = 0.0;
    let mut end = f64::NEG_INFINITY;
    for (lower, upper) in sorted {
        let from = lower.max(end);
        if upper > from {
            length += upper - from;
        }
        end = end.max(upper);
    }
    length
}

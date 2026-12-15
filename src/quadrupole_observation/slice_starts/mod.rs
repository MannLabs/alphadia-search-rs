//! Start positions of the peaks of each m/z bin of an observation, stored compactly.

use std::ops::Range;

const BITS_PER_WORD: usize = u64::BITS as usize;

/// Where the peaks of each m/z bin are: bin `i` holds the peaks `range(i)`.
///
/// Most bins are empty, so only bins with peaks store a start. This takes far less memory than a `u32` per bin.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SliceStarts {
    /// one bit per bin, set if the bin has peaks
    occupied: Vec<u64>,
    /// number of set bits in the words before each word
    word_rank: Vec<u32>,
    /// start of each bin with peaks, then the end of the last one, so that bin `r` with peaks ends at `starts[r + 1]`
    starts: Vec<u32>,
    /// number of bins plus 1
    len: usize,
}

impl SliceStarts {
    /// An empty index for `num_positions` positions (the number of bins plus 1), of which `num_occupied` bins have
    /// peaks. With the exact numbers, every array is allocated once at its final size.
    pub fn with_capacity(num_positions: usize, num_occupied: usize) -> Self {
        let num_words = num_positions.saturating_sub(1).div_ceil(BITS_PER_WORD);
        Self {
            occupied: Vec::with_capacity(num_words),
            word_rank: Vec::with_capacity(num_words),
            starts: Vec::with_capacity(num_occupied + 1),
            len: 0,
        }
    }

    /// Appends the next position; positions must not decrease.
    pub fn push(&mut self, position: u32) {
        if let Some(&last) = self.starts.last() {
            debug_assert!(position >= last);
            let bin = self.len - 1;
            let word = bin / BITS_PER_WORD;
            if word == self.occupied.len() {
                self.word_rank.push(self.starts.len() as u32 - 1);
                self.occupied.push(0);
            }
            if position > last {
                self.occupied[word] |= 1 << (bin % BITS_PER_WORD);
                self.starts.push(position);
            }
        } else {
            self.starts.push(position);
        }
        self.len += 1;
    }

    /// The peaks of bin `i`. An empty bin costs one memory read.
    #[inline]
    pub fn range(&self, i: usize) -> Range<usize> {
        debug_assert!(i + 1 < self.len, "bin {i} is outside the index");
        let word = i / BITS_PER_WORD;
        let bits = self.occupied[word];
        let bit = 1u64 << (i % BITS_PER_WORD);
        if bits & bit == 0 {
            return 0..0;
        }
        let rank = self.word_rank[word] as usize + (bits & (bit - 1)).count_ones() as usize;
        self.starts[rank] as usize..self.starts[rank + 1] as usize
    }

    /// The `i`-th pushed position: the start of the next bin with peaks at or after bin `i`.
    #[cfg(test)]
    pub fn get(&self, i: usize) -> usize {
        let word = i / BITS_PER_WORD;
        let rank = match self.occupied.get(word) {
            Some(&bits) => {
                let below = bits & ((1u64 << (i % BITS_PER_WORD)) - 1);
                self.word_rank[word] as usize + below.count_ones() as usize
            }
            None => self.starts.len() - 1,
        };
        self.starts[rank] as usize
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[cfg(test)]
    pub fn to_vec(&self) -> Vec<u32> {
        (0..self.len()).map(|i| self.get(i) as u32).collect()
    }

    #[cfg(test)]
    pub(crate) fn is_allocated_exactly(&self) -> bool {
        self.occupied.capacity() == self.occupied.len()
            && self.word_rank.capacity() == self.word_rank.len()
            && self.starts.capacity() == self.starts.len()
    }

    pub fn memory_footprint_bytes(&self) -> usize {
        self.occupied.len() * std::mem::size_of::<u64>()
            + self.word_rank.len() * std::mem::size_of::<u32>()
            + self.starts.len() * std::mem::size_of::<u32>()
    }
}

#[cfg(test)]
mod tests;

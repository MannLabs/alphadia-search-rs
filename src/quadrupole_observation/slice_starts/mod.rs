//! Start positions of the peaks of each m/z bin of an observation, stored compactly.

/// The start position of the peaks of each m/z bin, and the end of the last bin.
///
/// A bin holds the peaks `get(i)..get(i + 1)`. Most bins of an observation are empty. Only the bins with peaks
/// store a start position, so the index needs much less memory than a `u32` per bin. An empty bin has the start
/// position of the next bin with peaks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SliceStarts {
    /// bit `i % 64` of word `i / 64` marks bin `i` if it has peaks
    occupied: Vec<u64>,
    /// number of marked bins in the words before each word
    word_rank: Vec<u32>,
    /// start position of each marked bin, ascending
    starts: Vec<u32>,
    /// number of positions, the number of bins plus 1
    len: usize,
    /// the last position
    last: u32,
}

impl SliceStarts {
    /// An empty index for `capacity` positions.
    pub fn with_capacity(capacity: usize) -> Self {
        let num_words = capacity.div_ceil(64);
        Self {
            occupied: Vec::with_capacity(num_words),
            word_rank: Vec::with_capacity(num_words),
            starts: Vec::new(),
            len: 0,
            last: 0,
        }
    }

    /// Appends the next position, which must not be less than the last one.
    pub fn push(&mut self, position: u32) {
        debug_assert!(self.len == 0 || position >= self.last);
        if self.len > 0 {
            // the bin from the last position to `position`
            let bin = self.len - 1;
            let word = bin / 64;
            if word == self.occupied.len() {
                self.word_rank.push(self.starts.len() as u32);
                self.occupied.push(0);
            }
            if position > self.last {
                self.occupied[word] |= 1 << (bin % 64);
                self.starts.push(self.last);
            }
        }
        self.len += 1;
        self.last = position;
    }

    /// The `i`-th position.
    #[inline]
    pub fn get(&self, i: usize) -> usize {
        let word = i / 64;
        let rank = match self.occupied.get(word) {
            Some(&bits) => {
                let below = bits & ((1u64 << (i % 64)) - 1);
                self.word_rank[word] as usize + below.count_ones() as usize
            }
            None => self.starts.len(),
        };
        match self.starts.get(rank) {
            Some(&start) => start as usize,
            None => self.last as usize,
        }
    }

    /// Number of positions.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether there are no positions.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// All positions as `u32`.
    pub fn to_vec(&self) -> Vec<u32> {
        (0..self.len()).map(|i| self.get(i) as u32).collect()
    }

    /// Releases unused capacity.
    pub fn shrink_to_fit(&mut self) {
        self.occupied.shrink_to_fit();
        self.word_rank.shrink_to_fit();
        self.starts.shrink_to_fit();
    }

    /// Bytes of the stored positions.
    pub fn memory_footprint_bytes(&self) -> usize {
        self.occupied.len() * std::mem::size_of::<u64>()
            + self.word_rank.len() * std::mem::size_of::<u32>()
            + self.starts.len() * std::mem::size_of::<u32>()
    }
}

impl PartialEq<Vec<u32>> for SliceStarts {
    fn eq(&self, other: &Vec<u32>) -> bool {
        self.to_vec() == *other
    }
}

#[cfg(test)]
mod tests;

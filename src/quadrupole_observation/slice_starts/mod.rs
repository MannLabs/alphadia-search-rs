//! Start positions of the peaks of each m/z bin of an observation, stored compactly.

const BITS_PER_WORD: usize = u64::BITS as usize;

/// The start of the peaks of each m/z bin, plus the end of the last bin: bin `i` holds `get(i)..get(i + 1)`.
///
/// Most bins are empty, so only bins with peaks store a start; an empty bin returns the start of the next bin with
/// peaks. This takes far less memory than a `u32` per bin.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SliceStarts {
    /// one bit per bin, set if the bin has peaks
    occupied: Vec<u64>,
    /// number of set bits in the words before each word
    word_rank: Vec<u32>,
    /// start of each bin with peaks
    starts: Vec<u32>,
    /// number of bins plus 1
    len: usize,
    last: u32,
}

impl SliceStarts {
    pub fn with_capacity(capacity: usize) -> Self {
        let num_words = capacity.div_ceil(BITS_PER_WORD);
        Self {
            occupied: Vec::with_capacity(num_words),
            word_rank: Vec::with_capacity(num_words),
            starts: Vec::new(),
            len: 0,
            last: 0,
        }
    }

    /// Appends the next position; positions must not decrease.
    pub fn push(&mut self, position: u32) {
        debug_assert!(self.len == 0 || position >= self.last);
        if self.len > 0 {
            let bin = self.len - 1;
            let word = bin / BITS_PER_WORD;
            if word == self.occupied.len() {
                self.word_rank.push(self.starts.len() as u32);
                self.occupied.push(0);
            }
            if position > self.last {
                self.occupied[word] |= 1 << (bin % BITS_PER_WORD);
                self.starts.push(self.last);
            }
        }
        self.len += 1;
        self.last = position;
    }

    #[inline]
    pub fn get(&self, i: usize) -> usize {
        let word = i / BITS_PER_WORD;
        let rank = match self.occupied.get(word) {
            Some(&bits) => {
                let below = bits & ((1u64 << (i % BITS_PER_WORD)) - 1);
                self.word_rank[word] as usize + below.count_ones() as usize
            }
            None => self.starts.len(),
        };
        match self.starts.get(rank) {
            Some(&start) => start as usize,
            None => self.last as usize,
        }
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

    pub fn shrink_to_fit(&mut self) {
        self.occupied.shrink_to_fit();
        self.word_rank.shrink_to_fit();
        self.starts.shrink_to_fit();
    }

    pub fn memory_footprint_bytes(&self) -> usize {
        self.occupied.len() * std::mem::size_of::<u64>()
            + self.word_rank.len() * std::mem::size_of::<u32>()
            + self.starts.len() * std::mem::size_of::<u32>()
    }
}

#[cfg(test)]
mod tests;

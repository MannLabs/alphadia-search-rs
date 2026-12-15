//! Isotope distribution of a precursor, from its sequence and its modifications.
//!
//! The isotope distribution of a molecule is the convolution of the distributions of its atoms. The distribution of
//! one element at a given count is pre-built once per element, up to a maximum count, so that a precursor costs one
//! convolution per element.
//!
//! A distribution is held with its monoisotopic position, because the lightest peak of an element such as iron is
//! not its monoisotopic peak. Every convolution truncates the result back to `MAX_ISOTOPE_LEN` peaks around the
//! monoisotopic peak.
//!
//! The caller gives the chemical constants: the distribution of each element, and the composition of each amino acid
//! and of each modification. alphaBase owns them, and a user can add modifications of their own.

use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

#[cfg(test)]
mod tests;

/// Number of isotope peaks of a distribution. The value of alphaBase.
pub const MAX_ISOTOPE_LEN: usize = 10;

/// Length of the convolution of two distributions, before it is truncated.
const CONVOLUTION_LEN: usize = MAX_ISOTOPE_LEN * 2 - 1;

/// Amino acids are indexed by their ASCII code.
const NUM_AMINO_ACID_CODES: usize = 128;

/// Largest atom count of an element without a pre-built table. Above it the distribution is built by doubling.
const DEFAULT_MAX_ELEMENT_COUNT: i64 = 2;

/// Isotope distribution of a molecule, with the position of its monoisotopic peak.
#[derive(Clone, Copy)]
pub struct Distribution {
    values: [f64; MAX_ISOTOPE_LEN],
    len: usize,
    mono: i64,
}

impl Distribution {
    /// The distribution of a molecule without atoms: one peak of abundance 1.
    fn empty() -> Self {
        let mut values = [0.0; MAX_ISOTOPE_LEN];
        values[0] = 1.0;
        Self {
            values,
            len: MAX_ISOTOPE_LEN,
            mono: 0,
        }
    }

    fn from_slice(values: &[f64], mono: i64) -> Self {
        let mut array = [0.0; MAX_ISOTOPE_LEN];
        let len = values.len().min(MAX_ISOTOPE_LEN);
        array[..len].copy_from_slice(&values[..len]);
        Self {
            values: array,
            len,
            mono,
        }
    }

    /// The distribution of the molecule that holds the atoms of both molecules.
    fn convolve(&self, other: &Self) -> Self {
        let mut product = [0.0; CONVOLUTION_LEN];
        for i in 0..self.len {
            for j in 0..other.len {
                product[i + j] += self.values[i] * other.values[j];
            }
        }
        truncate(&product, self.mono + other.mono)
    }
}

/// The `MAX_ISOTOPE_LEN` peaks around the monoisotopic peak.
///
/// The window grows to the side of the larger peak, and stops at the ends of the distribution.
fn truncate(isotopes: &[f64; CONVOLUTION_LEN], mono: i64) -> Distribution {
    let length = CONVOLUTION_LEN as i64;
    let mut start = mono - 1;
    let mut end = mono + 1;
    while start >= 0 && end < length && (end - start - 1) < MAX_ISOTOPE_LEN as i64 {
        if isotopes[end as usize] >= isotopes[start as usize] {
            end += 1;
        } else {
            start -= 1;
        }
    }
    if end - start - 1 < MAX_ISOTOPE_LEN as i64 {
        if start == -1 {
            end = MAX_ISOTOPE_LEN as i64;
        } else if end == length {
            start = length - MAX_ISOTOPE_LEN as i64 - 1;
        }
    }
    let first = (start + 1) as usize;
    let last = (end as usize).min(CONVOLUTION_LEN);
    Distribution::from_slice(&isotopes[first..last], mono - start - 1)
}

/// The chemical constants, and the per-element distributions built from them.
#[pyclass]
pub struct PrecursorIsotopes {
    /// Distribution of `count` atoms of each element, for counts up to the maximum of the element.
    element_counts: Vec<Vec<Distribution>>,
    /// Distribution of one atom of each element, for counts above the maximum.
    element_single: Vec<Distribution>,
    /// Whether the element has a pre-built table, so that a count above it is clipped.
    element_has_table: Vec<bool>,
    /// Atoms of each element in each amino acid, indexed by the ASCII code of the amino acid.
    amino_acid_composition: Vec<i32>,
    /// Atoms of each element in each modification.
    modification_composition: Vec<i32>,
    num_elements: usize,
}

impl PrecursorIsotopes {
    /// The distribution of `count` atoms of one element.
    ///
    /// An element with a table is clipped to the largest count in it, as alphaBase does. A non-canonical amino acid
    /// holds a million carbon atoms, which stands for a mass that no search can identify.
    fn element_distribution(&self, element: usize, count: usize) -> Distribution {
        let counts = &self.element_counts[element];
        if self.element_has_table[element] {
            return counts[count.min(counts.len() - 1)];
        }
        if count < counts.len() {
            return counts[count];
        }
        // Repeated doubling, as alphaBase does it for an element without a table.
        let mut result = Distribution::empty();
        let mut power = self.element_single[element];
        let mut remaining = count;
        while remaining > 0 {
            if remaining % 2 == 1 {
                result = result.convolve(&power);
            }
            remaining /= 2;
            if remaining > 0 {
                power = power.convolve(&power);
            }
        }
        result
    }

    /// The isotope distribution of one precursor.
    fn precursor_distribution(&self, sequence: &[u8], modifications: &[i32]) -> Distribution {
        let mut atoms = vec![0i64; self.num_elements];
        for &code in sequence {
            let row = (code as usize) * self.num_elements;
            for element in 0..self.num_elements {
                atoms[element] += self.amino_acid_composition[row + element] as i64;
            }
        }
        for &modification in modifications {
            let row = (modification as usize) * self.num_elements;
            for element in 0..self.num_elements {
                atoms[element] += self.modification_composition[row + element] as i64;
            }
        }
        let mut distribution = Distribution::empty();
        for (element, &count) in atoms.iter().enumerate() {
            if count > 0 {
                distribution =
                    distribution.convolve(&self.element_distribution(element, count as usize));
            }
        }
        distribution
    }
}

/// The peaks of one precursor that the output keeps, and the position of its monoisotopic peak among them.
///
/// The monoisotopic peak is always kept. The window around it is as wide on each side as `num_isotopes` allows.
fn kept_peaks(distribution: &Distribution, num_isotopes: usize) -> (Vec<f64>, i32) {
    let left = num_isotopes / 2;
    let right = if num_isotopes % 2 == 0 {
        left
    } else {
        left + 1
    };
    let mono = distribution.mono;
    let length = distribution.len as i64;
    let (start, mono_index) = if mono < left as i64 {
        (0, mono)
    } else if mono + right as i64 >= length {
        (
            (length - num_isotopes as i64).max(0),
            num_isotopes as i64 + mono - length + 1,
        )
    } else {
        (mono - left as i64, left as i64)
    };
    let start = start as usize;
    let mut peaks = vec![0.0; num_isotopes];
    let available = distribution.len.saturating_sub(start).min(num_isotopes);
    peaks[..available].copy_from_slice(&distribution.values[start..start + available]);
    (peaks, mono_index as i32)
}

#[pymethods]
impl PrecursorIsotopes {
    /// Build the per-element distributions from the chemical constants.
    ///
    /// `element_distribution` and `element_mono` hold one row per element. `max_element_count` is the largest atom
    /// count that gets a pre-built distribution. `amino_acid_composition` has one row per ASCII code.
    #[new]
    fn new(
        element_distribution: PyReadonlyArray2<f64>,
        element_mono: PyReadonlyArray1<i64>,
        max_element_count: PyReadonlyArray1<i64>,
        amino_acid_composition: PyReadonlyArray2<i32>,
        modification_composition: PyReadonlyArray2<i32>,
    ) -> PyResult<Self> {
        let element_distribution = element_distribution.as_array();
        let element_mono = element_mono.as_array();
        let max_element_count = max_element_count.as_array();
        let amino_acid_composition = amino_acid_composition.as_array();
        let modification_composition = modification_composition.as_array();

        let num_elements = element_distribution.nrows();
        if element_mono.len() != num_elements || max_element_count.len() != num_elements {
            return Err(PyValueError::new_err(
                "element_mono and max_element_count must have one entry per element",
            ));
        }
        if amino_acid_composition.nrows() != NUM_AMINO_ACID_CODES
            || amino_acid_composition.ncols() != num_elements
        {
            return Err(PyValueError::new_err(
                "amino_acid_composition must be of shape (128, number of elements)",
            ));
        }
        if modification_composition.ncols() != num_elements {
            return Err(PyValueError::new_err(
                "modification_composition must have one column per element",
            ));
        }

        let element_single: Vec<Distribution> = (0..num_elements)
            .map(|element| {
                let row: Vec<f64> = element_distribution.row(element).to_vec();
                Distribution::from_slice(&row, element_mono[element])
            })
            .collect();

        let element_has_table: Vec<bool> = (0..num_elements)
            .map(|element| max_element_count[element] > DEFAULT_MAX_ELEMENT_COUNT)
            .collect();

        let element_counts: Vec<Vec<Distribution>> = (0..num_elements)
            .into_par_iter()
            .map(|element| {
                let max_count = max_element_count[element].max(1) as usize;
                let mut counts = Vec::with_capacity(max_count + 1);
                counts.push(Distribution::empty());
                counts.push(element_single[element]);
                for count in 2..=max_count {
                    let previous = counts[count - 1];
                    counts.push(previous.convolve(&element_single[element]));
                }
                counts
            })
            .collect();

        Ok(Self {
            element_counts,
            element_single,
            element_has_table,
            amino_acid_composition: amino_acid_composition.iter().copied().collect(),
            modification_composition: modification_composition.iter().copied().collect(),
            num_elements,
        })
    }

    /// The isotope distribution of every precursor.
    ///
    /// The sequences are the concatenated amino acid codes of all precursors, and `sequence_offsets` holds the start
    /// of each sequence and the total length. The modifications are indices into `modification_composition`, in the
    /// same layout. Peaks below `min_intensity` of the distribution are dropped before the window is cut.
    /// With `normalize_to_sum` the peaks of a precursor sum to 1, otherwise its monoisotopic peak is 1.
    #[pyo3(signature = (sequences, sequence_offsets, modifications, modification_offsets, num_isotopes, min_intensity, normalize_to_sum))]
    #[allow(clippy::too_many_arguments)]
    fn calculate<'py>(
        &self,
        py: Python<'py>,
        sequences: PyReadonlyArray1<u8>,
        sequence_offsets: PyReadonlyArray1<i64>,
        modifications: PyReadonlyArray1<i32>,
        modification_offsets: PyReadonlyArray1<i64>,
        num_isotopes: usize,
        min_intensity: f64,
        normalize_to_sum: bool,
    ) -> PyResult<(Bound<'py, PyArray2<f32>>, Bound<'py, PyArray1<i32>>)> {
        let sequences = sequences.as_slice()?;
        let sequence_offsets = sequence_offsets.as_slice()?;
        let modifications = modifications.as_slice()?;
        let modification_offsets = modification_offsets.as_slice()?;

        if num_isotopes == 0 || num_isotopes > MAX_ISOTOPE_LEN {
            return Err(PyValueError::new_err(
                "num_isotopes must be between 1 and MAX_ISOTOPE_LEN",
            ));
        }
        let num_precursors = sequence_offsets.len().saturating_sub(1);
        if modification_offsets.len() != sequence_offsets.len() {
            return Err(PyValueError::new_err(
                "sequence_offsets and modification_offsets must have the same length",
            ));
        }

        let mut peaks = vec![0.0f32; num_precursors * num_isotopes];
        let mut mono_indices = vec![0i32; num_precursors];

        py.detach(|| {
            peaks
                .par_chunks_mut(num_isotopes)
                .zip(mono_indices.par_iter_mut())
                .enumerate()
                .for_each(|(precursor, (peaks, mono_index))| {
                    let sequence = &sequences[sequence_offsets[precursor] as usize
                        ..sequence_offsets[precursor + 1] as usize];
                    let modifications = &modifications[modification_offsets[precursor] as usize
                        ..modification_offsets[precursor + 1] as usize];
                    let mut distribution = self.precursor_distribution(sequence, modifications);
                    for value in distribution.values.iter_mut() {
                        if *value <= min_intensity {
                            *value = 0.0;
                        }
                    }
                    let (values, mono) = kept_peaks(&distribution, num_isotopes);
                    let scale = if normalize_to_sum {
                        values.iter().sum::<f64>()
                    } else {
                        values[(mono as usize).min(num_isotopes - 1)]
                    };
                    let scale = if scale > 0.0 { scale } else { 1.0 };
                    for (peak, value) in peaks.iter_mut().zip(values.iter()) {
                        *peak = (value / scale) as f32;
                    }
                    *mono_index = mono;
                });
        });

        let peaks = PyArray2::from_vec2(
            py,
            &peaks
                .chunks(num_isotopes)
                .map(|chunk| chunk.to_vec())
                .collect::<Vec<_>>(),
        )
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Ok((peaks, PyArray1::from_vec(py, mono_indices)))
    }
}

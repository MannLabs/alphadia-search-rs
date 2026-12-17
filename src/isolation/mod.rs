//! Which isolation windows record the fragment signal of a precursor, and how much of it.
//!
//! A precursor has the isotope peaks k = 0, 1, .. at `m/z + k * 1.00336 / z`. The quadrupole transmits a peak with
//! the transmission `T_w(m/z)` of window w. The edges of a window are not sharp, so that a peak near the limit of two
//! windows is recorded by both, and the isotope peaks of one precursor are recorded by different windows.
//!
//! The heavy atoms of the precursor are on the fragment or on the rest of the precursor, in proportion to the masses
//! of the two parts. With `p_n(m)` the abundance of the isotope peak n of a peptide part of mass m relative to its
//! monoisotopic peak (see `isotope_pattern`), the expected signal of the isotope peak j of fragment f in the scans of
//! window w, relative to the monoisotopic signal of the fragment of the fully transmitted precursor, is
//!
//! ```text
//! E(w, f, j) = p_j(m_f) * sum over the precursor peaks k >= j of T_w(m/z_k) * p_(k-j)(m_precursor - m_f)
//! ```
//!
//! `matched_filter` combines the XICs of all (window, isotope peak) rows of a fragment into one estimate of its
//! signal. The model uses the precursor m/z and charge (as isotope spacing only), the fragment m/z and charge, and
//! the isolation windows. A decoy has the precursor m/z and charge of its target, so that targets and decoys get the
//! same windows and weights.

use numpy::ndarray::Array2;

use crate::constants::{AVERAGINE_MPLUS1_RATIO_PER_DA, ISOTOPE_SPACING, PROTON_MASS};
use crate::dense_xic_observation::XicExtractor;
use crate::isotope::{isotope_mz, IsotopeOffset, MONOISOTOPIC, MPLUS1};
use crate::precursor::Precursor;
use crate::traits::{DIADataTrait, QuadrupoleObservationTrait, SelectedObservation};

/// Precursor isotope peaks in the model: M0 to M+4. The peaks above M+4 hold less than 2 % of a 3 kDa peptide.
pub const N_PRECURSOR_ISOTOPES: usize = 5;
/// Index of the window of the monoisotopic precursor peak in `IsolatedPrecursor::windows`
pub const OWN_WINDOW: usize = 0;
/// Expected number of atoms with two more neutrons (18O, 34S) per Da of an averagine peptide:
/// (1.4773 O * 0.00205 + 0.0417 S * 0.0425) / 111.1254 Da.
const AVERAGINE_PLUS2_ATOMS_PER_DA: f64 = 4.32e-5;
/// Rows with a smaller expected signal are not extracted. Such a row has a small weight in the matched filter, but
/// its window can record a different precursor at the full intensity of that precursor, which the small weight
/// does not remove. On the Astral ProteoBench runs, 0.01 instead of 0.05 gave 0.5 % fewer precursors and a larger
/// CV.
pub const MIN_EXTRACTED_SIGNAL: f64 = 0.05;
/// Windows whose transmission of every isotope peak is smaller are not part of the isolation of a precursor
const MIN_TRANSMISSION: f64 = 1e-3;
/// Smallest expected signal that is kept as a number, so that a weight or a library intensity stays above 0
const MIN_EXPECTED: f64 = 1e-4;

/// Transmission of the quadrupole at m/z x for a window with the nominal limits `lower` and `upper`: the product of
/// a normal CDF at each edge.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Transmission {
    /// m/z of 50 % transmission at the lower edge, relative to the nominal lower limit
    pub lower_shift: f64,
    /// width (standard deviation) of the lower edge, 0 for a sharp edge
    pub lower_sigma: f64,
    /// m/z of 50 % transmission at the upper edge, relative to the nominal upper limit
    pub upper_shift: f64,
    /// width (standard deviation) of the upper edge, 0 for a sharp edge
    pub upper_sigma: f64,
}

impl Transmission {
    /// Fit to the fragment signal of 15,000 precursors in the raw data of the Astral ProteoBench runs (2 Th
    /// windows): the lower edge is sharp, the upper edge is soft and transmits 63 % at the nominal upper limit and
    /// 39 % at 0.2 Th above it.
    pub const ASTRAL: Self = Self {
        lower_shift: -0.047,
        lower_sigma: 0.0806,
        upper_shift: 0.1085,
        upper_sigma: 0.319,
    };
    /// Transmission 1 inside the nominal limits and 0 outside.
    pub const BOX: Self = Self {
        lower_shift: 0.0,
        lower_sigma: 0.0,
        upper_shift: 0.0,
        upper_sigma: 0.0,
    };

    /// Distance beyond the nominal limits up to which the transmission can be above `MIN_TRANSMISSION`.
    fn reach(&self) -> f64 {
        const Z: f64 = 3.1; // 1 - Phi(3.1) < 1e-3
        (self.lower_shift.abs() + Z * self.lower_sigma)
            .max(self.upper_shift.abs() + Z * self.upper_sigma)
    }

    /// With sharp edges, the window is `lower <= mz < upper`, like `DIAData::get_valid_observations`.
    pub fn at(&self, mz: f64, lower: f64, upper: f64) -> f64 {
        edge(mz - lower - self.lower_shift, self.lower_sigma, true)
            * edge(upper + self.upper_shift - mz, self.upper_sigma, false)
    }
}

impl Default for Transmission {
    fn default() -> Self {
        Self::ASTRAL
    }
}

/// Transmission at distance `inside` from an edge (positive: inside the window). A sharp edge (`sigma` 0) transmits
/// at distance 0 only if `closed`.
fn edge(inside: f64, sigma: f64, closed: bool) -> f64 {
    if sigma > 0.0 {
        0.5 * libm::erfc(-inside / sigma * std::f64::consts::FRAC_1_SQRT_2)
    } else if inside > 0.0 || (closed && inside == 0.0) {
        1.0
    } else {
        0.0
    }
}

/// The nominal limits of one isolation window and the observations of the window.
type WindowObservations<T> = ([f32; 2], Vec<SelectedObservation<T>>);

/// The isolation windows of a run: the distinct nominal limits of its quadrupole observations, sorted by the lower
/// limit, with the observations of each and their scan filters.
pub struct IsolationWindows<T: DIADataTrait> {
    windows: Vec<WindowObservations<T>>,
    /// largest width of a window, to find the windows near an m/z
    max_width: f32,
}

impl<T: DIADataTrait> IsolationWindows<T> {
    /// The isolation windows of the run if `enabled`. A run whose observations have no single isolation window
    /// gets None with a warning, so that it is scored and quantified in the own window only, with its scan filters.
    pub fn if_enabled(enabled: bool, dia_data: &T) -> Option<Self> {
        if !enabled {
            return None;
        }
        let windows = Self::new(dia_data);
        if windows.is_none() {
            eprintln!(
                "Warning: isolation_windows is not used: the scans of an observation have different isolation windows"
            );
        }
        windows
    }

    /// None if an observation has no single isolation window (see `QuadrupoleObservationTrait::isolation_window`).
    pub fn new(dia_data: &T) -> Option<Self> {
        let mut windows: Vec<WindowObservations<T>> = Vec::new();
        for (index, obs) in dia_data.quadrupole_observations().iter().enumerate() {
            let (limits, scan_filter) = obs.isolation_window()?;
            match windows.iter_mut().find(|(l, _)| *l == limits) {
                Some((_, observations)) => observations.push((index, scan_filter)),
                None => windows.push((limits, vec![(index, scan_filter)])),
            }
        }
        windows.sort_by(|a, b| a.0[0].total_cmp(&b.0[0]).then(a.0[1].total_cmp(&b.0[1])));
        let max_width = windows
            .iter()
            .map(|(l, _)| l[1] - l[0])
            .fold(0.0f32, f32::max);
        Some(Self { windows, max_width })
    }

    /// The isolation of a precursor. None if no window holds the precursor m/z or the charge is unknown (0).
    pub fn isolate(
        &self,
        precursor_mz: f32,
        charge: u8,
        transmission: &Transmission,
    ) -> Option<IsolatedPrecursor<'_, T>> {
        if charge == 0 {
            return None;
        }
        let peaks: [f64; N_PRECURSOR_ISOTOPES] = std::array::from_fn(|k| {
            (precursor_mz + k as f32 * ISOTOPE_SPACING / charge as f32) as f64
        });
        let reach = transmission.reach();
        let (first, last) = (peaks[0] - reach, peaks[N_PRECURSOR_ISOTOPES - 1] + reach);
        let begin = self
            .windows
            .partition_point(|(l, _)| (l[0] as f64) < first - self.max_width as f64);
        let end = self.windows.partition_point(|(l, _)| (l[0] as f64) <= last);

        let mut own = None;
        let mut windows = Vec::new();
        for (limits, observations) in &self.windows[begin..end] {
            let (lower, upper) = (limits[0] as f64, limits[1] as f64);
            if upper < first {
                continue;
            }
            // the own window is the window of the XIC extraction (`DIAData::get_valid_observations`)
            let holds = own.is_none() && limits[0] <= precursor_mz && limits[1] > precursor_mz;
            let transmitted: [f64; N_PRECURSOR_ISOTOPES] =
                std::array::from_fn(|k| transmission.at(peaks[k], lower, upper));
            if !holds && transmitted.iter().all(|&t| t < MIN_TRANSMISSION) {
                continue;
            }
            if holds {
                own = Some(windows.len());
            }
            windows.push(IsolatedWindow {
                observations,
                transmission: transmitted,
            });
        }
        windows.swap(OWN_WINDOW, own?);
        Some(IsolatedPrecursor {
            mass: (precursor_mz - PROTON_MASS) * charge as f32,
            windows,
        })
    }
}

/// One isolation window that transmits a part of a precursor.
pub struct IsolatedWindow<'a, T: DIADataTrait> {
    /// the quadrupole observations of the window, each with its scan filter
    pub observations: &'a [SelectedObservation<T>],
    /// transmission of each precursor isotope peak, 0 to 1
    pub transmission: [f64; N_PRECURSOR_ISOTOPES],
}

/// One (window, fragment, fragment isotope peak) with expected signal.
#[derive(Clone, Copy, Debug)]
pub struct SignalRow {
    /// index into `IsolatedPrecursor::windows`
    pub window: usize,
    /// index of the fragment in the precursor
    pub fragment: usize,
    pub isotope: IsotopeOffset,
    /// expected signal relative to the monoisotopic signal of the fragment of the fully transmitted precursor
    pub expected: f64,
}

impl SignalRow {
    pub fn mz(&self, precursor: &Precursor) -> f32 {
        isotope_mz(
            precursor.fragment_mz[self.fragment],
            precursor.fragment_charge[self.fragment],
            self.isotope,
        )
    }
}

/// The isotope patterns of a fragment and of the rest of its precursor (see `isotope_pattern`).
type SplitPattern = ([f64; N_PRECURSOR_ISOTOPES], [f64; N_PRECURSOR_ISOTOPES]);

/// The isolation of one precursor (see `IsolationWindows::isolate`): the windows that transmit at least one of its
/// isotope peaks. The window whose nominal limits hold the monoisotopic m/z is first (`OWN_WINDOW`).
pub struct IsolatedPrecursor<'a, T: DIADataTrait> {
    /// neutral monoisotopic mass
    mass: f32,
    pub windows: Vec<IsolatedWindow<'a, T>>,
}

impl<T: DIADataTrait> IsolatedPrecursor<'_, T> {
    /// Expected signal of the isotope peak `isotope` of a fragment in the scans of `window`, relative to the
    /// monoisotopic signal of the fragment of the fully transmitted precursor.
    pub fn expected(
        &self,
        window: usize,
        fragment_mz: f32,
        fragment_charge: u8,
        isotope: IsotopeOffset,
    ) -> f64 {
        self.expected_with(
            window,
            &self.split_pattern(fragment_mz, fragment_charge),
            isotope,
        )
    }

    fn split_pattern(&self, fragment_mz: f32, fragment_charge: u8) -> SplitPattern {
        let fragment_mass =
            ((fragment_mz - PROTON_MASS) * fragment_charge.max(1) as f32).clamp(0.0, self.mass);
        (
            isotope_pattern(fragment_mass),
            isotope_pattern(self.mass - fragment_mass),
        )
    }

    fn expected_with(&self, window: usize, pattern: &SplitPattern, isotope: IsotopeOffset) -> f64 {
        let (fragment, rest) = pattern;
        let j = (isotope.max(0) as usize).min(N_PRECURSOR_ISOTOPES - 1);
        let transmission = &self.windows[window].transmission;
        fragment[j]
            * (j..N_PRECURSOR_ISOTOPES)
                .map(|k| transmission[k] * rest[k - j])
                .sum::<f64>()
    }

    /// Expected ratio of the M+1 signal to the M0 signal of a fragment in the scans of the own window.
    pub fn own_window_mplus1_ratio(&self, fragment_mz: f32, fragment_charge: u8) -> f32 {
        let pattern = self.split_pattern(fragment_mz, fragment_charge);
        let m0 = self.expected_with(OWN_WINDOW, &pattern, MONOISOTOPIC);
        let m1 = self.expected_with(OWN_WINDOW, &pattern, MPLUS1);
        (m1 / m0.max(MIN_EXPECTED)) as f32
    }

    /// The signal rows of the fragments of `precursor` with an expected signal of at least `MIN_EXTRACTED_SIGNAL`.
    ///
    /// The monoisotopic rows of the own window are always rows: they are the fragments of the library. Rows of the
    /// isotope peaks above M0 exist only for the fragments that `isotope_eligible` marks (see
    /// `isotope_eligible_fragments`), up to `max_fragment_isotope`.
    pub fn signal_rows(
        &self,
        precursor: &Precursor,
        isotope_eligible: &[bool],
        max_fragment_isotope: IsotopeOffset,
    ) -> Vec<SignalRow> {
        let patterns: Vec<SplitPattern> = (0..precursor.fragment_mz.len())
            .map(|i| self.split_pattern(precursor.fragment_mz[i], precursor.fragment_charge[i]))
            .collect();
        let mut rows = Vec::with_capacity(2 * self.windows.len() * patterns.len());
        for window in 0..self.windows.len() {
            for fragment in 0..precursor.fragment_mz.len() {
                for isotope in MONOISOTOPIC..=max_fragment_isotope {
                    if isotope > MONOISOTOPIC && !isotope_eligible[fragment] {
                        continue;
                    }
                    let expected = self.expected_with(window, &patterns[fragment], isotope);
                    let is_library_row = window == OWN_WINDOW && isotope == MONOISOTOPIC;
                    if expected >= MIN_EXTRACTED_SIGNAL || is_library_row {
                        rows.push(SignalRow {
                            window,
                            fragment,
                            isotope,
                            expected: expected.max(MIN_EXPECTED),
                        });
                    }
                }
            }
        }
        rows
    }

    /// Whether each window was acquired in each cycle of `cycle_start..cycle_stop`: windows x cycles. None if every
    /// window was acquired in every cycle of the run, as in a run with one time segment.
    pub fn acquired(
        &self,
        dia_data: &T,
        cycle_start: usize,
        cycle_stop: usize,
    ) -> Option<Array2<bool>> {
        let observations = || {
            self.windows
                .iter()
                .flat_map(|window| window.observations.iter().map(|&(idx, _)| idx))
        };
        if observations().all(|idx| dia_data.acquired_cycles(idx).is_none()) {
            return None;
        }
        let mut acquired = Array2::from_elem((self.windows.len(), cycle_stop - cycle_start), false);
        for (window_index, window) in self.windows.iter().enumerate() {
            for &(idx, _) in window.observations {
                match dia_data.acquired_cycles(idx) {
                    None => acquired.row_mut(window_index).fill(true),
                    Some(ranges) => {
                        for range in ranges {
                            let (start, stop) =
                                (range.start.max(cycle_start), range.end.min(cycle_stop));
                            for cycle in start..stop.max(start) {
                                acquired[[window_index, cycle - cycle_start]] = true;
                            }
                        }
                    }
                }
            }
        }
        Some(acquired)
    }

    /// The XIC and the observed m/z of each row: rows x cycles.
    pub fn extract(
        &self,
        dia_data: &T,
        precursor: &Precursor,
        rows: &[SignalRow],
        cycle_start: usize,
        cycle_stop: usize,
        mass_tolerance: f32,
    ) -> (Array2<f32>, Array2<f32>) {
        let shape = (rows.len(), cycle_stop - cycle_start);
        let mut xic = Array2::zeros(shape);
        let mut mz = Array2::zeros(shape);
        self.fill_xics(
            dia_data,
            precursor,
            rows,
            (cycle_start, cycle_stop),
            mass_tolerance,
            &mut xic,
            Some(&mut mz),
            |_| true,
        );
        (xic, mz)
    }

    /// Adds the XIC of each row in the windows that `extract_window` selects to that row of `xic` (rows x cycles),
    /// and fills its observed m/z into `mz`.
    #[allow(clippy::too_many_arguments)]
    pub fn fill_xics(
        &self,
        dia_data: &T,
        precursor: &Precursor,
        rows: &[SignalRow],
        (cycle_start, cycle_stop): (usize, usize),
        mass_tolerance: f32,
        xic: &mut Array2<f32>,
        mut mz: Option<&mut Array2<f32>>,
        extract_window: impl Fn(usize) -> bool,
    ) {
        for (window_index, window) in self.windows.iter().enumerate() {
            if !extract_window(window_index) {
                continue;
            }
            let window_rows = rows
                .iter()
                .enumerate()
                .filter(move |(_, row)| row.window == window_index)
                .map(|(index, row)| (index, row.mz(precursor)));
            let extractor = XicExtractor::for_observations(
                dia_data,
                window.observations,
                cycle_start,
                cycle_stop,
                mass_tolerance,
            );
            match mz.as_deref_mut() {
                Some(mz) => extractor.fill_rows_with_mz(xic, mz, window_rows),
                None => extractor.fill_rows(xic, window_rows),
            }
        }
    }

    /// The weight of each quadrupole observation in the sum of the matched-filter estimates of all fragments (see
    /// `matched_filter` with one group per fragment), divided by the number of fragments. With one window and one
    /// fully transmitted row per fragment, every weight is 1.
    pub fn observation_weights(&self, rows: &[SignalRow], n_fragments: usize) -> Vec<(usize, f32)> {
        let mut norm = vec![0.0f64; n_fragments];
        for row in rows {
            norm[row.fragment] += row.expected * row.expected;
        }
        let mut window_weight = vec![0.0f64; self.windows.len()];
        for row in rows {
            if norm[row.fragment] > 0.0 {
                window_weight[row.window] += row.expected / norm[row.fragment];
            }
        }
        self.windows
            .iter()
            .zip(window_weight)
            .flat_map(|(window, weight)| {
                let weight = (weight / n_fragments.max(1) as f64) as f32;
                window
                    .observations
                    .iter()
                    .map(move |&(idx, _)| (idx, weight))
            })
            .collect()
    }
}

/// Matched-filter estimate of the signal of the fully transmitted precursor, per group of rows.
///
/// A row r of group g observes `x_r = a_g * E_r + noise`, with the same noise in each row. The least-squares
/// estimate of `a_g` is `sum(E_r x_r) / sum(E_r^2)`. Rows with a small expected signal get a small weight, so that a
/// window that records little of the precursor adds little of the signal of other precursors.
///
/// Returns the groups in sorted order with the summed expected signal of their rows and their estimated XICs. With
/// `mz`, also the observed m/z of each cycle: the m/z of the row with the largest weighted intensity, of the
/// monoisotopic rows only if `monoisotopic_mz`.
///
/// With `acquired` (windows x cycles, see `IsolatedPrecursor::acquired`), the estimate of a cycle uses only the rows
/// of the windows acquired in that cycle: in a run with time segments, a window of another segment has no scans in
/// the cycle and is no observation of zero signal.
pub fn matched_filter<K: Ord + Copy>(
    rows: &[SignalRow],
    xic: &Array2<f32>,
    mz: Option<&Array2<f32>>,
    key: impl Fn(&SignalRow) -> K,
    monoisotopic_mz: bool,
    acquired: Option<&Array2<bool>>,
) -> (Vec<(K, f64)>, Array2<f32>, Option<Array2<f32>>) {
    let mut keys: Vec<K> = rows.iter().map(&key).collect();
    keys.sort_unstable();
    keys.dedup();
    let shape = (keys.len(), xic.ncols());
    let mut estimate = Array2::<f32>::zeros(shape);
    let mut with_mz = mz.map(|mz| (mz, Array2::<f32>::zeros(shape), Array2::<f32>::zeros(shape)));
    let mut norm = vec![0.0f64; keys.len()];
    let mut total = vec![0.0f64; keys.len()];
    for (index, row) in rows.iter().enumerate() {
        let group = keys.binary_search(&key(row)).expect("every row has a key");
        norm[group] += row.expected * row.expected;
        total[group] += row.expected;
        let weight = row.expected as f32;
        let mut target = estimate.row_mut(group);
        target.scaled_add(weight, &xic.row(index));
        if let Some((mz, estimate_mz, highest)) = with_mz.as_mut() {
            if monoisotopic_mz && row.isotope != MONOISOTOPIC {
                continue;
            }
            for cycle in 0..xic.ncols() {
                let value = weight * xic[[index, cycle]];
                if value > highest[[group, cycle]] {
                    highest[[group, cycle]] = value;
                    estimate_mz[[group, cycle]] = mz[[index, cycle]];
                }
            }
        }
    }
    match acquired {
        None => {
            for (group, &n) in norm.iter().enumerate() {
                if n > 0.0 {
                    estimate.row_mut(group).mapv_inplace(|v| v / n as f32);
                }
            }
        }
        Some(acquired) => {
            let mut cycle_norm = Array2::<f64>::zeros(shape);
            for row in rows {
                let group = keys.binary_search(&key(row)).expect("every row has a key");
                for (cycle, &is_acquired) in acquired.row(row.window).iter().enumerate() {
                    if is_acquired {
                        cycle_norm[[group, cycle]] += row.expected * row.expected;
                    }
                }
            }
            for (value, &n) in estimate.iter_mut().zip(&cycle_norm) {
                if n > 0.0 {
                    *value /= n as f32;
                }
            }
        }
    }
    let estimate_mz = with_mz.map(|(_, estimate_mz, _)| estimate_mz);
    (keys.into_iter().zip(total).collect(), estimate, estimate_mz)
}

/// Abundance of the isotope peaks 0 to 4 of an averagine peptide part of `mass`, relative to its monoisotopic peak.
///
/// The number of atoms with one more neutron (13C, 15N, 2H, 17O, 33S) and the number with two more (18O, 34S) are
/// Poisson distributed with means in proportion to the mass. The isotope peak n holds all combinations of a
/// one-neutron atoms and b two-neutron atoms with a + 2 b = n. Because both numbers are Poisson, the pattern of a
/// precursor is the convolution of the patterns of its fragment and of the rest.
pub(crate) fn isotope_pattern(mass: f32) -> [f64; N_PRECURSOR_ISOTOPES] {
    let one = AVERAGINE_MPLUS1_RATIO_PER_DA as f64 * mass.max(0.0) as f64;
    let two = AVERAGINE_PLUS2_ATOMS_PER_DA * mass.max(0.0) as f64;
    [
        1.0,
        one,
        one * one / 2.0 + two,
        one.powi(3) / 6.0 + one * two,
        one.powi(4) / 24.0 + one * one * two / 2.0 + two * two / 2.0,
    ]
}

#[cfg(test)]
mod tests;

//! How crowded the apex scan of a candidate is with other candidates, and how many of them match the same peaks.
//!
//! The apex scan of a candidate is the MS2 signal of its window group (`crate::window_groups`) in its apex cycle,
//! the same place in which the window-share block compares candidates. A scan with many peaks matches the fragments
//! of many library precursors by chance, so false candidates collect in such scans. A candidate in a scan that it
//! shares with few other candidates is thus more likely to be correct.
//!
//! The peaks that a false candidate matches are the common ones, which also match many other library precursors.
//! Most fragments of a correct candidate match peaks that no other candidate matches. If others do match them, it is
//! usually better than they are: `claim_margin` compares it with the best of them.
//!
//! The features need all scored candidates, so they are set after the per-candidate scoring. They count targets and
//! decoys alike and use no labels.

use rayon::prelude::*;
use std::ops::RangeInclusive;

use crate::peak_group_scoring::cross_candidate::CrossCandidateInput;
use crate::peak_group_scoring::feature_block::feature_block;
use crate::peak_group_scoring::features::CandidateFeature;
use crate::peak_group_scoring::window_share::WindowShareEntry;
use crate::window_groups::NO_WINDOW_GROUP;

feature_block! {
    /// The scan-context features of one candidate. They are 0 for a candidate outside every isolation window.
    pub struct ScanContextFeatures {
        /// log10 of the number of scored candidates with the same apex scan
        pub scan_log_candidates: f32,
        /// sum over the matched peaks of 1 / number of scored candidates that match the peak. A peak that many
        /// candidates match is weak evidence for each of them.
        pub claim_rarity: f32,
        /// `claim_rarity` with each peak weighted with the library intensity share of the fragments that match it
        pub claim_rarity_lib: f32,
        /// `claim_rarity` per matched peak
        pub claim_rarity_mean: f32,
        /// claim quality (`claim_quality`) minus that of the best rival, averaged over the matched peaks with their
        /// library intensity shares as weights. A rival is another candidate that matches the same peak, or a peak at
        /// this m/z in the cycle before or after: the same ion, if the rival has its apex one cycle off.
        pub claim_margin: f32,
    }
}

/// Peaks in neighbouring cycles are the same ion if their m/z indices (steps of 1 ppm) differ by at most this.
const SAME_ION_MZ_STEPS: u32 = 2;

/// One peak of one spectrum, packed into 64 bits: quadrupole observation (16 bits), cycle (16 bits) and m/z index
/// (32 bits). It is held for every matched fragment of every candidate, so it is kept small.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Peak(u64);

impl Peak {
    pub fn new(observation: usize, cycle: usize, mz_idx: usize) -> Self {
        let observation =
            u16::try_from(observation).expect("more quadrupole observations than u16 holds");
        let cycle = u16::try_from(cycle).expect("more cycles than u16 holds");
        let mz_idx = u32::try_from(mz_idx).expect("more m/z indices than u32 holds");
        Self(((observation as u64) << 48) | ((cycle as u64) << 32) | mz_idx as u64)
    }

    /// The peaks that are the same ion in `cycle`, a cycle next to that of this peak.
    fn same_ion_in(self, cycle: u32) -> RangeInclusive<Self> {
        let mz_idx = self.0 as u32;
        let in_cycle = (self.0 >> 48 << 48) | ((cycle as u64) << 32);
        let peak = |mz_idx: u32| Self(in_cycle | mz_idx as u64);
        peak(mz_idx.saturating_sub(SAME_ION_MZ_STEPS))
            ..=peak(mz_idx.saturating_add(SAME_ION_MZ_STEPS))
    }
}

/// A peak that a candidate matches, with the library intensity share of its fragments that match the peak.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MatchedPeak {
    pub peak: Peak,
    pub library_share: f32,
}

/// The distinct peaks of `matches`. Two fragments of one candidate can match the same peak; the candidate claims it
/// once, with the library intensity of both.
pub fn distinct_peaks(matches: impl IntoIterator<Item = MatchedPeak>) -> Vec<MatchedPeak> {
    let mut matches: Vec<MatchedPeak> = matches.into_iter().collect();
    matches.sort_unstable_by_key(|matched| matched.peak);
    matches.dedup_by(|next, kept| {
        let same = next.peak == kept.peak;
        if same {
            kept.library_share += next.library_share;
        }
        same
    });
    matches
}

/// The apex scan of a candidate: its window group and apex cycle. None outside every isolation window.
fn apex_scan(entry: &WindowShareEntry) -> Option<(u32, u32)> {
    (entry.window_group != NO_WINDOW_GROUP).then_some((entry.window_group, entry.apex_cycle))
}

/// How well the fragments of a candidate support it, to rank the candidates that match the same peak: the geometric
/// mean of their library-weighted pair correlation and mass accuracy.
fn claim_quality(feature: &CandidateFeature) -> f32 {
    feature.ion_coverage.map_or(0.0, |ion_coverage| {
        (ion_coverage.pair_correlation_lib.max(0.0) * ion_coverage.mass_accuracy_lib).sqrt()
    })
}

/// A peak with the candidates that match it: their number and the two highest claim qualities among them (0 without a
/// second candidate).
struct ClaimedPeak {
    peak: Peak,
    claimants: usize,
    best: f32,
    second: f32,
}

/// The candidates with their apex in one cycle, as indices, and what they claim. All peaks of a candidate are in its
/// apex cycle.
struct ApexCycle<'a> {
    cycle: u32,
    members: &'a [usize],
    /// the apex scan of each candidate, sorted
    scans: Vec<(u32, u32)>,
    /// the distinct matched peaks, sorted
    peaks: Vec<ClaimedPeak>,
}

impl<'a> ApexCycle<'a> {
    fn new(members: &'a [usize], inputs: &[CrossCandidateInput], qualities: &[f32]) -> Self {
        let mut scans: Vec<_> = (members.iter())
            .filter_map(|&i| apex_scan(&inputs[i].window_share))
            .collect();
        scans.sort_unstable();

        let mut claims: Vec<(Peak, f32)> = (members.iter())
            .flat_map(|&i| (inputs[i].matched_peaks.iter()).map(move |m| (m.peak, qualities[i])))
            .collect();
        // the best claim of each peak first
        claims.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(b.1.total_cmp(&a.1)));
        let peaks = (claims.chunk_by(|a, b| a.0 == b.0))
            .map(|claims| ClaimedPeak {
                peak: claims[0].0,
                claimants: claims.len(),
                best: claims[0].1,
                second: claims.get(1).map_or(0.0, |claim| claim.1),
            })
            .collect();

        Self {
            cycle: inputs[members[0]].window_share.apex_cycle,
            members,
            scans,
            peaks,
        }
    }

    /// The claimed peaks in `range`.
    fn peaks(&self, range: RangeInclusive<Peak>) -> impl Iterator<Item = &ClaimedPeak> {
        let first = self.peaks.partition_point(|p| p.peak < *range.start());
        (self.peaks[first..].iter()).take_while(move |p| p.peak <= *range.end())
    }
}

/// The scan-context features of a candidate of quality `quality` with its apex in `own`. `neighbours` are the cycles
/// before and after it that have candidates.
fn candidate_features(
    candidate: &CrossCandidateInput,
    quality: f32,
    own: &ApexCycle,
    neighbours: &[&ApexCycle],
) -> ScanContextFeatures {
    let Some(scan) = apex_scan(&candidate.window_share) else {
        return ScanContextFeatures::default();
    };
    let mut features = ScanContextFeatures {
        scan_log_candidates: (count_sorted(&own.scans, &scan) as f32).log10(),
        ..Default::default()
    };
    for &MatchedPeak {
        peak,
        library_share,
    } in &candidate.matched_peaks
    {
        // the candidate is one of the claimants, so the peak is always found
        for claimed in own.peaks(peak..=peak) {
            let rarity = 1.0 / claimed.claimants as f32;
            features.claim_rarity += rarity;
            features.claim_rarity_lib += library_share * rarity;

            // the best claim is the candidate's own if no other has a higher quality
            let rival = if claimed.best > quality {
                claimed.best
            } else {
                claimed.second
            };
            let best_rival = (neighbours.iter())
                .flat_map(|cycle| cycle.peaks(peak.same_ion_in(cycle.cycle)))
                .fold(rival, |best, neighbour| best.max(neighbour.best));
            features.claim_margin += library_share * (quality - best_rival);
        }
    }
    features.claim_rarity_mean =
        features.claim_rarity / candidate.matched_peaks.len().max(1) as f32;
    features
}

/// The scan-context features of each candidate, in the order of `inputs`. `qualities` is the claim quality of each
/// candidate.
pub fn scan_context_features(
    inputs: &[CrossCandidateInput],
    qualities: &[f32],
) -> Vec<ScanContextFeatures> {
    let apex_cycle = |i: &usize| inputs[*i].window_share.apex_cycle;
    let mut by_cycle: Vec<usize> = (0..inputs.len()).collect();
    by_cycle.par_sort_unstable_by_key(apex_cycle);

    let cycles: Vec<ApexCycle> = by_cycle
        .par_chunk_by(|a, b| apex_cycle(a) == apex_cycle(b))
        .map(|members| ApexCycle::new(members, inputs, qualities))
        .collect();
    let of_cycles: Vec<Vec<ScanContextFeatures>> = (0..cycles.len())
        .into_par_iter()
        .map(|c| {
            let own = &cycles[c];
            let neighbours: Vec<&ApexCycle> = [c.wrapping_sub(1), c + 1]
                .iter()
                .filter_map(|&n| cycles.get(n))
                .filter(|neighbour| neighbour.cycle.abs_diff(own.cycle) == 1)
                .collect();
            (own.members.iter())
                .map(|&i| candidate_features(&inputs[i], qualities[i], own, &neighbours))
                .collect()
        })
        .collect();

    let mut features = vec![ScanContextFeatures::default(); inputs.len()];
    for (&i, block) in by_cycle.iter().zip(of_cycles.into_iter().flatten()) {
        features[i] = block;
    }
    features
}

/// The number of times that `value` occurs in the sorted `values`.
fn count_sorted<T: Ord>(values: &[T], value: &T) -> usize {
    let first = values.partition_point(|v| v < value);
    values[first..].partition_point(|v| v <= value)
}

/// The cross-candidate step of the block: compares the candidates of each apex scan and peak, and sets the whole block.
/// `features` and `inputs` are in the same candidate order. The claim quality comes from the ion-coverage block.
pub fn set_cross_candidate_fields(
    features: &mut [CandidateFeature],
    inputs: &[CrossCandidateInput],
) {
    let qualities: Vec<f32> = features.iter().map(claim_quality).collect();
    for (feature, block) in (features.iter_mut()).zip(scan_context_features(inputs, &qualities)) {
        feature.scan_context = Some(block);
    }
}

#[cfg(test)]
mod tests;

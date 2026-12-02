//! Whether a candidate's apex hits are localized in the isolation window and in m/z, and whether they follow the
//! library intensities.
//!
//! A fragment ion of a peptide is localized in three coordinates of the DIA data: it appears in the cycles of the
//! peak, in the window that isolates the precursor, and at the fragment m/z. The apex-coincidence block tests the
//! first: its chance rate of a fragment is the share of cycles away from the peak with signal. That rate misses what
//! is as short as a peak: fragments of other co-eluting peptides. This block measures the other two coordinates in
//! the apex cycle itself:
//! - window chance rate: the share of other isolation windows with a peak at the fragment m/z. A fragment m/z that
//!   many co-eluting peptides produce (short, common ions) has a high rate.
//! - offset chance rate: the share of shifted m/z in the apex scan with a peak. The shifts are whole multiples of the
//!   average mass spacing of peptides, so a shifted m/z has the mass defect of a peptide fragment. A crowded scan has a
//!   high rate.
//!
//! The presence likelihood ratio uses the library intensities: a peptide that delivers `n` fragment ions hits the
//! fragment with the library share `p` with probability 1 - exp(-n p), so the strong fragments come first. Hits on
//! weak fragments while the strong ones are missing are evidence against the candidate.
//!
//! The profile likelihood ratio extends this from the apex cycle to the cycles of the peak. The co-elution features
//! compare each fragment XIC with the median XIC, but a weak precursor has signal in fewer than half of its fragments
//! in any cycle, so its median XIC is empty. The profile likelihood needs no reference XIC: the expected ions of a
//! fragment in a cycle are the ions of the peptide times the library share times a peak shape.
//!
//! The burst coincidence drops the assumption that chance hits of the fragments are independent: it ranks the apex
//! hits among the hits of the same fragments in each cycle away from the peak. Fragments that reappear together
//! elsewhere make the apex less surprising.
//!
//! No feature uses labels, and every feature depends on the candidate alone.

use crate::peak_group_scoring::apex_coincidence::tail_probability;
use crate::peak_group_scoring::feature_block::feature_block;
use crate::peak_group_scoring::utils::shares;

/// Other isolation windows on each side of the candidate's window that give the window chance rate
pub const WINDOWS_PER_SIDE: usize = 8;
/// The windows next to the candidate's window are left out: they isolate the isotopes of the precursor
pub const FIRST_WINDOW_DISTANCE: usize = 2;
/// Average mass spacing of peptides in Da per nominal mass unit
pub const PEPTIDE_MASS_SPACING: f32 = 1.000_495;
/// Shifts of the fragment m/z in units of `PEPTIDE_MASS_SPACING` per charge. +-1 and +2 are left out: the isotope
/// peaks of a fragment are within the mass tolerance of these shifts.
pub const OFFSET_STEPS: [i32; 10] = [-6, -5, -4, -3, -2, 3, 4, 5, 6, 7];
/// Added to the hits of a chance rate, so that it is neither 0 nor 1
const CHANCE_PSEUDO_HITS: f64 = 0.5;
/// The tail probability of the apex hits is floored here before the log10
const MIN_TAIL_PROBABILITY: f64 = 1e-30;
/// Fragment ions of the candidate in its apex scan that the presence likelihood is maximized over
/// Cycles on each side of the apex that the profile likelihood reads
pub const PEAK_HALF_WIDTH: usize = 2;
/// Cycles of the profile likelihood
pub const PEAK_CYCLES: usize = 2 * PEAK_HALF_WIDTH + 1;
/// Standard deviations of the peak shape in cycles that the profile likelihood is maximized over
const PEAK_WIDTHS: [f64; 3] = [0.6, 1.0, 1.6];
const ION_GRID: [f64; 19] = [
    0.5, 0.71, 1.0, 1.41, 2.0, 2.83, 4.0, 5.66, 8.0, 11.3, 16.0, 22.6, 32.0, 45.3, 64.0, 90.5,
    128.0, 181.0, 256.0,
];

feature_block! {
    /// The apex-localization features of one candidate.
    pub struct ApexLocalizationFeatures {
        /// -log10 of the probability of at least the observed apex hits, with the window chance rates
        pub window_coincidence: f32,
        /// summed -ln(window chance rate) of the fragments with signal in the apex cycle
        pub window_surprise: f32,
        /// mean window chance rate of the fragments
        pub window_hit_rate: f32,
        /// -log10 of the probability of at least the observed apex hits, with the offset chance rates
        pub offset_coincidence: f32,
        /// summed -ln(offset chance rate) of the fragments with signal in the apex cycle
        pub offset_surprise: f32,
        /// mean offset chance rate of the fragments
        pub offset_hit_rate: f32,
        /// -log10 of the probability of at least the observed apex hits, each fragment with the highest of its
        /// cycle, window and offset chance rates
        pub joint_coincidence: f32,
        /// summed -ln(highest chance rate) of the fragments with signal in the apex cycle
        pub joint_surprise: f32,
        /// library-intensity share of the fragments with signal in the apex cycle minus the share that the highest
        /// chance rates predict
        pub joint_lib_excess: f32,
        /// log likelihood ratio of the apex hits and misses: a peptide with the library intensities and the most
        /// likely number of ions against chance alone
        pub presence_llr: f32,
        /// log10 of that most likely number of ions; 0 ions count as 0.1
        pub presence_log_ions: f32,
        /// summed -ln of the probability that chance gives at least the observed number of cycles with signal among
        /// the apex cycle and the two next to it, over the fragments
        pub near_surprise: f32,
        /// log likelihood ratio of the hits and misses in the cycles of the peak: a peptide with the library
        /// intensities, a Gaussian peak and the most likely number of ions and peak width against chance alone
        pub profile_llr: f32,
        /// log10 of that most likely number of ions in the apex cycle; 0 ions count as 0.1
        pub profile_log_ions: f32,
        /// that most likely standard deviation of the peak in cycles; 0 without ions
        pub profile_width: f32,
        /// -log10 of the share of cycles away from the peak with at least as many fragments with signal as the apex
        /// cycle, the apex cycle counted in
        pub burst_coincidence: f32,
        /// highest share of the fragments with signal in one cycle away from the peak
        pub flank_max_fraction: f32,
    }
}

/// What the block needs of one fragment.
#[derive(Debug, Clone, Copy, Default)]
pub struct FragmentEvidence {
    /// signal in the apex cycle
    pub at_apex: bool,
    /// cycles with signal among the apex cycle and the two next to it
    pub near_hits: u32,
    /// how many of these cycles the run has
    pub near_cycles: u32,
    /// chance rate from the cycles away from the peak
    pub cycle_chance: f64,
    /// other windows with a peak at the fragment m/z in the apex cycle, and how many were read
    pub window_hits: u32,
    pub windows: u32,
    /// shifted m/z with a peak in the apex scan, and how many were read
    pub offset_hits: u32,
    pub offsets: u32,
    /// signal in the cycles from `PEAK_HALF_WIDTH` before to `PEAK_HALF_WIDTH` after the apex; `None` outside the run
    pub peak_hits: [Option<bool>; PEAK_CYCLES],
}

fn chance_rate(hits: u32, trials: u32) -> f64 {
    (hits as f64 + CHANCE_PSEUDO_HITS) / (trials as f64 + 2.0 * CHANCE_PSEUDO_HITS)
}

/// Probability of at least `min_hits` hits in `trials` independent trials with the hit probability `chance`.
fn binomial_tail(chance: f64, trials: u32, min_hits: u32) -> f64 {
    tail_probability(&vec![chance; trials as usize], min_hits as usize)
}

/// The log likelihood ratio of the hits for a peptide that delivers `ions` fragment ions against chance alone.
///
/// The peptide hits fragment i unless neither an ion of it (probability exp(-ions * share)) nor chance gives a peak.
fn presence_log_likelihood_ratio(
    at_apex: &[bool],
    chance: &[f64],
    share: &[f64],
    ions: f64,
) -> f64 {
    (0..at_apex.len())
        .map(|i| {
            let no_ion = (-ions * share[i]).exp();
            if at_apex[i] {
                (1.0 - (1.0 - chance[i]) * no_ion).ln() - chance[i].ln()
            } else {
                no_ion.ln()
            }
        })
        .sum()
}

/// The log likelihood ratio of the hits in the cycles of the peak for a peptide that delivers `ions` fragment ions in
/// its apex cycle and has a Gaussian peak with the standard deviation `width` cycles, against chance alone.
fn profile_log_likelihood_ratio(
    evidence: &[FragmentEvidence],
    chance: &[f64],
    share: &[f64],
    ions: f64,
    width: f64,
) -> f64 {
    let mut ratio = 0.0;
    for (i, fragment) in evidence.iter().enumerate() {
        for (cycle, hit) in fragment.peak_hits.iter().enumerate() {
            let Some(hit) = hit else { continue };
            let distance = (cycle as f64 - PEAK_HALF_WIDTH as f64) / width;
            let no_ion = (-ions * share[i] * (-0.5 * distance * distance).exp()).exp();
            ratio += if *hit {
                (1.0 - (1.0 - chance[i]) * no_ion).ln() - chance[i].ln()
            } else {
                no_ion.ln()
            };
        }
    }
    ratio
}

/// The apex-localization features of one candidate from the evidence and the library intensity of each fragment.
/// `flank_hits` holds the number of fragments with signal in each cycle away from the peak.
pub fn calculate_apex_localization_features(
    evidence: &[FragmentEvidence],
    library_intensities: &[f32],
    flank_hits: &[u32],
) -> ApexLocalizationFeatures {
    let n = evidence.len();
    if n == 0 || library_intensities.len() != n {
        return ApexLocalizationFeatures::default();
    }
    let at_apex: Vec<bool> = evidence.iter().map(|e| e.at_apex).collect();
    let num_at_apex = at_apex.iter().filter(|&&hit| hit).count();
    let window: Vec<f64> = evidence
        .iter()
        .map(|e| chance_rate(e.window_hits, e.windows))
        .collect();
    let offset: Vec<f64> = evidence
        .iter()
        .map(|e| chance_rate(e.offset_hits, e.offsets))
        .collect();
    let joint: Vec<f64> = (0..n)
        .map(|i| evidence[i].cycle_chance.max(window[i]).max(offset[i]))
        .collect();

    let coincidence = |chance: &[f64]| -> f32 {
        -tail_probability(chance, num_at_apex)
            .clamp(MIN_TAIL_PROBABILITY, 1.0)
            .log10() as f32
    };
    let surprise = |chance: &[f64]| -> f32 {
        (0..n)
            .filter(|&i| at_apex[i])
            .map(|i| -chance[i].ln())
            .sum::<f64>() as f32
    };
    let mean = |chance: &[f64]| -> f32 { (chance.iter().sum::<f64>() / n as f64) as f32 };

    let library: Vec<f64> = library_intensities.iter().map(|&x| x as f64).collect();
    let share = shares(&library);
    let hit_share: f64 = (0..n).filter(|&i| at_apex[i]).map(|i| share[i]).sum();
    let chance_share: f64 = (0..n).map(|i| share[i] * joint[i]).sum();

    // without ions the ratio is 1, so the maximum over the grid is at least 0
    let (presence_llr, presence_ions) = ION_GRID
        .iter()
        .map(|&ions| {
            (
                presence_log_likelihood_ratio(&at_apex, &joint, &share, ions),
                ions,
            )
        })
        .fold((0.0f64, 0.1f64), |best, current| {
            if current.0 > best.0 {
                current
            } else {
                best
            }
        });

    let mut profile = (0.0f64, 0.1f64, 0.0f64);
    for &width in &PEAK_WIDTHS {
        for &ions in &ION_GRID {
            let ratio = profile_log_likelihood_ratio(evidence, &joint, &share, ions, width);
            if ratio > profile.0 {
                profile = (ratio, ions, width);
            }
        }
    }
    let flank_at_least_apex = flank_hits
        .iter()
        .filter(|&&hits| hits as usize >= num_at_apex)
        .count();

    ApexLocalizationFeatures {
        window_coincidence: coincidence(&window),
        window_surprise: surprise(&window),
        window_hit_rate: mean(&window),
        offset_coincidence: coincidence(&offset),
        offset_surprise: surprise(&offset),
        offset_hit_rate: mean(&offset),
        joint_coincidence: coincidence(&joint),
        joint_surprise: surprise(&joint),
        joint_lib_excess: (hit_share - chance_share) as f32,
        presence_llr: presence_llr as f32,
        presence_log_ions: presence_ions.log10() as f32,
        near_surprise: evidence
            .iter()
            .filter(|e| e.near_hits > 0)
            .map(|e| -binomial_tail(e.cycle_chance, e.near_cycles, e.near_hits).ln())
            .sum::<f64>() as f32,
        profile_llr: profile.0 as f32,
        profile_log_ions: profile.1.log10() as f32,
        profile_width: profile.2 as f32,
        burst_coincidence: -((1.0 + flank_at_least_apex as f64) / (1.0 + flank_hits.len() as f64))
            .log10() as f32,
        flank_max_fraction: flank_hits.iter().copied().max().unwrap_or(0) as f32 / n as f32,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::peak_group_scoring::feature_block::FeatureBlock;

    /// `n` fragments without signal, read in every window and at every offset, on quiet traces
    fn quiet(n: usize) -> Vec<FragmentEvidence> {
        vec![
            FragmentEvidence {
                near_cycles: 3,
                cycle_chance: 0.05,
                windows: 2 * WINDOWS_PER_SIDE as u32,
                offsets: OFFSET_STEPS.len() as u32,
                peak_hits: [Some(false); PEAK_CYCLES],
                ..Default::default()
            };
            n
        ]
    }

    fn hit(evidence: &mut [FragmentEvidence], fragments: std::ops::Range<usize>) {
        for e in &mut evidence[fragments] {
            e.at_apex = true;
            e.near_hits = 1;
            e.peak_hits[PEAK_HALF_WIDTH] = Some(true);
        }
    }

    /// 14 cycles away from the peak, each with `hits` fragments with signal
    fn flank(hits: u32) -> Vec<u32> {
        vec![hits; 14]
    }

    #[test]
    fn test_hits_at_common_fragment_mz_are_less_surprising_than_hits_at_rare_ones() {
        // given: 4 of 6 fragments hit; once no other window has their m/z, once every other window has it
        let mut rare = quiet(6);
        hit(&mut rare, 0..4);
        let mut common = rare.clone();
        for e in &mut common {
            e.window_hits = e.windows;
        }
        let library = [1.0f32; 6];

        // when
        let rare = calculate_apex_localization_features(&rare, &library, &flank(0));
        let common = calculate_apex_localization_features(&common, &library, &flank(0));

        // then: the window features and the joint features fall, the offset features stay
        assert!(rare.window_coincidence > 4.0);
        assert!(common.window_coincidence < 0.1);
        assert!(rare.window_surprise > common.window_surprise);
        assert!(rare.window_hit_rate < 0.05 && common.window_hit_rate > 0.95);
        assert_eq!(rare.offset_coincidence, common.offset_coincidence);
        assert!(rare.joint_coincidence > common.joint_coincidence);
        assert!(rare.joint_lib_excess > 0.5 && common.joint_lib_excess < 0.0);
        assert!(rare.presence_llr > common.presence_llr);
    }

    #[test]
    fn test_hits_in_a_crowded_scan_are_less_surprising_than_hits_in_a_quiet_scan() {
        // given: 4 of 6 fragments hit; once no shifted m/z has a peak, once every shifted m/z has one
        let mut quiet_scan = quiet(6);
        hit(&mut quiet_scan, 0..4);
        let mut crowded_scan = quiet_scan.clone();
        for e in &mut crowded_scan {
            e.offset_hits = e.offsets;
        }
        let library = [1.0f32; 6];

        // when
        let quiet_scan = calculate_apex_localization_features(&quiet_scan, &library, &flank(0));
        let crowded_scan = calculate_apex_localization_features(&crowded_scan, &library, &flank(0));

        // then
        assert!(quiet_scan.offset_coincidence > 4.0);
        assert!(crowded_scan.offset_coincidence < 0.1);
        assert_eq!(
            quiet_scan.window_coincidence,
            crowded_scan.window_coincidence
        );
        assert!(quiet_scan.joint_surprise > crowded_scan.joint_surprise);
    }

    #[test]
    fn test_presence_favours_hits_on_the_strong_library_fragments() {
        // given: 2 of 4 fragments hit, once the two strong and once the two weak library fragments
        let library = [10.0f32, 10.0, 1.0, 1.0];
        let mut strong = quiet(4);
        hit(&mut strong, 0..2);
        let mut weak = quiet(4);
        hit(&mut weak, 2..4);

        // when
        let strong = calculate_apex_localization_features(&strong, &library, &flank(0));
        let weak = calculate_apex_localization_features(&weak, &library, &flank(0));

        // then: the same hits count, so the coincidence is the same, but the peptide explains the strong hits better
        assert_eq!(strong.joint_coincidence, weak.joint_coincidence);
        assert!(strong.presence_llr > weak.presence_llr + 1.0);
        assert!(weak.presence_llr >= 0.0);
    }

    #[test]
    fn test_presence_without_hits_is_zero_ions() {
        // given
        let evidence = quiet(5);

        // when
        let features = calculate_apex_localization_features(&evidence, &[1.0; 5], &flank(0));

        // then
        assert_eq!(features.presence_llr, 0.0);
        assert_eq!(features.presence_log_ions, -1.0);
        assert_eq!(features.near_surprise, 0.0);
        assert!(features.joint_coincidence.abs() < 1e-6);
        assert_eq!(features.profile_llr, 0.0);
        assert_eq!(features.profile_width, 0.0);
        assert!(features.burst_coincidence.abs() < 1e-6);
    }

    #[test]
    fn test_profile_favours_a_peak_over_hits_spread_over_the_cycles() {
        // given: 4 fragments with 3 hits each, once in the apex cycle and the two next to it, once in the apex
        // cycle and the two outer cycles
        let mut peak = quiet(4);
        hit(&mut peak, 0..4);
        let mut spread = peak.clone();
        for e in &mut peak {
            e.peak_hits[PEAK_HALF_WIDTH - 1] = Some(true);
            e.peak_hits[PEAK_HALF_WIDTH + 1] = Some(true);
        }
        for e in &mut spread {
            e.peak_hits[0] = Some(true);
            e.peak_hits[PEAK_CYCLES - 1] = Some(true);
        }
        let library = [1.0f32; 4];

        // when
        let peak = calculate_apex_localization_features(&peak, &library, &flank(0));
        let spread = calculate_apex_localization_features(&spread, &library, &flank(0));

        // then: the apex features are the same, the profile separates them
        assert_eq!(peak.presence_llr, spread.presence_llr);
        assert!(peak.profile_llr > spread.profile_llr + 1.0);
        assert!(peak.profile_llr > peak.presence_llr);
    }

    #[test]
    fn test_fragments_that_reappear_together_make_the_apex_less_surprising() {
        // given: 4 of 6 fragments hit the apex; away from the peak the fragments hit never, or 4 at a time
        let mut evidence = quiet(6);
        hit(&mut evidence, 0..4);
        let library = [1.0f32; 6];

        // when
        let alone = calculate_apex_localization_features(&evidence, &library, &flank(0));
        let reappearing = calculate_apex_localization_features(&evidence, &library, &flank(4));

        // then: -log10(1 / 15) against -log10(15 / 15)
        assert!((alone.burst_coincidence - 1.176).abs() < 1e-3);
        assert!(reappearing.burst_coincidence.abs() < 1e-6);
        assert_eq!(alone.flank_max_fraction, 0.0);
        assert!((reappearing.flank_max_fraction - 4.0 / 6.0).abs() < 1e-6);
    }

    #[test]
    fn test_near_surprise_grows_with_the_cycles_with_signal() {
        // given: one fragment with signal in 1 and in 3 of the 3 cycles around the apex
        let mut one_cycle = quiet(1);
        hit(&mut one_cycle, 0..1);
        let mut three_cycles = one_cycle.clone();
        three_cycles[0].near_hits = 3;

        // when
        let one_cycle = calculate_apex_localization_features(&one_cycle, &[1.0], &flank(0));
        let three_cycles = calculate_apex_localization_features(&three_cycles, &[1.0], &flank(0));

        // then: -ln(1 - 0.95^3) and -ln(0.05^3)
        assert!((one_cycle.near_surprise - 1.948).abs() < 1e-3);
        assert!((three_cycles.near_surprise - 8.987).abs() < 1e-3);
    }

    #[test]
    fn test_no_fragments_and_unread_windows_give_finite_features() {
        // given: a candidate without fragments, and one whose windows and offsets could not be read
        let unread = vec![FragmentEvidence {
            at_apex: true,
            near_hits: 1,
            near_cycles: 1,
            cycle_chance: 0.5,
            peak_hits: [None, None, Some(true), None, None],
            ..Default::default()
        }];

        // when
        let empty = calculate_apex_localization_features(&[], &[], &[]);
        let unread = calculate_apex_localization_features(&unread, &[1.0], &flank(0));

        // then: an unread chance rate is 0.5
        assert_eq!(empty, ApexLocalizationFeatures::default());
        assert!(unread.values().iter().all(|value| value.is_finite()));
        assert!((unread.window_hit_rate - 0.5).abs() < 1e-6);
    }
}

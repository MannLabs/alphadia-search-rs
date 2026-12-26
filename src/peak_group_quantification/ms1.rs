//! The MS1 signal of a quantified candidate, which the variance model can use next to the fragments
//! (see `crate::varmodel_quantification`).

use std::ops::Range;

use crate::candidate::Candidate;
use crate::isotope::{isotope_mz, IsotopeOffset, MONOISOTOPIC, MPLUS1};
use crate::peak_group_scoring::feature_block::feature_block;
use crate::peak_group_scoring::utils::calculate_correlation_safe;
use crate::precursor::Precursor;
use crate::traits::{DIADataTrait, MobilityFilter, QuadrupoleObservationTrait};

/// Mass tolerance around the calibrated precursor m/z in ppm.
const TOLERANCE_PPM: f32 = 5.0;
/// Number of cycles between the candidate and the flank on each side of it.
const FLANK_DISTANCE: usize = 1;
/// Number of cycles of each flank.
const FLANK_CYCLES: usize = 4;

feature_block! {
    /// The M0 and the M+1 peak of a precursor in the MS1 scans. All 0 without MS1 scans.
    pub struct Ms1Quantity {
        /// M0 intensity, summed over the cycles of the candidate as for the fragments
        pub ms1_m0_intensity: f32,
        /// correlation of the M0 profile with the median fragment profile
        pub ms1_m0_correlation: f32,
        /// intensity that the M0 level next to the candidate gives over the cycles of the candidate, relative to the M0 intensity
        pub ms1_m0_flank: f32,
        /// the same three values of the M+1 peak
        pub ms1_m1_intensity: f32,
        pub ms1_m1_correlation: f32,
        pub ms1_m1_flank: f32,
    }
}

/// Quantifies the M0 and the M+1 peak of `precursor` in the MS1 scans.
///
/// The intensity in a cycle is the mean over its MS1 scans, or the last scan before it if it has none.
/// `fragment_profile` is the median profile of the fragments over the cycles of the candidate.
pub(super) fn quantify_ms1<T: DIADataTrait>(
    dia_data: &T,
    precursor: &Precursor,
    candidate: &Candidate,
    mobility: MobilityFilter,
    fragment_profile: &[f32],
) -> Ms1Quantity {
    let Some((ms1, scan_filter)) = dia_data.ms1(mobility) else {
        return Ms1Quantity::default();
    };
    let cycle_rt = &dia_data.rt_index().rt;
    let (peak_start, peak_stop) = (candidate.cycle_start, candidate.cycle_stop);
    let margin = FLANK_DISTANCE + FLANK_CYCLES;
    let start = peak_start.saturating_sub(margin);
    let stop = (peak_stop + margin).min(cycle_rt.len());
    let scans: Vec<Range<usize>> = (start..stop)
        .map(|cycle| {
            let next_rt = cycle_rt.get(cycle + 1).copied().unwrap_or(f32::INFINITY);
            let (first, last) = ms1.scan_range(cycle_rt[cycle], next_rt);
            first.min(last.saturating_sub(1))..last
        })
        .collect();
    let (scan_start, scan_stop) = (scans[0].start, scans[scans.len() - 1].end);

    let quantify = |isotope: IsotopeOffset| -> [f32; 3] {
        let mut scan_intensity = vec![0.0f32; scan_stop - scan_start];
        ms1.quadrupole_observation.for_each_peak(
            &scan_filter,
            dia_data.mz_index().tolerance_range(
                isotope_mz(precursor.mz, precursor.charge, isotope),
                TOLERANCE_PPM,
            ),
            scan_start,
            scan_stop,
            |scan, intensity, _| scan_intensity[scan] += intensity,
        );
        let profile = |cycles: Range<usize>| -> Vec<f32> {
            cycles
                .map(|cycle| {
                    let scans = &scans[cycle - start];
                    mean(&scan_intensity[scans.start - scan_start..scans.end - scan_start])
                })
                .collect()
        };
        let peak = profile(peak_start..peak_stop);
        let mut flanks = profile(start..peak_start.saturating_sub(FLANK_DISTANCE));
        flanks.extend(profile(peak_stop + FLANK_DISTANCE..stop));
        let intensity: f32 = peak.iter().sum();
        if intensity > 0.0 {
            [
                intensity,
                calculate_correlation_safe(fragment_profile, &peak),
                mean(&flanks) * peak.len() as f32 / intensity,
            ]
        } else {
            [0.0; 3]
        }
    };
    let [ms1_m0_intensity, ms1_m0_correlation, ms1_m0_flank] = quantify(MONOISOTOPIC);
    let [ms1_m1_intensity, ms1_m1_correlation, ms1_m1_flank] = quantify(MPLUS1);
    Ms1Quantity {
        ms1_m0_intensity,
        ms1_m0_correlation,
        ms1_m0_flank,
        ms1_m1_intensity,
        ms1_m1_correlation,
        ms1_m1_flank,
    }
}

/// 0 without values.
fn mean(values: &[f32]) -> f32 {
    values.iter().sum::<f32>() / values.len().max(1) as f32
}

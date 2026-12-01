//! The features of every feature set: fragment co-elution, hyperscores, mass and retention time errors and the
//! intensities of the b and y series. They depend on the candidate alone.

use numpy::ndarray::Array1;

use crate::candidate::Candidate;
use crate::constants::FragmentType;
use crate::peak_group_scoring::feature_block::feature_block;
use crate::peak_group_scoring::observation::PeakGroupObservation;
use crate::peak_group_scoring::utils::{
    calculate_fwhm_rt, calculate_hyperscore, calculate_hyperscore_inverse_mass_error,
    calculate_longest_ion_series, intensity_ion_series,
};
use crate::precursor::Precursor;
use crate::utils::{
    calculate_fragment_mz_and_errors, calculate_median, calculate_std,
    calculate_weighted_mean_absolute_error, count_values_above, create_ranked_mask,
};

/// Added to the b and y series intensities before the log10, so that a series without signal stays finite
const LOG_INTENSITY_EPSILON: f32 = 1e-8;

feature_block! {
    pub struct CoreFeatures {
        /// score of the candidate selection
        pub score: f32,
        pub mean_correlation: f32,
        pub median_correlation: f32,
        pub correlation_std: f32,
        /// fragments correlating with the median profile above 0.80
        pub num_over_80: f32,
        /// fragments correlating above 0 among the 6 of highest library intensity
        pub num_over_0_rank_0_5: f32,
        pub hyperscore_intensity_observation: f32,
        pub hyperscore_intensity_library: f32,
        pub hyperscore_inverse_mass_error: f32,
        pub rt_observed: f32,
        pub delta_rt: f32,
        pub longest_b_series: f32,
        pub longest_y_series: f32,
        pub naa: f32,
        pub weighted_mass_error: f32,
        pub log10_b_ion_intensity: f32,
        pub log10_y_ion_intensity: f32,
        /// full width at half maximum of the median profile, in retention time
        pub fwhm_rt: f32,
        /// sum of the median of the normalized XICs
        pub median_profile_sum: f32,
        /// number of fragment XICs with signal
        pub num_profiles_filtered: f32,
        /// LOCAL CHANCE LEVEL, see `PeakGroupObservation::off_target`: log10 of the intensity at the off-target
        /// positions, summed over the fragments and averaged over the two shifts
        pub log10_off_intensity: f32,
        /// EVIDENCE of the candidate's fragments, in nats: how much the peaks at the fragment m/z contribute to
        /// explaining their spectra (from a fit of every spectrum as a whole), summed over fragments and cycles.
        /// 0 when the data carry no evidence.
        pub evidence_total: f32,
        /// the same with each fragment weighted by its share of the library intensity
        pub evidence_libweighted: f32,
        /// the evidence at the off-target positions, averaged over the two shifts: the local chance level in nats
        pub off_evidence_total: f32,
        /// Q1 DIMENSION, see `Q1Profile`: inside / (inside + lower flank + upper flank), summed over the fragments
        pub q1_contrast: f32,
        /// (upper half - lower half) / (upper half + lower half) of the footprint, summed over the fragments
        pub q1_balance: f32,
        /// (upper flank - lower flank) / (upper flank + lower flank), summed over the fragments
        pub q1_flank_balance: f32,
        // PER-FRAGMENT quantities, fragments in the order of their library intensity (f00 = the most intense), up to
        // FRAGMENT_SLOTS; slots of a candidate with fewer fragments are 0. Nothing is counted or thresholded here: the
        // classifier sees what was measured for each fragment and beside it, and decides what a match is worth.
        /// share of the candidate's library intensity
        pub f00_lib_share: f32,
        /// ln(1 + intensity summed over the cycles)
        pub f00_ln_ions: f32,
        /// the same at the off-target positions (mean of the shifts): the local chance level
        pub f00_ln_off_ions: f32,
        /// ln(1 + evidence in nats summed over the cycles), 0 without evidence
        pub f00_ln_evidence: f32,
        /// the same at the off-target positions
        pub f00_ln_off_evidence: f32,
        /// correlation of the fragment's XIC with the median profile
        pub f00_correlation: f32,
        /// the same for the XIC at the off-target positions (mean of the shifts)
        pub f00_off_correlation: f32,
        /// observed - expected m/z in ppm, 0 without signal
        pub f00_mass_error: f32,
        pub f00_ln_q1_lower: f32,
        pub f00_ln_q1_upper: f32,
        pub f00_q1_balance: f32,
        pub f01_lib_share: f32,
        pub f01_ln_ions: f32,
        pub f01_ln_off_ions: f32,
        pub f01_ln_evidence: f32,
        pub f01_ln_off_evidence: f32,
        pub f01_correlation: f32,
        pub f01_off_correlation: f32,
        pub f01_mass_error: f32,
        pub f01_ln_q1_lower: f32,
        pub f01_ln_q1_upper: f32,
        pub f01_q1_balance: f32,
        pub f02_lib_share: f32,
        pub f02_ln_ions: f32,
        pub f02_ln_off_ions: f32,
        pub f02_ln_evidence: f32,
        pub f02_ln_off_evidence: f32,
        pub f02_correlation: f32,
        pub f02_off_correlation: f32,
        pub f02_mass_error: f32,
        pub f02_ln_q1_lower: f32,
        pub f02_ln_q1_upper: f32,
        pub f02_q1_balance: f32,
        pub f03_lib_share: f32,
        pub f03_ln_ions: f32,
        pub f03_ln_off_ions: f32,
        pub f03_ln_evidence: f32,
        pub f03_ln_off_evidence: f32,
        pub f03_correlation: f32,
        pub f03_off_correlation: f32,
        pub f03_mass_error: f32,
        pub f03_ln_q1_lower: f32,
        pub f03_ln_q1_upper: f32,
        pub f03_q1_balance: f32,
        pub f04_lib_share: f32,
        pub f04_ln_ions: f32,
        pub f04_ln_off_ions: f32,
        pub f04_ln_evidence: f32,
        pub f04_ln_off_evidence: f32,
        pub f04_correlation: f32,
        pub f04_off_correlation: f32,
        pub f04_mass_error: f32,
        pub f04_ln_q1_lower: f32,
        pub f04_ln_q1_upper: f32,
        pub f04_q1_balance: f32,
        pub f05_lib_share: f32,
        pub f05_ln_ions: f32,
        pub f05_ln_off_ions: f32,
        pub f05_ln_evidence: f32,
        pub f05_ln_off_evidence: f32,
        pub f05_correlation: f32,
        pub f05_off_correlation: f32,
        pub f05_mass_error: f32,
        pub f05_ln_q1_lower: f32,
        pub f05_ln_q1_upper: f32,
        pub f05_q1_balance: f32,
        pub f06_lib_share: f32,
        pub f06_ln_ions: f32,
        pub f06_ln_off_ions: f32,
        pub f06_ln_evidence: f32,
        pub f06_ln_off_evidence: f32,
        pub f06_correlation: f32,
        pub f06_off_correlation: f32,
        pub f06_mass_error: f32,
        pub f06_ln_q1_lower: f32,
        pub f06_ln_q1_upper: f32,
        pub f06_q1_balance: f32,
        pub f07_lib_share: f32,
        pub f07_ln_ions: f32,
        pub f07_ln_off_ions: f32,
        pub f07_ln_evidence: f32,
        pub f07_ln_off_evidence: f32,
        pub f07_correlation: f32,
        pub f07_off_correlation: f32,
        pub f07_mass_error: f32,
        pub f07_ln_q1_lower: f32,
        pub f07_ln_q1_upper: f32,
        pub f07_q1_balance: f32,
        pub f08_lib_share: f32,
        pub f08_ln_ions: f32,
        pub f08_ln_off_ions: f32,
        pub f08_ln_evidence: f32,
        pub f08_ln_off_evidence: f32,
        pub f08_correlation: f32,
        pub f08_off_correlation: f32,
        pub f08_mass_error: f32,
        pub f08_ln_q1_lower: f32,
        pub f08_ln_q1_upper: f32,
        pub f08_q1_balance: f32,
        pub f09_lib_share: f32,
        pub f09_ln_ions: f32,
        pub f09_ln_off_ions: f32,
        pub f09_ln_evidence: f32,
        pub f09_ln_off_evidence: f32,
        pub f09_correlation: f32,
        pub f09_off_correlation: f32,
        pub f09_mass_error: f32,
        pub f09_ln_q1_lower: f32,
        pub f09_ln_q1_upper: f32,
        pub f09_q1_balance: f32,
        pub f10_lib_share: f32,
        pub f10_ln_ions: f32,
        pub f10_ln_off_ions: f32,
        pub f10_ln_evidence: f32,
        pub f10_ln_off_evidence: f32,
        pub f10_correlation: f32,
        pub f10_off_correlation: f32,
        pub f10_mass_error: f32,
        pub f10_ln_q1_lower: f32,
        pub f10_ln_q1_upper: f32,
        pub f10_q1_balance: f32,
        pub f11_lib_share: f32,
        pub f11_ln_ions: f32,
        pub f11_ln_off_ions: f32,
        pub f11_ln_evidence: f32,
        pub f11_ln_off_evidence: f32,
        pub f11_correlation: f32,
        pub f11_off_correlation: f32,
        pub f11_mass_error: f32,
        pub f11_ln_q1_lower: f32,
        pub f11_ln_q1_upper: f32,
        pub f11_q1_balance: f32,
    }
}

/// Number of fragments with per-fragment features (the default number of scored fragments)
pub const FRAGMENT_SLOTS: usize = 12;
/// Per-fragment quantities, see the `f00_*` fields
const FRAGMENT_QUANTITIES: usize = 11;

/// The core features of one candidate. `rt` holds the retention time of every cycle.
pub fn calculate_core_features(
    observation: &PeakGroupObservation,
    precursor: &Precursor,
    candidate: &Candidate,
    rt: &Array1<f32>,
) -> CoreFeatures {
    let correlations = &observation.correlations;
    let observation_intensities = observation.observation_intensities.as_slice();
    let matched_mask = &observation.matched_mask;
    let library_intensities = &precursor.fragment_intensity;

    let mean_correlation = if !correlations.is_empty() {
        correlations.iter().sum::<f32>() / correlations.len() as f32
    } else {
        0.0
    };

    let rank_mask_0_5 = create_ranked_mask(library_intensities, 0, 6);
    let count_over = |threshold: f32, mask: Option<&Vec<bool>>| {
        count_values_above(correlations, threshold, mask.map(|m| m.as_slice())) as f32
    };

    let (longest_b_series, longest_y_series) = calculate_longest_ion_series(
        &precursor.fragment_type,
        &precursor.fragment_number,
        matched_mask,
    );

    let (_fragment_mz_observed, fragment_mass_errors) = calculate_fragment_mz_and_errors(
        &observation.dense_mz,
        &observation.dense_xic,
        &precursor.fragment_mz,
    );

    let rt_observed = rt[candidate.cycle_center];

    let log10_ion_intensity = |fragment_type: u8| {
        let intensity = intensity_ion_series(
            &precursor.fragment_type,
            observation_intensities,
            matched_mask,
            fragment_type,
        );
        (intensity + LOG_INTENSITY_EPSILON).log10()
    };

    // mean over the off-target shifts of a per-shift number
    let off_mean = |f: &dyn Fn(&crate::peak_group_scoring::observation::OffTargetObservation) -> f32| {
        let n = observation.off_target.len();
        if n == 0 {
            0.0
        } else {
            observation.off_target.iter().map(f).sum::<f32>() / n as f32
        }
    };

    let library_total: f32 = library_intensities.iter().sum();
    let evidence_libweighted = if library_total > 0.0 {
        observation
            .evidence
            .iter()
            .zip(library_intensities.iter())
            .map(|(e, l)| e * l)
            .sum::<f32>()
            / library_total
    } else {
        0.0
    };

    let q1 = &observation.q1;
    let ratio = |a: f32, b: f32| if b > 0.0 { a / b } else { 0.0 };
    let total = |v: &Vec<f32>| v.iter().sum::<f32>();
    let (q1_in, q1_lo, q1_hi) = (total(&q1.inside), total(&q1.lower_flank), total(&q1.upper_flank));
    let (q1_lh, q1_uh) = (total(&q1.lower_half), total(&q1.upper_half));

    // per-fragment quantities, fragments by descending library intensity
    let mut by_library: Vec<usize> = (0..library_intensities.len()).collect();
    by_library.sort_by(|&x, &y| library_intensities[y].total_cmp(&library_intensities[x]));
    let mut slot = [[0.0f32; FRAGMENT_SLOTS]; FRAGMENT_QUANTITIES];
    for (r, &i) in by_library.iter().take(FRAGMENT_SLOTS).enumerate() {
        slot[0][r] = if library_total > 0.0 {
            library_intensities[i] / library_total
        } else {
            0.0
        };
        slot[1][r] = observation_intensities[i].max(0.0).ln_1p();
        slot[2][r] = off_mean(&|o| o.intensities[i]).max(0.0).ln_1p();
        slot[3][r] = observation.evidence[i].max(0.0).ln_1p();
        slot[4][r] = off_mean(&|o| o.evidence[i]).max(0.0).ln_1p();
        slot[5][r] = correlations[i];
        slot[6][r] = off_mean(&|o| o.correlations[i]);
        slot[7][r] = fragment_mass_errors[i];
        slot[8][r] = q1.lower_flank[i].max(0.0).ln_1p();
        slot[9][r] = q1.upper_flank[i].max(0.0).ln_1p();
        slot[10][r] = ratio(q1.upper_half[i] - q1.lower_half[i], q1.upper_half[i] + q1.lower_half[i]);
    }

    CoreFeatures {
        score: candidate.score,
        mean_correlation,
        median_correlation: calculate_median(correlations),
        correlation_std: calculate_std(correlations),
        num_over_80: count_over(0.80, None),
        num_over_0_rank_0_5: count_over(0.0, Some(&rank_mask_0_5)),
        hyperscore_intensity_observation: calculate_hyperscore(
            &precursor.fragment_type,
            observation_intensities,
            matched_mask,
        ),
        hyperscore_intensity_library: calculate_hyperscore(
            &precursor.fragment_type,
            library_intensities,
            matched_mask,
        ),
        hyperscore_inverse_mass_error: calculate_hyperscore_inverse_mass_error(
            &precursor.fragment_type,
            observation_intensities,
            matched_mask,
            &fragment_mass_errors,
        ),
        rt_observed,
        delta_rt: rt_observed - precursor.rt,
        longest_b_series: longest_b_series as f32,
        longest_y_series: longest_y_series as f32,
        naa: precursor.naa as f32,
        weighted_mass_error: calculate_weighted_mean_absolute_error(
            &fragment_mass_errors,
            library_intensities,
        ),
        log10_b_ion_intensity: log10_ion_intensity(FragmentType::B),
        log10_y_ion_intensity: log10_ion_intensity(FragmentType::Y),
        fwhm_rt: calculate_fwhm_rt(
            &observation.median_profile_filtered,
            candidate.cycle_start,
            rt,
        ),
        median_profile_sum: observation.median_profile.iter().sum::<f32>(),
        num_profiles_filtered: observation.num_profiles_filtered as f32,
        log10_off_intensity: (off_mean(&|o| o.intensities.iter().sum::<f32>())
            + LOG_INTENSITY_EPSILON)
            .log10(),
        evidence_total: observation.evidence.iter().sum::<f32>(),
        evidence_libweighted,
        off_evidence_total: off_mean(&|o| o.evidence.iter().sum::<f32>()),
        q1_contrast: ratio(q1_in, q1_in + q1_lo + q1_hi),
        q1_balance: ratio(q1_uh - q1_lh, q1_uh + q1_lh),
        q1_flank_balance: ratio(q1_hi - q1_lo, q1_hi + q1_lo),
        f00_lib_share: slot[0][0],
        f00_ln_ions: slot[1][0],
        f00_ln_off_ions: slot[2][0],
        f00_ln_evidence: slot[3][0],
        f00_ln_off_evidence: slot[4][0],
        f00_correlation: slot[5][0],
        f00_off_correlation: slot[6][0],
        f00_mass_error: slot[7][0],
        f00_ln_q1_lower: slot[8][0],
        f00_ln_q1_upper: slot[9][0],
        f00_q1_balance: slot[10][0],
        f01_lib_share: slot[0][1],
        f01_ln_ions: slot[1][1],
        f01_ln_off_ions: slot[2][1],
        f01_ln_evidence: slot[3][1],
        f01_ln_off_evidence: slot[4][1],
        f01_correlation: slot[5][1],
        f01_off_correlation: slot[6][1],
        f01_mass_error: slot[7][1],
        f01_ln_q1_lower: slot[8][1],
        f01_ln_q1_upper: slot[9][1],
        f01_q1_balance: slot[10][1],
        f02_lib_share: slot[0][2],
        f02_ln_ions: slot[1][2],
        f02_ln_off_ions: slot[2][2],
        f02_ln_evidence: slot[3][2],
        f02_ln_off_evidence: slot[4][2],
        f02_correlation: slot[5][2],
        f02_off_correlation: slot[6][2],
        f02_mass_error: slot[7][2],
        f02_ln_q1_lower: slot[8][2],
        f02_ln_q1_upper: slot[9][2],
        f02_q1_balance: slot[10][2],
        f03_lib_share: slot[0][3],
        f03_ln_ions: slot[1][3],
        f03_ln_off_ions: slot[2][3],
        f03_ln_evidence: slot[3][3],
        f03_ln_off_evidence: slot[4][3],
        f03_correlation: slot[5][3],
        f03_off_correlation: slot[6][3],
        f03_mass_error: slot[7][3],
        f03_ln_q1_lower: slot[8][3],
        f03_ln_q1_upper: slot[9][3],
        f03_q1_balance: slot[10][3],
        f04_lib_share: slot[0][4],
        f04_ln_ions: slot[1][4],
        f04_ln_off_ions: slot[2][4],
        f04_ln_evidence: slot[3][4],
        f04_ln_off_evidence: slot[4][4],
        f04_correlation: slot[5][4],
        f04_off_correlation: slot[6][4],
        f04_mass_error: slot[7][4],
        f04_ln_q1_lower: slot[8][4],
        f04_ln_q1_upper: slot[9][4],
        f04_q1_balance: slot[10][4],
        f05_lib_share: slot[0][5],
        f05_ln_ions: slot[1][5],
        f05_ln_off_ions: slot[2][5],
        f05_ln_evidence: slot[3][5],
        f05_ln_off_evidence: slot[4][5],
        f05_correlation: slot[5][5],
        f05_off_correlation: slot[6][5],
        f05_mass_error: slot[7][5],
        f05_ln_q1_lower: slot[8][5],
        f05_ln_q1_upper: slot[9][5],
        f05_q1_balance: slot[10][5],
        f06_lib_share: slot[0][6],
        f06_ln_ions: slot[1][6],
        f06_ln_off_ions: slot[2][6],
        f06_ln_evidence: slot[3][6],
        f06_ln_off_evidence: slot[4][6],
        f06_correlation: slot[5][6],
        f06_off_correlation: slot[6][6],
        f06_mass_error: slot[7][6],
        f06_ln_q1_lower: slot[8][6],
        f06_ln_q1_upper: slot[9][6],
        f06_q1_balance: slot[10][6],
        f07_lib_share: slot[0][7],
        f07_ln_ions: slot[1][7],
        f07_ln_off_ions: slot[2][7],
        f07_ln_evidence: slot[3][7],
        f07_ln_off_evidence: slot[4][7],
        f07_correlation: slot[5][7],
        f07_off_correlation: slot[6][7],
        f07_mass_error: slot[7][7],
        f07_ln_q1_lower: slot[8][7],
        f07_ln_q1_upper: slot[9][7],
        f07_q1_balance: slot[10][7],
        f08_lib_share: slot[0][8],
        f08_ln_ions: slot[1][8],
        f08_ln_off_ions: slot[2][8],
        f08_ln_evidence: slot[3][8],
        f08_ln_off_evidence: slot[4][8],
        f08_correlation: slot[5][8],
        f08_off_correlation: slot[6][8],
        f08_mass_error: slot[7][8],
        f08_ln_q1_lower: slot[8][8],
        f08_ln_q1_upper: slot[9][8],
        f08_q1_balance: slot[10][8],
        f09_lib_share: slot[0][9],
        f09_ln_ions: slot[1][9],
        f09_ln_off_ions: slot[2][9],
        f09_ln_evidence: slot[3][9],
        f09_ln_off_evidence: slot[4][9],
        f09_correlation: slot[5][9],
        f09_off_correlation: slot[6][9],
        f09_mass_error: slot[7][9],
        f09_ln_q1_lower: slot[8][9],
        f09_ln_q1_upper: slot[9][9],
        f09_q1_balance: slot[10][9],
        f10_lib_share: slot[0][10],
        f10_ln_ions: slot[1][10],
        f10_ln_off_ions: slot[2][10],
        f10_ln_evidence: slot[3][10],
        f10_ln_off_evidence: slot[4][10],
        f10_correlation: slot[5][10],
        f10_off_correlation: slot[6][10],
        f10_mass_error: slot[7][10],
        f10_ln_q1_lower: slot[8][10],
        f10_ln_q1_upper: slot[9][10],
        f10_q1_balance: slot[10][10],
        f11_lib_share: slot[0][11],
        f11_ln_ions: slot[1][11],
        f11_ln_off_ions: slot[2][11],
        f11_ln_evidence: slot[3][11],
        f11_ln_off_evidence: slot[4][11],
        f11_correlation: slot[5][11],
        f11_off_correlation: slot[6][11],
        f11_mass_error: slot[7][11],
        f11_ln_q1_lower: slot[8][11],
        f11_ln_q1_upper: slot[9][11],
        f11_q1_balance: slot[10][11],
    }
}

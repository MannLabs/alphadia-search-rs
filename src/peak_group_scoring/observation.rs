//! What the feature blocks read of one candidate: its fragment XICs and their agreement with the median profile.

use numpy::ndarray::{Array2, Axis};

use crate::candidate::Candidate;
use crate::dense_xic_observation::{
    dense_evidence, mean_fragment_intensity, DenseXICMZObservation, DenseXICObservation,
};
use crate::peak_group_scoring::utils::{
    correlation_axis_0, filter_non_zero, median_axis_0, normalize_profiles,
};
use crate::precursor::Precursor;
use crate::traits::DIADataTrait;

pub struct PeakGroupObservation {
    /// fragment XICs: fragments x cycles
    pub dense_xic: Array2<f32>,
    /// observed m/z of the fragment XICs: fragments x cycles
    pub dense_mz: Array2<f32>,
    /// median of the normalized XICs
    pub median_profile: Vec<f32>,
    /// median of the normalized XICs with signal
    pub median_profile_filtered: Vec<f32>,
    /// number of fragment XICs with signal
    pub num_profiles_filtered: usize,
    /// correlation of each normalized XIC with `median_profile_filtered`
    pub correlations: Vec<f32>,
    /// observed intensity per fragment, summed over the candidate's cycles
    pub observation_intensities: Vec<f32>,
    /// observed intensity > 0 per fragment
    pub matched_mask: Vec<bool>,
    /// evidence (nats) per fragment, summed over the candidate's cycles; zeros when the data carry none
    pub evidence: Vec<f32>,
    /// The LOCAL CHANCE LEVEL of this candidate: what its fragments find OFF_TARGET_SHIFTS mass tolerances beside
    /// their m/z, where no fragment of the peptide is - in the same isolation window and the same cycles, so it
    /// measures how crowded exactly these spectra are. One entry per shift (below and above the m/z).
    pub off_target: Vec<OffTargetObservation>,
    /// where the fragment signal sits along Q1
    pub q1: Q1Profile,
}

/// The Q1 DIMENSION of a candidate: the intensity of each fragment (summed over the candidate's cycles, mean per
/// observation) in the observations that transmit the precursor and in those beside them. A fragment of the precursor
/// is in every observation of the footprint and in none beside it; an interfering precursor at another m/z covers a
/// part of the footprint and continues on one side.
pub struct Q1Profile {
    /// all observations that transmit the precursor
    pub inside: Vec<f32>,
    /// those of them centred below / above the precursor m/z
    pub lower_half: Vec<f32>,
    pub upper_half: Vec<f32>,
    /// the observations that transmit precursor m/z -/+ one window width and not the precursor
    pub lower_flank: Vec<f32>,
    pub upper_flank: Vec<f32>,
}

impl Q1Profile {
    fn new<T: DIADataTrait>(
        dia_data: &T,
        precursor: &Precursor,
        candidate: &Candidate,
        mass_tolerance: f32,
    ) -> Self {
        let valid = dia_data.get_valid_observations(precursor.mz);
        let mean = |obs: &[usize]| {
            mean_fragment_intensity(
                dia_data,
                obs,
                candidate.cycle_start,
                candidate.cycle_stop,
                mass_tolerance,
                &precursor.fragment_mz,
            )
        };
        let width = if valid.is_empty() {
            0.0
        } else {
            valid
                .iter()
                .map(|&i| {
                    let w = dia_data.isolation_window(i);
                    w[1] - w[0]
                })
                .sum::<f32>()
                / valid.len() as f32
        };
        let centre = |i: usize| {
            let w = dia_data.isolation_window(i);
            0.5 * (w[0] + w[1])
        };
        let lower: Vec<usize> = valid.iter().copied().filter(|&i| centre(i) < precursor.mz).collect();
        let upper: Vec<usize> = valid.iter().copied().filter(|&i| centre(i) >= precursor.mz).collect();
        let flank = |mz: f32| -> Vec<usize> {
            dia_data
                .get_valid_observations(mz)
                .into_iter()
                .filter(|i| !valid.contains(i))
                .collect()
        };
        let (lower_flank, upper_flank) = if width > 0.0 {
            (flank(precursor.mz - width), flank(precursor.mz + width))
        } else {
            (Vec::new(), Vec::new())
        };
        Self {
            inside: mean(&valid),
            lower_half: mean(&lower),
            upper_half: mean(&upper),
            lower_flank: mean(&lower_flank),
            upper_flank: mean(&upper_flank),
        }
    }
}

/// What a candidate's fragments find at m/z positions shifted off their own.
pub struct OffTargetObservation {
    /// intensity per fragment, summed over the candidate's cycles
    pub intensities: Vec<f32>,
    /// correlation of each shifted XIC with the candidate's `median_profile_filtered`
    pub correlations: Vec<f32>,
    /// evidence (nats) per fragment, summed over the candidate's cycles
    pub evidence: Vec<f32>,
}

/// The off-target positions lie this many mass tolerances below and above the fragment m/z: beside the window of the
/// fragment itself (1 tolerance each way) and far from its isotopes (1.003 / charge Th).
pub const OFF_TARGET_SHIFTS: f32 = 3.0;

impl PeakGroupObservation {
    pub fn new<T: DIADataTrait>(
        dia_data: &T,
        precursor: &Precursor,
        candidate: &Candidate,
        mass_tolerance: f32,
    ) -> Self {
        let dense_xic_mz_obs = DenseXICMZObservation::new(
            dia_data,
            precursor.mz,
            candidate.cycle_start,
            candidate.cycle_stop,
            mass_tolerance,
            &precursor.fragment_mz,
        );

        let normalized_xic = normalize_profiles(&dense_xic_mz_obs.dense_xic, 1);
        let filtered_xic = filter_non_zero(&normalized_xic);

        let median_profile = median_axis_0(&normalized_xic);
        let median_profile_filtered = median_axis_0(&filtered_xic);
        let correlations = correlation_axis_0(&median_profile_filtered, &normalized_xic);

        let observation_intensities = dense_xic_mz_obs.dense_xic.sum_axis(Axis(1)).to_vec();
        let matched_mask = observation_intensities.iter().map(|&x| x > 0.0).collect();

        let off_target = [-1.0f32, 1.0]
            .iter()
            .map(|sign| {
                let factor = 1.0 + sign * OFF_TARGET_SHIFTS * mass_tolerance * 1e-6;
                let shifted_mz: Vec<f32> = precursor.fragment_mz.iter().map(|mz| mz * factor).collect();
                let shifted = DenseXICObservation::new(
                    dia_data,
                    precursor.mz,
                    candidate.cycle_start,
                    candidate.cycle_stop,
                    mass_tolerance,
                    &shifted_mz,
                );
                OffTargetObservation {
                    evidence: dense_evidence(
                        dia_data,
                        precursor.mz,
                        candidate.cycle_start,
                        candidate.cycle_stop,
                        mass_tolerance,
                        &shifted_mz,
                    )
                    .sum_axis(Axis(1))
                    .to_vec(),
                    intensities: shifted.dense_xic.sum_axis(Axis(1)).to_vec(),
                    correlations: correlation_axis_0(
                        &median_profile_filtered,
                        &normalize_profiles(&shifted.dense_xic, 1),
                    ),
                }
            })
            .collect();

        Self {
            dense_xic: dense_xic_mz_obs.dense_xic,
            dense_mz: dense_xic_mz_obs.dense_mz,
            median_profile,
            median_profile_filtered,
            num_profiles_filtered: filtered_xic.shape()[0],
            correlations,
            observation_intensities,
            matched_mask,
            evidence: dense_evidence(
                dia_data,
                precursor.mz,
                candidate.cycle_start,
                candidate.cycle_stop,
                mass_tolerance,
                &precursor.fragment_mz,
            )
            .sum_axis(Axis(1))
            .to_vec(),
            off_target,
            q1: Q1Profile::new(dia_data, precursor, candidate, mass_tolerance),
        }
    }
}

//! What the feature blocks read of one candidate: its fragment XICs and their agreement with the median profile.

use numpy::ndarray::{Array2, Axis};

use crate::candidate::Candidate;
use crate::dense_xic_observation::XicExtractor;
use crate::isolation::{matched_filter, IsolatedPrecursor};
use crate::isotope::{isotope_mz, IsotopeOffset, MMINUS1, MONOISOTOPIC, MPLUS1};
use crate::peak_group_scoring::fragment_isotope::counts_for_isotope_features;
use crate::peak_group_scoring::utils::{
    correlation_axis_0, filter_non_zero, median_axis_0, normalize_profiles,
};
use crate::precursor::Precursor;
use crate::traits::DIADataTrait;

/// The isotope XICs of a candidate's fragments: fragments x cycles each.
pub struct IsotopeXics {
    /// isotope eligibility of each fragment (see `isotope_eligible_fragments`)
    pub eligible: Vec<bool>,
    /// M+1 XICs of the isotope-eligible fragments, zero in the other rows
    pub mplus1: Array2<f32>,
    /// M-1 XICs of the isotope-eligible fragments that co-elute and have a monoisotopic signal, zero in the other
    /// rows. Only the M-1 XICs of these fragments count in the isotope features.
    pub mminus1: Array2<f32>,
    /// monoisotopic fragment XICs
    pub monoisotopic: Array2<f32>,
    /// monoisotopic intensity per fragment, summed over the candidate's cycles
    pub monoisotopic_intensities: Vec<f32>,
    /// expected M+1 / M0 ratio per fragment in the scans of the XICs; None: the ratio of the fragment alone
    pub mplus1_ratio: Option<Vec<f32>>,
}

pub struct PeakGroupObservation {
    /// fragment XICs: fragments x cycles. With isotope XICs, the M+1 XIC of each isotope-eligible fragment is added
    /// to its monoisotopic XIC.
    pub dense_xic: Array2<f32>,
    /// observed m/z of the monoisotopic fragment XICs: fragments x cycles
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
    /// None if the observation has no isotope XICs
    pub isotope_xics: Option<IsotopeXics>,
    /// the quadrupole observations the XICs were extracted from: all whose isolation window contains the precursor
    /// m/z, so more than one where isolation windows overlap
    pub quadrupole_observation_indices: Vec<usize>,
    /// with the isolation: the weight of each quadrupole observation in the summed fragment XICs (see
    /// `IsolatedPrecursor::observation_weights`), for the window share
    pub observation_weights: Option<Vec<(usize, f32)>>,
}

impl PeakGroupObservation {
    /// The observation of a candidate.
    ///
    /// With `isotope_eligible` (one value per fragment), the observation also holds the M+1 and M-1 XICs of the
    /// fragments, and the M+1 XIC of each eligible fragment adds to its fragment XIC. The M+1 peak carries a large
    /// part of a fragment's signal, so weak fragments give more signal.
    pub fn new<T: DIADataTrait>(
        dia_data: &T,
        precursor: &Precursor,
        candidate: &Candidate,
        mass_tolerance: f32,
        isotope_eligible: Option<&[bool]>,
    ) -> Self {
        Self::with_isolation(
            dia_data,
            precursor,
            candidate,
            mass_tolerance,
            isotope_eligible,
            None,
        )
    }

    /// Like `new`. With `isolation`, each fragment XIC is the matched-filter estimate over all isolation windows and
    /// isotope peaks of the fragment (see `crate::isolation`), in units of the monoisotopic signal of the fully
    /// transmitted precursor, so that it compares directly with the library intensity. The isotope features still
    /// read the XICs of the own window, with the expected M+1 ratio of the own window.
    pub fn with_isolation<T: DIADataTrait>(
        dia_data: &T,
        precursor: &Precursor,
        candidate: &Candidate,
        mass_tolerance: f32,
        isotope_eligible: Option<&[bool]>,
        isolation: Option<&IsolatedPrecursor>,
    ) -> Self {
        let extractor = XicExtractor::new(
            dia_data,
            precursor.mz,
            candidate.cycle_start,
            candidate.cycle_stop,
            mass_tolerance,
        );
        let shape = (precursor.fragment_mz.len(), extractor.num_cycles());
        let mut monoisotopic = Array2::zeros(shape);
        let mut dense_mz = Array2::zeros(shape);
        extractor.fill_rows_with_mz(
            &mut monoisotopic,
            &mut dense_mz,
            precursor.fragment_mz.iter().copied().enumerate(),
        );

        let (dense_xic, isotopes) = match isotope_eligible {
            None => (monoisotopic, None),
            Some(eligible) => {
                let mut mplus1 = Array2::zeros(shape);
                extractor.fill_rows(&mut mplus1, isotope_rows(precursor, eligible, MPLUS1));
                (
                    &monoisotopic + &mplus1,
                    Some((monoisotopic, mplus1, eligible.to_vec())),
                )
            }
        };
        // with the isolation: one matched-filter estimate per fragment over all windows and isotope peaks
        let (dense_xic, observation_weights) = match isolation {
            None => (dense_xic, None),
            Some(isolation) => {
                let no_isotopes = vec![false; precursor.fragment_mz.len()];
                let (eligible, max_isotope) = match isotope_eligible {
                    Some(eligible) => (eligible, MPLUS1),
                    None => (no_isotopes.as_slice(), MONOISOTOPIC),
                };
                let rows = isolation.signal_rows(precursor, eligible, max_isotope);
                let (xic, mz) = isolation.extract(
                    dia_data,
                    precursor,
                    &rows,
                    candidate.cycle_start,
                    candidate.cycle_stop,
                    mass_tolerance,
                );
                let (_, estimate, _) = matched_filter(&rows, &xic, &mz, |row| row.fragment, true);
                let weights = isolation.observation_weights(&rows, precursor.fragment_mz.len());
                (estimate, Some(weights))
            }
        };

        let normalized_xic = normalize_profiles(&dense_xic, 1);
        let filtered_xic = filter_non_zero(&normalized_xic);

        let median_profile = median_axis_0(&normalized_xic);
        let median_profile_filtered = median_axis_0(&filtered_xic);
        let correlations = correlation_axis_0(&median_profile_filtered, &normalized_xic);

        let observation_intensities = dense_xic.sum_axis(Axis(1)).to_vec();
        let matched_mask = observation_intensities.iter().map(|&x| x > 0.0).collect();

        let isotope_xics = isotopes.map(|(monoisotopic, mplus1, eligible)| {
            let monoisotopic_intensities = monoisotopic.sum_axis(Axis(1)).to_vec();
            let counting: Vec<bool> = (0..eligible.len())
                .map(|i| {
                    counts_for_isotope_features(
                        eligible[i],
                        correlations[i],
                        monoisotopic_intensities[i],
                    )
                })
                .collect();
            let mut mminus1 = Array2::zeros(shape);
            extractor.fill_rows(&mut mminus1, isotope_rows(precursor, &counting, MMINUS1));
            IsotopeXics {
                eligible,
                mplus1,
                mminus1,
                monoisotopic,
                monoisotopic_intensities,
                mplus1_ratio: isolation.map(|isolation| {
                    (0..precursor.fragment_mz.len())
                        .map(|i| {
                            isolation.own_window_mplus1_ratio(
                                precursor.fragment_mz[i],
                                precursor.fragment_charge[i],
                            )
                        })
                        .collect()
                }),
            }
        });

        Self {
            dense_xic,
            dense_mz,
            median_profile,
            median_profile_filtered,
            num_profiles_filtered: filtered_xic.shape()[0],
            correlations,
            observation_intensities,
            matched_mask,
            isotope_xics,
            quadrupole_observation_indices: extractor.into_obs_indices(),
            observation_weights,
        }
    }

    /// The monoisotopic fragment XICs, which `dense_mz` belongs to.
    pub fn monoisotopic_xic(&self) -> &Array2<f32> {
        self.isotope_xics
            .as_ref()
            .map_or(&self.dense_xic, |isotopes| &isotopes.monoisotopic)
    }
}

/// The (row, m/z) pairs of the isotope peak `offset` of the fragments that `rows` marks.
fn isotope_rows<'a>(
    precursor: &'a Precursor,
    rows: &'a [bool],
    offset: IsotopeOffset,
) -> impl Iterator<Item = (usize, f32)> + Clone + 'a {
    (0..rows.len()).filter(move |&i| rows[i]).map(move |i| {
        (
            i,
            isotope_mz(
                precursor.fragment_mz[i],
                precursor.fragment_charge[i],
                offset,
            ),
        )
    })
}

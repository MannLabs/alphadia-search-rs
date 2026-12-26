//! Divides the signal of shared ions between the peptides that can explain it. `SPLIT.md` gives the model.

use std::collections::HashMap;

use rayon::prelude::*;

use super::algorithm::{mobility_overlap, observed_ions, CandidatePeak};
use super::fit::NoiseModel;
use super::ion_index::IonIndex;
use super::signal::LibraryIons;
use crate::kernel::FWHM_PER_SIGMA;
use crate::traits::DIADataTrait;

const PPM: f32 = 1e-6;
/// A competitor claims an ion if the peak window holds at least this share of its signal.
const MIN_OVERLAP: f64 = 0.01;
/// An ion counts as shared if the competitors explain at least this share of its signal.
const SHARED_ION: f64 = 0.2;
/// The apexes of twins, and of two forms of one peptide, are less than this many seconds apart.
const SAME_TIME: f32 = 3.0;
/// The ions that twins share have at least this part of the library intensity of both.
const TWIN_SHARED_INTENSITY: f64 = 0.5;
/// Upper bound of the rounding error of a sum of library intensities
const ROUNDING_ERROR: f64 = 1e-9;
/// Own evidence at which both twins stay
const TWIN_BOTH: f64 = 0.8;
/// The better twin stays if its own evidence is higher by this margin. Otherwise neither stays.
const TWIN_MARGIN: f64 = 0.8;

/// The names of `Split::features`
pub const FEATURE_NAMES: [&str; 6] = [
    "split_log_abundance",
    "split_cosine",
    "split_cosine_gain",
    "split_gain",
    "split_misfit",
    "split_num_unique",
];

/// The part of an ion that another peptide claims.
struct Claim {
    ion: usize,
    /// Index of the other peptide
    by: usize,
    /// Expected intensity for an abundance of 1 of the other peptide
    expected: f64,
}

/// The observed signal of each peptide, divided between the peptide and its competitors.
pub struct Split {
    /// The peptides. `elution` holds the weight of each cycle in `observed`.
    peaks: Vec<CandidatePeak>,
    /// Observed intensity of each ion
    observed: Vec<Vec<f64>>,
    mass_tolerance: f32,
    detection_limit: f64,
    /// Retention time of each apex in seconds
    apex: Vec<f32>,
    /// The later peptides that can be twins of each peptide
    twin_candidates: Vec<Vec<usize>>,
    /// Library intensity of each ion, with sum 1 over the ions of a peptide
    library: Vec<Vec<f64>>,
    claims: Vec<Vec<Claim>>,
    /// Abundance in the joint fit with the competitors
    abundance: Vec<f64>,
}

/// Two peptides that share most of their ions and elute together, with their own evidence.
pub struct Twins {
    pub pair: [usize; 2],
    evidence: [f64; 2],
}

impl Split {
    /// Only the peptides with `is_plausible` claim signal of others.
    pub fn new<T: DIADataTrait + Sync>(
        dia_data: &T,
        peaks: Vec<CandidatePeak>,
        is_plausible: &[bool],
        fwhm_rt: f32,
        fwhm_mobility: Option<f32>,
        mass_tolerance: f32,
    ) -> Self {
        let rt = &dia_data.rt_index().rt;
        let apex: Vec<f32> = peaks.iter().map(|peak| rt[peak.apex_cycle]).collect();
        // the elution profile of peptide `of` in the peak window of peptide `window`: a Gaussian at its apex
        let elution = |window: usize, of: usize| -> f64 {
            let peak: &CandidatePeak = &peaks[window];
            let weights = peak.elution.iter().zip(peak.first_cycle..);
            weights
                .map(|(weight, cycle)| {
                    let distance = f64::from((rt[cycle] - apex[of]) * FWHM_PER_SIGMA / fwhm_rt);
                    weight * (-0.5 * distance * distance).exp()
                })
                .sum()
        };
        let own_elution: Vec<f64> = (0..peaks.len())
            .into_par_iter()
            .map(|c| elution(c, c))
            .collect();
        let library: Vec<Vec<f64>> = peaks.par_iter().map(|p| normalized(&p.ions)).collect();
        let plausible = IonIndex::new(dia_data, &peaks, 0, fwhm_mobility, |c| {
            0..if is_plausible[c] { library[c].len() } else { 0 }
        });
        let strong_ions = IonIndex::new(dia_data, &peaks, 0, fwhm_mobility, |c| {
            strongest_ions(&library[c])
        });
        let (twin_candidates, claims): (Vec<Vec<usize>>, Vec<Vec<Claim>>) = (0..peaks.len())
            .into_par_iter()
            .map(|c| {
                let twin_candidates = strong_ions.matches(dia_data, &peaks, c, mass_tolerance);
                let mut twin_candidates: Vec<usize> = (twin_candidates.iter())
                    .map(|found| found.other)
                    .filter(|&other| other > c && (apex[c] - apex[other]).abs() < SAME_TIME)
                    .collect();
                twin_candidates.dedup();
                let mut claims = Vec::new();
                let matches = plausible.matches(dia_data, &peaks, c, mass_tolerance);
                for matches in matches.chunk_by(|a, b| a.other == b.other) {
                    let by = matches[0].other;
                    let overlap = (elution(c, by) / own_elution[by]).min(1.0)
                        * mobility_overlap(peaks[c].mobility, peaks[by].mobility, fwhm_mobility);
                    if overlap < MIN_OVERLAP {
                        continue;
                    }
                    claims.extend(matches.iter().map(|found| Claim {
                        ion: found.ion,
                        by,
                        expected: library[by][found.other_ion] * overlap,
                    }));
                }
                (twin_candidates, claims)
            })
            .unzip();
        let (observed, detection_limit) = observed_ions(dia_data, &peaks);
        let noise = NoiseModel::new(detection_limit);
        let abundance = (peaks.par_iter().zip(&claims))
            .map(|(peak, claims)| {
                let by_competitor = claims.chunk_by(|a, b| a.by == b.by);
                let competitors = by_competitor.map(|claims| &peaks[claims[0].by].ions);
                let columns: Vec<&LibraryIons> =
                    std::iter::once(&peak.ions).chain(competitors).collect();
                let mixed_spectrum = peak.window(dia_data).mixed_spectrum(&columns);
                let total: f64 = peak.ions.intensity.iter().copied().map(f64::from).sum();
                mixed_spectrum.abundance(&noise) * total
            })
            .collect();
        Self {
            peaks,
            observed,
            mass_tolerance,
            detection_limit,
            apex,
            twin_candidates,
            library,
            claims,
            abundance,
        }
    }

    /// The part of the signal of each ion that stays with peptide `c`.
    pub fn own_share(&self, c: usize) -> Vec<f64> {
        let mut other = vec![0.0; self.library[c].len()];
        for claim in &self.claims[c] {
            other[claim.ion] += self.abundance[claim.by] * claim.expected;
        }
        let own = self.library[c].iter().map(|l| self.abundance[c] * l);
        own.zip(other)
            .map(|(own, other)| {
                if other > 0.0 {
                    own / (own + other)
                } else {
                    1.0
                }
            })
            .collect()
    }

    /// The features `FEATURE_NAMES` of peptide `c`.
    pub fn features(&self, c: usize) -> [f32; FEATURE_NAMES.len()] {
        let (observed, library, abundance) =
            (&self.observed[c], &self.library[c], self.abundance[c]);
        let total: f64 = observed.iter().sum();
        if total <= 0.0 {
            return [0.0; FEATURE_NAMES.len()];
        }
        let (mut taken, mut unique) = (0.0, 0.0);
        let (mut signal, mut misfit_without, mut misfit) = (0.0, 0.0, 0.0);
        let (mut left_product, mut product) = (0.0, 0.0);
        for ((&y, &l), share) in observed.iter().zip(library).zip(self.own_share(c)) {
            let (left, other, weight) = (y * share, y * (1.0 - share), self.weight(y));
            // a shared ion is divided completely, so only the unshared ones can differ from the fit
            let own = if other > 0.0 { left } else { abundance * l };
            taken += other;
            unique += f64::from(y > 0.0 && other < SHARED_ION * y);
            signal += weight * y * y;
            misfit_without += weight * left * left;
            misfit += weight * (left - own) * (left - own);
            left_product += (left * l).sqrt();
            product += (y * l).sqrt();
        }
        let left = (total - taken).max(f64::MIN_POSITIVE);
        let cosine = left_product / left.sqrt();
        [
            (abundance + 1.0).log10(),
            cosine.min(1.0),
            cosine.min(1.0) - product / total.sqrt(),
            (misfit_without - misfit) / signal,
            misfit / signal,
            unique,
        ]
        .map(|value| value as f32)
    }

    /// All twins among the peptides.
    pub fn twins(&self) -> Vec<Twins> {
        let twins_of = |a: usize| {
            self.twin_candidates[a].iter().filter_map(move |&b| {
                let mz = |c: usize| &self.peaks[c].ions.mz;
                let (of_a, of_b): (Vec<usize>, Vec<usize>) =
                    shared_ions(mz(a), mz(b), self.mass_tolerance)
                        .into_iter()
                        .unzip();
                Some(Twins {
                    pair: [a, b],
                    evidence: [
                        self.own_evidence(a, b, &of_a)?,
                        self.own_evidence(b, a, &of_b)?,
                    ],
                })
            })
        };
        (0..self.apex.len())
            .into_par_iter()
            .flat_map_iter(twins_of)
            .collect()
    }

    /// The evidence for `c` on the ions that it does not share with `twin`: 1 if they are as strong as predicted from
    /// all ions of `c`, 0 without such ions, down to -1 if they are absent. The signal that the other competitors
    /// explain is taken away first. None if the ions `shared` hold too little of the library intensity of `c`.
    fn own_evidence(&self, c: usize, twin: usize, shared: &[usize]) -> Option<f64> {
        let library = &self.library[c];
        let mut is_shared = vec![false; library.len()];
        shared.iter().for_each(|&ion| is_shared[ion] = true);
        let unshared = || (0..library.len()).filter(|&ion| !is_shared[ion]);
        if unshared().map(|ion| library[ion]).sum::<f64>() > 1.0 - TWIN_SHARED_INTENSITY {
            return None;
        }
        let mut left = self.observed[c].clone();
        for claim in self.claims[c].iter().filter(|claim| claim.by != twin) {
            left[claim.ion] =
                (left[claim.ion] - self.abundance[claim.by] * claim.expected).max(0.0);
        }
        let abundance = self.fitted_abundance(&left, library)?;
        let (mut gain, mut expected) = (0.0, 0.0);
        for ion in unshared() {
            let (y, m) = (left[ion], abundance * library[ion]);
            let weight = self.weight(y.max(m));
            gain += weight * (y * y - (y - m) * (y - m));
            expected += weight * m * m;
        }
        Some(if expected > 0.0 {
            (gain / expected).clamp(-1.0, 1.0)
        } else {
            0.0
        })
    }

    /// The weighted least squares abundance of one peptide. None without library intensity.
    fn fitted_abundance(&self, observed: &[f64], library: &[f64]) -> Option<f64> {
        let (mut numerator, mut denominator) = (0.0, 0.0);
        for (&y, l) in observed.iter().zip(library) {
            let weight = self.weight(y);
            numerator += weight * l * y;
            denominator += weight * l * l;
        }
        (denominator > 0.0).then(|| numerator / denominator)
    }

    fn weight(&self, intensity: f64) -> f64 {
        NoiseModel::new(self.detection_limit).weight(intensity, 0.0)
    }

    pub fn into_apex(self) -> Vec<f32> {
        // One thread takes longer to free the small vectors of all peptides than all threads need for the features.
        self.peaks.into_par_iter().for_each(drop);
        self.claims.into_par_iter().for_each(drop);
        self.observed.into_par_iter().for_each(drop);
        self.library.into_par_iter().for_each(drop);
        self.twin_candidates.into_par_iter().for_each(drop);
        self.apex
    }
}

/// What `resolve` decides about each peptide, in the order of its input.
#[derive(Debug, PartialEq, Eq)]
pub struct Resolved {
    /// The peptides that stay
    pub stays: Vec<bool>,
    /// The peptides whose signal can be there: those that stay, and the twins that the signal does not tell apart.
    pub explains: Vec<bool>,
}

/// Which of the peptides `best_first` stay. `sequence` and `form` hold their peptide sequence, and their sequence,
/// charge and modifications without the sites, as numbers. `apex` has all peptides of the split.
///
/// - Of two twins with different sequences, both stay if both have own evidence. Otherwise the one with the clearly
///   higher own evidence stays, or none.
/// - Of one form with several modification sites at the same time, the best one stays.
pub fn resolve(
    twins: &[Twins],
    apex: &[f32],
    best_first: &[usize],
    sequence: &[u64],
    form: &[u64],
) -> Resolved {
    let mut position = vec![None; apex.len()];
    for (i, &c) in best_first.iter().enumerate() {
        position[c] = Some(i);
    }
    let mut stays = vec![true; best_first.len()];
    let mut explains = stays.clone();
    for twins in twins {
        let [Some(a), Some(b)] = twins.pair.map(|c| position[c]) else {
            continue;
        };
        let [own_a, own_b] = twins.evidence;
        if sequence[a] != sequence[b] && own_a.min(own_b) < TWIN_BOTH {
            let a_wins = own_a - own_b >= TWIN_MARGIN;
            let b_wins = own_b - own_a >= TWIN_MARGIN;
            stays[a] &= a_wins;
            stays[b] &= b_wins;
            explains[a] &= !b_wins;
            explains[b] &= !a_wins;
        }
    }
    let mut kept: HashMap<u64, Vec<f32>> = HashMap::new();
    for (i, &c) in best_first.iter().enumerate() {
        let times = kept.entry(form[i]).or_default();
        let is_best = times.iter().all(|time| (time - apex[c]).abs() >= SAME_TIME);
        stays[i] &= is_best;
        explains[i] &= is_best;
        if stays[i] {
            times.push(apex[c]);
        }
    }
    Resolved { stays, explains }
}

/// The library intensities with sum 1.
fn normalized(ions: &LibraryIons) -> Vec<f64> {
    let total: f64 = ions.intensity.iter().copied().map(f64::from).sum();
    let normalize = |&intensity| f64::from(intensity) / total.max(f64::MIN_POSITIVE);
    ions.intensity.iter().map(normalize).collect()
}

/// The strongest ions that together have more than the part of the library intensity that twins may leave unshared. Of
/// these ions, a twin shares at least one.
fn strongest_ions(library: &[f64]) -> Vec<usize> {
    let mut ions: Vec<usize> = (0..library.len()).collect();
    ions.sort_unstable_by(|&a, &b| library[b].total_cmp(&library[a]));
    let mut sum = 0.0;
    let is_enough = |&ion: &usize| {
        sum += library[ion];
        sum > 1.0 - TWIN_SHARED_INTENSITY + ROUNDING_ERROR
    };
    let count = ions.iter().position(is_enough);
    ions.truncate(count.map_or(ions.len(), |last| last + 1));
    ions
}

/// The pairs of ions of `a` and `b` that are within the mass tolerance. The m/z of both are sorted.
fn shared_ions(a: &[f32], b: &[f32], mass_tolerance: f32) -> Vec<(usize, usize)> {
    let (mut pairs, mut start) = (Vec::new(), 0);
    for (i, &mz) in a.iter().enumerate() {
        let tolerance = mass_tolerance * PPM * mz;
        while start < b.len() && b[start] < mz - tolerance {
            start += 1;
        }
        let in_tolerance = b[start..]
            .iter()
            .take_while(|&&other| other <= mz + tolerance);
        pairs.extend((start..).zip(in_tolerance).map(|(j, _)| (i, j)));
    }
    pairs
}

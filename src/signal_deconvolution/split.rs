//! Divides the signal of shared ions between the peptides that can explain it. `SPLIT.md` gives the model.

use rayon::prelude::*;

use super::algorithm::{detection_limit, CandidatePeak, CompetitorIndex};
use super::fit::NoiseModel;
use super::signal::LibraryIons;
use crate::kernel::FWHM_PER_SIGMA;
use crate::traits::DIADataTrait;

const PPM: f32 = 1e-6;
/// A competitor claims an ion if the peak window holds at least this share of its signal.
const MIN_OVERLAP: f64 = 0.01;
/// An ion counts as shared if the competitors explain at least this share of its signal.
const SHARED_ION: f64 = 0.2;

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
    /// Observed intensity of each ion
    observed: Vec<Vec<f64>>,
    detection_limit: f64,
    /// Library intensity of each ion, with sum 1 over the ions of a peptide
    library: Vec<Vec<f64>>,
    claims: Vec<Vec<Claim>>,
    /// Abundance in the joint fit with the competitors
    abundance: Vec<f64>,
}

impl Split {
    /// Only the peptides with `is_plausible` claim signal of others.
    pub fn new<T: DIADataTrait + Sync>(
        dia_data: &T,
        peaks: Vec<CandidatePeak>,
        is_plausible: &[bool],
        fwhm_rt: f32,
        mass_tolerance: f32,
    ) -> Self {
        let index = CompetitorIndex::new(dia_data, &peaks, 0);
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
        let own_elution: Vec<f64> = (0..peaks.len()).map(|c| elution(c, c)).collect();
        let library: Vec<Vec<f64>> = peaks.par_iter().map(|p| normalized(&p.ions)).collect();
        let claims: Vec<Vec<Claim>> = (0..peaks.len())
            .into_par_iter()
            .map(|c| {
                let neighbours = index.overlapping(dia_data, &peaks, c);
                let mut claims = Vec::new();
                for &by in neighbours.iter().filter(|&&by| is_plausible[by]) {
                    let overlap = (elution(c, by) / own_elution[by]).min(1.0);
                    if overlap < MIN_OVERLAP {
                        continue;
                    }
                    let shared = shared_ions(&peaks[c].ions.mz, &peaks[by].ions.mz, mass_tolerance);
                    claims.extend(shared.into_iter().map(|(ion, other)| Claim {
                        ion,
                        by,
                        expected: library[by][other] * overlap,
                    }));
                }
                claims
            })
            .collect();
        let detection_limit = detection_limit(dia_data, &peaks, mass_tolerance);
        let noise = NoiseModel::new(detection_limit);
        let (observed, abundance) = (peaks.par_iter().zip(&claims))
            .map(|(peak, claims)| {
                let window = peak.window(dia_data, mass_tolerance);
                let by_competitor = claims.chunk_by(|a, b| a.by == b.by);
                let competitors = by_competitor.map(|claims| &peaks[claims[0].by].ions);
                let columns: Vec<&LibraryIons> =
                    std::iter::once(&peak.ions).chain(competitors).collect();
                let abundance = window.mixed_spectrum(&columns).abundance(&noise);
                let total: f64 = peak.ions.intensity.iter().copied().map(f64::from).sum();
                (window.intensities(&peak.ions), abundance * total)
            })
            .unzip();
        Self {
            observed,
            detection_limit,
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

    fn weight(&self, intensity: f64) -> f64 {
        NoiseModel::new(self.detection_limit).weight(intensity, 0.0)
    }
}

/// The library intensities with sum 1.
fn normalized(ions: &LibraryIons) -> Vec<f64> {
    let total: f64 = ions.intensity.iter().copied().map(f64::from).sum();
    let normalize = |&intensity| f64::from(intensity) / total.max(f64::MIN_POSITIVE);
    ions.intensity.iter().map(normalize).collect()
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

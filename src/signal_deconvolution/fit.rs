//! Non-negative least squares of one mixed spectrum with an intensity-dependent noise model, and the gain in fit of one
//! candidate given its competitors. `DOCS.md` gives the model.

/// Reweighting steps of the fit. The weights depend on the fitted intensities, which settle within a few steps.
const MAX_REWEIGHTINGS: usize = 12;
/// Coordinate-descent sweeps between two reweightings.
const SWEEPS: usize = 4;
/// The fit stops when no abundance changes by more than this share of itself.
const RELATIVE_CONVERGENCE: f64 = 1e-3;

/// Relative error of the predicted library intensities, about the spread of strong ions around their prediction in
/// confident peptides without competitors. The decisions hardly depend on it, see `DOCS.md`.
const LIBRARY_ERROR: f64 = 0.3;

/// Variance of an observed ion intensity `x`: `limit^2 + limit x + (LIBRARY_ERROR x)^2`, for the detection limit, the
/// ion counting and the library. The faintest peaks are a few ions, so the detection limit is also the scale of the
/// counting noise.
#[derive(Debug, Clone, Copy)]
pub struct NoiseModel {
    detection_limit: f64,
}

impl NoiseModel {
    pub fn new(detection_limit: f64) -> Self {
        Self { detection_limit }
    }

    /// The inverse variance at the larger of both intensities. The cost of a row is thus at most `1 / LIBRARY_ERROR^2`,
    /// for foreign signal on an ion as well as for a predicted ion that is absent.
    fn weight(&self, observed: f64, fitted: f64) -> f64 {
        let (limit, x) = (self.detection_limit, observed.max(fitted));
        1.0 / (limit * limit + limit * x + LIBRARY_ERROR * LIBRARY_ERROR * x * x)
    }
}

/// The observed ions around one candidate and the library spectra that can explain them.
///
/// A row is one ion signal, observed or not. Column 0 is the candidate, the other columns are its competitors.
#[derive(Debug, Clone)]
pub struct MixedSpectrum {
    /// Observed intensity of each row, 0 for an ion without signal
    observed: Vec<f64>,
    /// Library intensity, one slice of `num_columns` per row
    library: Vec<f64>,
    num_columns: usize,
}

impl MixedSpectrum {
    pub fn new(observed: Vec<f64>, library: Vec<f64>, num_columns: usize) -> Self {
        assert_eq!(observed.len() * num_columns, library.len());
        Self {
            observed,
            library,
            num_columns,
        }
    }

    fn rows(&self) -> impl Iterator<Item = (f64, &[f64])> {
        self.observed
            .iter()
            .copied()
            .zip(self.library.chunks_exact(self.num_columns))
    }

    /// The share of the evidence for the candidate that remains next to its competitors, from 0 (the competitors
    /// explain its signal) to about 1 (they do not). 1 if there is no evidence that they could take.
    pub fn own_evidence(&self, noise: &NoiseModel) -> f64 {
        let alone = self.evidence(false, noise);
        if alone <= 0.0 {
            return 1.0;
        }
        self.evidence(true, noise) / alone
    }

    /// The fitted intensity of each row with all columns.
    pub fn fitted_intensities(&self, noise: &NoiseModel) -> Vec<f64> {
        let mut abundance = self.median_abundances();
        self.fit(&vec![true; self.num_columns], noise, &mut abundance);
        self.rows()
            .map(|(_, library)| abundance.iter().zip(library).map(|(a, s)| a * s).sum())
            .collect()
    }

    /// The evidence for the candidate: how much it improves the fit, in units of the noise variance (twice the log
    /// likelihood ratio). It is the cost of the best fit without the candidate minus the cost of the best fit with it.
    fn evidence(&self, with_competitors: bool, noise: &NoiseModel) -> f64 {
        let start = self.median_abundances();
        let mut active = vec![with_competitors; self.num_columns];

        active[0] = false;
        let mut without = start.clone();
        let cost_without = self.fit(&active, noise, &mut without);

        // The weights depend on the fit, so the cost can have two minima. One start gives the signal to the
        // competitors, the other one to each spectrum by its own ions.
        active[0] = true;
        without[0] = 0.0;
        let cost_from_competitors = self.fit(&active, noise, &mut without);
        let cost_from_medians = self.fit(&active, noise, &mut start.clone());

        cost_without - cost_from_competitors.min(cost_from_medians)
    }

    /// Fits the abundances of the `active` columns in place and returns the cost of the fit.
    fn fit(&self, active: &[bool], noise: &NoiseModel, abundance: &mut [f64]) -> f64 {
        let columns: Vec<usize> = (0..self.num_columns).filter(|&k| active[k]).collect();
        let mut fitted: Vec<f64> = self
            .rows()
            .map(|(_, library)| columns.iter().map(|&k| abundance[k] * library[k]).sum())
            .collect();
        for _ in 0..MAX_REWEIGHTINGS {
            let weights: Vec<f64> = self
                .observed
                .iter()
                .zip(&fitted)
                .map(|(&y, &m)| noise.weight(y, m))
                .collect();
            let mut largest_change = 0.0f64;
            for _ in 0..SWEEPS {
                for &k in &columns {
                    let (mut numerator, mut denominator) = (0.0, 0.0);
                    for (r, (y, library)) in self.rows().enumerate() {
                        let s = library[k];
                        if s > 0.0 {
                            numerator += weights[r] * s * (y - fitted[r] + abundance[k] * s);
                            denominator += weights[r] * s * s;
                        }
                    }
                    let updated = if denominator > 0.0 {
                        (numerator / denominator).max(0.0)
                    } else {
                        0.0
                    };
                    let change = updated - abundance[k];
                    if change != 0.0 {
                        for (m, (_, library)) in fitted.iter_mut().zip(self.rows()) {
                            *m += change * library[k];
                        }
                        largest_change = largest_change
                            .max(change.abs() / (updated + abundance[k] + noise.detection_limit));
                        abundance[k] = updated;
                    }
                }
            }
            if largest_change < RELATIVE_CONVERGENCE {
                break;
            }
        }
        self.observed
            .iter()
            .zip(&fitted)
            .map(|(&y, &m)| {
                let m = m.max(0.0);
                (y - m) * (y - m) * noise.weight(y, m)
            })
            .sum()
    }

    /// The library-weighted median of `observed / library` of each column.
    fn median_abundances(&self) -> Vec<f64> {
        (0..self.num_columns)
            .map(|k| {
                let mut ratios: Vec<(f64, f64)> = self
                    .rows()
                    .filter(|(_, library)| library[k] > 0.0)
                    .map(|(y, library)| (y / library[k], library[k]))
                    .collect();
                ratios.sort_by(|a, b| a.0.total_cmp(&b.0));
                let half = ratios.iter().map(|(_, s)| s).sum::<f64>() / 2.0;
                let mut below = 0.0;
                ratios
                    .iter()
                    .find(|(_, s)| {
                        below += s;
                        below >= half
                    })
                    .map_or(0.0, |&(ratio, _)| ratio)
            })
            .collect()
    }
}

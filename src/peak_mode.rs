//! Peak mode: the data are a PEAK LIST (one fitted peak per signal, intensity in ions), not raw samples.
//!
//! In the default (sample) mode a fragment chromatogram is the sum of everything within the mass tolerance. That is
//! right for samples of a profile peak, which have to be added up, and wrong for a peak list: there every entry already
//! is one whole peak, and summing adds a neighbouring peak to the fragment whenever one falls into the window.
//!
//! In peak mode, per cycle and isolation window, a fragment takes the ONE peak nearest to its expected m/z, and only
//! if that peak lies within its own position uncertainty:
//!
//! ```text
//! accepted if |m/z offset| <= n_sigma * sigma(ions), and never beyond the mass tolerance of the search
//! ```
//!
//! `sigma(ions)` is the measured position scatter (ppm) of a peak of that many ions. It is a TABLE measured on the raw
//! file by the caller, not a formula: on a TOF the scatter falls with the ions more slowly than 1 / sqrt(ions) and
//! ends on a floor. Between the table's entries it is interpolated linearly in log(ions); outside them the first and
//! the last entry hold. A weak peak is therefore accepted further from the expected m/z than a strong one, instead of
//! one tolerance for all.
//!
//! The mode is read once from the environment: `ALPHADIA_PEAK_MODE=1`, `ALPHADIA_PEAK_SIGMA_TABLE` as
//! `ions:sigma_ppm,ions:sigma_ppm,...` (ascending ions) and `ALPHADIA_PEAK_N_SIGMA`.

use once_cell::sync::Lazy;

#[derive(Debug, Clone, PartialEq)]
pub struct PeakMode {
    /// ln(ions) of the table entries, ascending
    ln_ions: Vec<f32>,
    /// position scatter of a peak of that many ions, ppm
    sigma_ppm: Vec<f32>,
    /// acceptance in standard deviations
    pub n_sigma: f32,
}

impl PeakMode {
    /// `table`: (ions, sigma in ppm), at least one entry, ascending ions.
    pub fn new(table: &[(f32, f32)], n_sigma: f32) -> Self {
        assert!(!table.is_empty(), "peak mode needs a sigma table");
        assert!(
            table.windows(2).all(|w| w[0].0 < w[1].0),
            "the sigma table must have ascending ions"
        );
        Self {
            ln_ions: table.iter().map(|&(ions, _)| ions.max(1e-6).ln()).collect(),
            sigma_ppm: table.iter().map(|&(_, sigma)| sigma).collect(),
            n_sigma,
        }
    }

    /// The position scatter in ppm of a peak of `ions` ions.
    #[inline]
    pub fn sigma_ppm(&self, ions: f32) -> f32 {
        let x = ions.max(1e-6).ln();
        let n = self.ln_ions.len();
        if x <= self.ln_ions[0] {
            return self.sigma_ppm[0];
        }
        if x >= self.ln_ions[n - 1] {
            return self.sigma_ppm[n - 1];
        }
        let i = self.ln_ions.partition_point(|&v| v <= x);
        let f = (x - self.ln_ions[i - 1]) / (self.ln_ions[i] - self.ln_ions[i - 1]);
        self.sigma_ppm[i - 1] + f * (self.sigma_ppm[i] - self.sigma_ppm[i - 1])
    }

    /// The accepted m/z offset in ppm of a peak of `ions` ions, at most `mass_tolerance`.
    #[inline]
    pub fn tolerance_ppm(&self, ions: f32, mass_tolerance: f32) -> f32 {
        (self.n_sigma * self.sigma_ppm(ions)).min(mass_tolerance)
    }
}

fn parse_table(text: &str) -> Option<Vec<(f32, f32)>> {
    let mut table = Vec::new();
    for entry in text.split(',') {
        let (ions, sigma) = entry.split_once(':')?;
        table.push((ions.trim().parse().ok()?, sigma.trim().parse().ok()?));
    }
    (!table.is_empty()).then_some(table)
}

static PEAK_MODE: Lazy<Option<PeakMode>> = Lazy::new(|| {
    if std::env::var("ALPHADIA_PEAK_MODE").ok().as_deref() != Some("1") {
        return None;
    }
    let table = std::env::var("ALPHADIA_PEAK_SIGMA_TABLE")
        .ok()
        .and_then(|text| parse_table(&text))
        .expect("ALPHADIA_PEAK_MODE=1 needs ALPHADIA_PEAK_SIGMA_TABLE as ions:sigma_ppm,ions:sigma_ppm,...");
    let n_sigma = std::env::var("ALPHADIA_PEAK_N_SIGMA")
        .ok()
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(2.5);
    let mode = PeakMode::new(&table, n_sigma);
    println!("alphadia-search-rs peak mode: n_sigma {n_sigma}, sigma table (ions:ppm) {table:?}");
    Some(mode)
});

/// The peak mode of this process, `None` in the default (sample) mode.
pub fn peak_mode() -> Option<&'static PeakMode> {
    PEAK_MODE.as_ref()
}

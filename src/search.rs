//! The search of one raw file: selects, scores and quantifies the peak groups of a spectral library in DIA data.
//!
//! The only place that maps the optimization context to the parameters of the steps, so that every step searches with
//! the same tolerances.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::candidate::CandidateCollection;
use crate::dia_data::DIAData;
use crate::optimization_context::OptimizationContext;
use crate::peak_group_quantification::{
    self, QuantificationParameters, DEFAULT_QUANTIFICATION_TOP_K_FRAGMENTS,
};
use crate::peak_group_scoring::features::CandidateFeatureCollection;
use crate::peak_group_scoring::{self, FeatureSet, ScoringParameters};
use crate::peak_group_selection::{self, SelectionParameters};
use crate::speclib_flat::SpecLibFlat;
use crate::speclib_flat_quantified::SpecLibFlatQuantified;

/// The parameters of the three steps, derived from one optimization context.
#[derive(Clone, Debug)]
struct StepParameters {
    selection: SelectionParameters,
    scoring: ScoringParameters,
    quantification: QuantificationParameters,
}

impl StepParameters {
    fn try_new(
        context: &OptimizationContext,
        peak_length: usize,
        top_k_fragments_selection: usize,
        top_k_fragments_scoring: usize,
    ) -> Result<Self, String> {
        for (name, value) in [
            ("top_k_fragments_selection", top_k_fragments_selection),
            ("top_k_fragments_scoring", top_k_fragments_scoring),
        ] {
            if value == 0 {
                return Err(format!("{name} must be at least 1"));
            }
        }
        // The steps compute in f32, the context keeps the values in f64.
        let fragment_tolerance = context.ms2_error as f32;
        Ok(Self {
            selection: SelectionParameters {
                fwhm_rt: context.fwhm_rt as f32,
                peak_length,
                mass_tolerance: fragment_tolerance,
                rt_tolerance: context.rt_error as f32,
                candidate_count: context.num_candidates,
                top_k_fragments: top_k_fragments_selection,
                rt_prior: context
                    .rt_prior
                    .map(|(scale, df)| (scale as f32, df as f32)),
                ..SelectionParameters::default()
            },
            scoring: ScoringParameters {
                mass_tolerance: fragment_tolerance,
                top_k_fragments: top_k_fragments_scoring,
                ..ScoringParameters::default()
            },
            quantification: QuantificationParameters {
                tolerance_ppm: fragment_tolerance,
                top_k_fragments: DEFAULT_QUANTIFICATION_TOP_K_FRAGMENTS,
            },
        })
    }
}

/// Searches a spectral library in DIA data with the parameters of one optimization context.
///
/// A new optimization context needs a new `Search`.
#[pyclass(frozen)]
pub struct Search {
    dia_data: Py<DIAData>,
    speclib: Py<SpecLibFlat>,
    steps: StepParameters,
}

#[pymethods]
impl Search {
    /// - `peak_length`: length of a peak group in cycles from the apex, e.g. 5 for the apex plus/minus 5 cycles.
    /// - `top_k_fragments_selection`, `top_k_fragments_scoring`: maximum number of fragments per precursor.
    #[new]
    #[pyo3(signature = (
        dia_data,
        speclib,
        context,
        *,
        peak_length,
        top_k_fragments_selection,
        top_k_fragments_scoring,
    ))]
    fn new(
        dia_data: Py<DIAData>,
        speclib: Py<SpecLibFlat>,
        context: OptimizationContext,
        peak_length: usize,
        top_k_fragments_selection: usize,
        top_k_fragments_scoring: usize,
    ) -> PyResult<Self> {
        let steps = StepParameters::try_new(
            &context,
            peak_length,
            top_k_fragments_selection,
            top_k_fragments_scoring,
        )
        .map_err(PyValueError::new_err)?;
        Ok(Self {
            dia_data,
            speclib,
            steps,
        })
    }

    /// Selects the peak group candidates of all precursors. With a `score_cutoff`, keeps only the candidates with a
    /// score above it.
    #[pyo3(signature = (*, score_cutoff = None))]
    fn select(&self, py: Python<'_>, score_cutoff: Option<f32>) -> CandidateCollection {
        let params = SelectionParameters {
            score_cutoff,
            ..self.steps.selection.clone()
        };
        peak_group_selection::search(&params, &self.dia_data.borrow(py), self.speclib.get())
    }

    /// Computes the features of `feature_set` for the candidates.
    fn score(
        &self,
        py: Python<'_>,
        candidates: &CandidateCollection,
        feature_set: FeatureSet,
    ) -> CandidateFeatureCollection {
        let params = ScoringParameters {
            feature_set,
            ..self.steps.scoring.clone()
        };
        peak_group_scoring::score(
            &params,
            &self.dia_data.borrow(py),
            self.speclib.get(),
            candidates,
        )
    }

    /// Quantifies the fragments of the candidates. Without `top_k_fragments`, quantifies all fragments of a precursor.
    #[pyo3(signature = (candidates, *, top_k_fragments = None))]
    fn quantify(
        &self,
        py: Python<'_>,
        candidates: &CandidateCollection,
        top_k_fragments: Option<usize>,
    ) -> PyResult<SpecLibFlatQuantified> {
        let mut params = self.steps.quantification.clone();
        if let Some(top_k_fragments) = top_k_fragments {
            if top_k_fragments == 0 {
                return Err(PyValueError::new_err("top_k_fragments must be at least 1"));
            }
            params.top_k_fragments = top_k_fragments;
        }
        Ok(peak_group_quantification::quantify(
            &params,
            &self.dia_data.borrow(py),
            self.speclib.get(),
            candidates,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::peak_group_scoring::tests::feature_sets::{dia_data, library};

    fn context() -> OptimizationContext {
        OptimizationContext::try_new(120.0, 30.0, 15.0, 0.1, 5.0, 0.01, 2, 0.0, Some((20.0, 5.0)))
            .unwrap()
    }

    #[test]
    fn test_every_step_uses_the_fragment_tolerance_of_the_context() {
        // given / when
        let steps = StepParameters::try_new(&context(), 4, 12, 100).unwrap();

        // then
        assert_eq!(steps.selection.mass_tolerance, 15.0);
        assert_eq!(steps.scoring.mass_tolerance, 15.0);
        assert_eq!(steps.quantification.tolerance_ppm, 15.0);
    }

    #[test]
    fn test_selection_uses_the_context_and_the_settings() {
        // given / when
        let selection = StepParameters::try_new(&context(), 4, 12, 100)
            .unwrap()
            .selection;

        // then
        assert_eq!(selection.fwhm_rt, 5.0);
        assert_eq!(selection.rt_tolerance, 120.0);
        assert_eq!(selection.candidate_count, 2);
        assert_eq!(selection.rt_prior, Some((20.0, 5.0)));
        assert_eq!(selection.peak_length, 4);
        assert_eq!(selection.top_k_fragments, 12);
        assert_eq!(selection.score_cutoff, None);
    }

    #[test]
    fn test_scoring_and_quantification_fragment_counts() {
        // given / when
        let steps = StepParameters::try_new(&context(), 4, 12, 100).unwrap();

        // then
        assert_eq!(steps.scoring.top_k_fragments, 100);
        assert_eq!(
            steps.quantification.top_k_fragments,
            DEFAULT_QUANTIFICATION_TOP_K_FRAGMENTS
        );
    }

    #[test]
    fn test_try_new_rejects_zero_fragments() {
        // when
        let selection = StepParameters::try_new(&context(), 4, 0, 100);
        let scoring = StepParameters::try_new(&context(), 4, 12, 0);

        // then
        assert!(selection.unwrap_err().contains("top_k_fragments_selection"));
        assert!(scoring.unwrap_err().contains("top_k_fragments_scoring"));
    }

    #[test]
    fn test_search_selects_scores_and_quantifies() {
        Python::initialize();
        Python::attach(|py| {
            // given
            let search = Search::new(
                Py::new(py, dia_data()).unwrap(),
                Py::new(py, library()).unwrap(),
                context(),
                3,
                12,
                100,
            )
            .unwrap();

            // when
            let candidates = search.select(py, None);
            let features = search.score(py, &candidates, FeatureSet::Calibration);
            let quantified = search.quantify(py, &candidates, Some(3)).unwrap();

            // then
            assert!(!candidates.is_empty());
            assert_eq!(features.len(), candidates.len());
            assert!(quantified.num_precursors() > 0);
            assert!(search.quantify(py, &candidates, Some(0)).is_err());
        });
    }
}

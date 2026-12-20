use crate::peak_group_selection::apex_features::{ApexFeatures, NAMES, RT_ERROR};
use super::{pretrained, Label, Peaks, Ranker, NUM_INPUTS, RT_CAP_SECONDS, RT_CAP_SIGMAS};

#[test]
fn test_the_embedded_network_has_the_inputs_of_the_features() {
    let network = pretrained();
    assert_eq!(network.dims()[0], NUM_INPUTS);
    assert_eq!(network.dims()[2], 1);
}

#[test]
fn test_the_retention_time_inputs_are_capped() {
    let mut features = ApexFeatures([0.0; NAMES.len()]);
    features.0[RT_ERROR] = 1000.0;
    let inputs = Ranker::raw_inputs(&features, 10.0);
    assert_eq!(inputs[RT_ERROR], RT_CAP_SECONDS);
    assert_eq!(inputs[NAMES.len()], RT_CAP_SIGMAS);
    assert_eq!(inputs[NAMES.len() + 1], RT_CAP_SIGMAS * RT_CAP_SIGMAS);
}

#[test]
fn test_too_few_examples_give_no_ranker() {
    // Given: one high-confidence precursor and one decoy, a peak each
    let features = vec![ApexFeatures([1.0; NAMES.len()]), ApexFeatures([0.0; NAMES.len()])];
    let peaks = Peaks {
        features: &features,
        first: &[0, 1, 2],
        labels: &[Label::HighConfidence, Label::Decoy],
        folds: &[0, 1],
    };

    // When / Then: the ranker is not fitted
    assert!(Ranker::fit(&peaks, 5.0).is_none());
}

#[test]
fn test_the_fitted_ranker_prefers_the_high_confidence_precursors() {
    // Given: 200 high-confidence precursors with a high cosine and 200 decoys with a low one, in two folds
    let cosine = NAMES.iter().position(|&name| name == "cosine").unwrap();
    let mut features = Vec::new();
    let mut labels = Vec::new();
    for i in 0..400 {
        let mut values = [0.0; NAMES.len()];
        let high_confidence = i < 200;
        values[cosine] = if high_confidence { 0.9 } else { 0.3 } + (i % 7) as f32 * 0.01;
        features.push(ApexFeatures(values));
        labels.push(if high_confidence { Label::HighConfidence } else { Label::Decoy });
    }
    let first: Vec<usize> = (0..=400).collect();
    let folds: Vec<usize> = (0..400).map(|i| i % 2).collect();
    let peaks = Peaks {
        features: &features,
        first: &first,
        labels: &labels,
        folds: &folds,
    };

    // When: the ranker is fitted and scores a peak of each kind
    let ranker = Ranker::fit(&peaks, 5.0).unwrap();
    let scores = ranker.scores(&[features[0], features[200]], 0);

    // Then: the high-confidence peak scores higher
    assert!(scores[0] > scores[1]);
}

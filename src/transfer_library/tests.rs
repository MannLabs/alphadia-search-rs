use super::median;

#[test]
fn test_median_of_an_odd_count_is_the_middle_value() {
    // Given: three correlations
    let mut correlations = [0.9, 0.1, 0.5];

    // When: their median is taken
    let result = median(&mut correlations);

    // Then: it is the middle value
    assert_eq!(result, Some(0.5));
}

#[test]
fn test_median_of_an_even_count_is_the_mean_of_the_middle_values() {
    // Given: four correlations
    let mut correlations = [0.9, 0.1, 0.5, 0.3];

    // When: their median is taken
    let result = median(&mut correlations);

    // Then: it is the mean of the two middle values, as in numpy
    assert_eq!(result, Some(0.4));
}

#[test]
fn test_median_without_values_is_none() {
    // Given: a precursor without a fragment that has intensity
    let mut correlations: [f32; 0] = [];

    // When: the median is taken
    let result = median(&mut correlations);

    // Then: there is no median
    assert_eq!(result, None);
}

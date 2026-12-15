use super::*;

#[test]
fn test_get_num_threads() {
    // Given: the global thread pool
    // When: its number of threads is read
    let num_threads = get_num_threads();

    // Then: it has at least one thread
    assert!(num_threads > 0, "Should have at least one thread");
}

#[test]
fn test_set_num_threads_accepts_a_started_pool_of_the_same_size() {
    // Given: a global thread pool that a parallel operation started
    let started_threads = rayon::current_num_threads();

    // When: the number of threads is set to the size of that pool
    let result = set_num_threads(Some(started_threads));

    // Then: the call succeeds, and a different size is an error
    assert_eq!(result, Ok(()));
    assert!(set_num_threads(Some(started_threads + 1)).is_err());
}

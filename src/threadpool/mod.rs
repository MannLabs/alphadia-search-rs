use once_cell::sync::Lazy;
use std::sync::Mutex;

static THREADPOOL_INIT: Lazy<Mutex<Option<usize>>> = Lazy::new(|| Mutex::new(None));

/// Set the number of threads for Rayon's global thread pool.
///
/// This function is idempotent: calling it multiple times with the same thread count
/// will succeed. However, attempting to change the thread count after initialization
/// will return an error.
///
/// This function must be called before any parallel operations are performed.
/// If called after parallelization has started, it will return an error.
///
/// # Arguments
///
/// * `num_threads` - The number of threads to use. If None, uses all available CPUs.
///
/// # Returns
///
/// * `Ok(())` if successful or if already initialized with the same thread count
/// * `Err(String)` if attempting to change thread count or if configuration failed
pub fn set_num_threads(num_threads: Option<usize>) -> Result<(), String> {
    let mut initialized = THREADPOOL_INIT
        .lock()
        .map_err(|e| format!("Failed to acquire lock: {e}"))?;

    if let Some(n) = num_threads {
        if n == 0 {
            return Err("Number of threads must be greater than 0".to_string());
        }
    }

    let requested_threads = num_threads.unwrap_or_else(rayon::current_num_threads);

    if let Some(current_threads) = *initialized {
        if current_threads == requested_threads {
            return Ok(());
        }
        return Err(format!(
            "Thread pool already initialized with {current_threads} threads, cannot change to {requested_threads}"
        ));
    }

    let mut builder = rayon::ThreadPoolBuilder::new();
    if let Some(n) = num_threads {
        builder = builder.num_threads(n);
    }

    let built = builder.build_global();
    let actual_threads = rayon::current_num_threads();
    // A parallel operation before the first call starts the global pool with one thread per CPU.
    if let Err(e) = built {
        if actual_threads != requested_threads {
            return Err(format!("Failed to configure thread pool: {e}"));
        }
    }
    *initialized = Some(actual_threads);
    Ok(())
}

/// Get the current number of threads in use by Rayon.
///
/// # Returns
///
/// The number of threads in the current thread pool.
pub fn get_num_threads() -> usize {
    rayon::current_num_threads()
}

#[cfg(test)]
mod tests;

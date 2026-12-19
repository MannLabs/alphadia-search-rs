//! This module sorts the candidates by score and compares each candidate with the worse
//! candidates in the isolation windows that hold it. If two candidates claim the same fragment
//! ions, the better candidate invalidates the worse candidate. `DOCS.md` gives the data layout
//! and an example.
//!
//! A candidate that loses does not compete again. It cannot invalidate another candidate, and
//! no other candidate can invalidate it. The order of the comparisons therefore decides which
//! candidates survive. For this reason, this module sorts the candidates itself. It does not use
//! the row order of the caller.

/// Two candidates compete only if they share this number of ions or more. Fewer shared ions
/// are a coincidence.
///
/// This value is an empirical threshold, not a physical constant. With fewer than three
/// ions, a shared series can occur by chance. No caller needs a different value, so this
/// module keeps the value constant.
const MIN_OVERLAPPING_FRAGMENTS: usize = 3;

/// A candidate also competes in the windows that hold its first isotopes. The quadrupole
/// isolates them there, so their fragments are in the MS2 spectra of those windows too.
const COMPETING_ISOTOPES: f32 = 2.0;

/// The m/z distance of two neighbouring isotopes at charge 1, the 13C - 12C mass difference.
const ISOTOPE_SPACING: f32 = 1.003_355;

/// Counts the ions that two candidates have in common, within `mass_tol_ppm`.
///
/// The ppm distance is relative to `frag_mz_1`, so the count is not fully symmetric. The
/// caller gives the ions of the candidate that claims the signal as `frag_mz_1`. This makes
/// the reference clear.
fn fragment_overlap(frag_mz_1: &[f32], frag_mz_2: &[f32], mass_tol_ppm: f32) -> usize {
    frag_mz_1
        .iter()
        .map(|&mz1| {
            frag_mz_2
                .iter()
                .filter(|&&mz2| (mz1 - mz2).abs() / mz1 * 1e6 < mass_tol_ppm)
                .count()
        })
        .sum()
}

/// The RT tolerance in seconds: `rt_tol_seconds`, or `rt_tol_cycles` cycles of `cycle_time`
/// if that is longer.
pub fn rt_tolerance(rt_tol_seconds: f32, rt_tol_cycles: f32, cycle_time: f32) -> f32 {
    rt_tol_seconds.max(rt_tol_cycles * cycle_time)
}

/// The isolation windows `[lower, upper)` that hold any m/z from the monoisotopic peak to the
/// last competing isotope. A candidate outside all windows gets the index `windows.len()`, which
/// all such candidates share.
fn windows_of(mz: f32, charge: u8, windows: &[[f32; 2]]) -> Vec<usize> {
    let last_isotope = mz + COMPETING_ISOTOPES * ISOTOPE_SPACING / f32::from(charge);
    let held: Vec<usize> = windows
        .iter()
        .enumerate()
        .filter(|(_, [lower, upper])| *lower <= last_isotope && mz < *upper)
        .map(|(window, _)| window)
        .collect();
    if held.is_empty() {
        vec![windows.len()]
    } else {
        held
    }
}

/// The rows with the lowest (best) `proba` first. `precursor_idx` breaks a tie. The result
/// therefore does not depend on the row order of the caller.
fn priority_order(proba: &[f64], precursor_idx: &[i64]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..proba.len()).collect();
    order.sort_by(|&a, &b| {
        proba[a]
            .total_cmp(&proba[b])
            .then_with(|| precursor_idx[a].cmp(&precursor_idx[b]))
    });
    order
}

/// Gives a `valid` mask in the candidate order of the caller.
///
/// `fragment_mz` holds the ions of all candidates. `frag_start_idx` and `frag_stop_idx` give
/// the range of each candidate. The function gives an error if the array lengths do not
/// agree, if a fragment range is outside `fragment_mz`, or if a float input contains NaN.
#[allow(clippy::too_many_arguments)]
pub fn compete_for_fragments(
    precursor_mz: &[f32],
    precursor_charge: &[u8],
    precursor_idx: &[i64],
    proba: &[f64],
    rt_observed: &[f32],
    frag_start_idx: &[i64],
    frag_stop_idx: &[i64],
    fragment_mz: &[f32],
    windows: &[[f32; 2]],
    rt_tol_seconds: f32,
    mass_tol_ppm: f32,
) -> Result<Vec<bool>, String> {
    validate_lengths(
        precursor_mz,
        precursor_charge,
        precursor_idx,
        proba,
        rt_observed,
        frag_start_idx,
        frag_stop_idx,
    )?;
    validate_fragment_ranges(frag_start_idx, frag_stop_idx, fragment_mz.len())?;
    validate_no_nan("precursor_mz", precursor_mz.iter().map(|&mz| mz.into()))?;
    validate_no_nan("proba", proba.iter().copied())?;
    validate_no_nan("rt_observed", rt_observed.iter().map(|&rt| rt.into()))?;
    validate_no_nan("fragment_mz", fragment_mz.iter().map(|&mz| mz.into()))?;
    validate_charges(precursor_charge)?;

    let n = precursor_mz.len();
    let order = priority_order(proba, precursor_idx);
    let mut rank_of = vec![0; n];
    for (rank, &row) in order.iter().enumerate() {
        rank_of[row] = rank;
    }
    let candidate_windows: Vec<Vec<usize>> = (0..n)
        .map(|row| windows_of(precursor_mz[row], precursor_charge[row], windows))
        .collect();

    // The candidates of each window as (RT, rank), sorted by RT, so that each comparison looks
    // only at the candidates within the RT tolerance.
    let mut members: Vec<Vec<(f32, usize)>> = vec![Vec::new(); windows.len() + 1];
    for row in 0..n {
        for &window in &candidate_windows[row] {
            members[window].push((rt_observed[row], rank_of[row]));
        }
    }
    for window in &mut members {
        window.sort_by(|a, b| a.0.total_cmp(&b.0));
    }

    let frags =
        |row: usize| &fragment_mz[frag_start_idx[row] as usize..frag_stop_idx[row] as usize];
    let mut valid_by_rank = vec![true; n];
    for (rank, &row) in order.iter().enumerate() {
        if !valid_by_rank[rank] {
            continue;
        }
        let rt = rt_observed[row];
        let frags_i = frags(row);
        for &window in &candidate_windows[row] {
            let window = &members[window];
            // The same f32 differences as the tolerance test below, so the range holds exactly the
            // candidates closer than `rt_tol_seconds`.
            let first = window.partition_point(|&(other_rt, _)| rt - other_rt >= rt_tol_seconds);
            for &(other_rt, other_rank) in &window[first..] {
                if other_rt - rt >= rt_tol_seconds {
                    break;
                }
                if other_rank <= rank || !valid_by_rank[other_rank] {
                    continue;
                }
                if fragment_overlap(frags_i, frags(order[other_rank]), mass_tol_ppm)
                    >= MIN_OVERLAPPING_FRAGMENTS
                {
                    valid_by_rank[other_rank] = false;
                }
            }
        }
    }

    Ok(rank_of.iter().map(|&rank| valid_by_rank[rank]).collect())
}

fn validate_lengths(
    precursor_mz: &[f32],
    precursor_charge: &[u8],
    precursor_idx: &[i64],
    proba: &[f64],
    rt_observed: &[f32],
    frag_start_idx: &[i64],
    frag_stop_idx: &[i64],
) -> Result<(), String> {
    let n = precursor_mz.len();
    let lengths = [
        precursor_charge.len(),
        precursor_idx.len(),
        proba.len(),
        rt_observed.len(),
        frag_start_idx.len(),
        frag_stop_idx.len(),
    ];
    if lengths.iter().any(|&len| len != n) {
        return Err(format!(
            "per-candidate arrays must all have length {n}, got precursor_charge={}, precursor_idx={}, proba={}, rt_observed={}, frag_start_idx={}, frag_stop_idx={}",
            lengths[0], lengths[1], lengths[2], lengths[3], lengths[4], lengths[5]
        ));
    }
    Ok(())
}

/// The competition does not check the limits when it makes a slice of `fragment_mz`. Each
/// range must therefore be correct before the competition starts.
fn validate_fragment_ranges(
    frag_start_idx: &[i64],
    frag_stop_idx: &[i64],
    fragment_mz_len: usize,
) -> Result<(), String> {
    for (i, (&start, &stop)) in frag_start_idx.iter().zip(frag_stop_idx).enumerate() {
        if start < 0 || stop < start || stop as usize > fragment_mz_len {
            return Err(format!(
                "invalid fragment range at index {i}: [{start}, {stop}) is out of bounds for fragment_mz of length {fragment_mz_len}"
            ));
        }
    }
    Ok(())
}

/// A float input that contains NaN is an error. A NaN loses each comparison, and it has no
/// position in the sort order. One NaN can therefore change which candidates survive.
fn validate_no_nan(name: &str, values: impl IntoIterator<Item = f64>) -> Result<(), String> {
    for (index, value) in values.into_iter().enumerate() {
        if value.is_nan() {
            return Err(format!(
                "{name} must not contain NaN, found one at index {index}"
            ));
        }
    }
    Ok(())
}

/// A charge of 0 would put the isotopes at an infinite m/z, in every window.
fn validate_charges(precursor_charge: &[u8]) -> Result<(), String> {
    match precursor_charge.iter().position(|&charge| charge == 0) {
        Some(index) => Err(format!(
            "precursor_charge must be at least 1, found 0 at index {index}"
        )),
        None => Ok(()),
    }
}

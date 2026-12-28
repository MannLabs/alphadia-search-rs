//! How far the background correction of every precursor can be trusted.

use rayon::prelude::*;

use super::noise::median;

/// Libraries of two halves of every precursor's fragments, which alternate by descending library
/// intensity. A fragment of the other half has the intensity 0, so the fit leaves it out.
pub fn split_library(
    intensity_library: &[f32],
    precursor: &[usize],
    n_precursors: usize,
) -> [Vec<f32>; 2] {
    let mut order: Vec<usize> = (0..intensity_library.len()).collect();
    order.sort_by(|&a, &b| intensity_library[b].total_cmp(&intensity_library[a]));
    let mut halves = [
        vec![0.0; intensity_library.len()],
        vec![0.0; intensity_library.len()],
    ];
    let mut rank = vec![0; n_precursors];
    for ion in order {
        let l = intensity_library[ion];
        if l.is_finite() && l > 0.0 {
            let index = precursor[ion];
            halves[rank[index] % 2][ion] = l;
            rank[index] += 1;
        }
    }
    halves
}

/// Reliability in [0, 1] of the ratios of every precursor between the runs: the agreement of its two
/// half quantities, stepped up to all fragments (Spearman-Brown). 0 where the halves share no two runs.
pub fn reliability(halves: [&[f64]; 2], n_runs: usize, n_precursors: usize) -> Vec<f64> {
    let [a, b] = halves.map(|quantity| ratio_profiles(quantity, n_runs, n_precursors));
    a.iter()
        .zip(&b)
        .map(|(a, b)| {
            let (mut product, mut squares) = (0.0, 0.0);
            for (x, y) in a.iter().zip(b) {
                if x.is_finite() && y.is_finite() {
                    product += x * y;
                    squares += x * x + y * y;
                }
            }
            if product > 0.0 {
                let r = 2.0 * product / squares;
                2.0 * r / (1.0 + r)
            } else {
                0.0
            }
        })
        .collect()
}

/// Quantities of every precursor relative to its mean, without the median shift of every run.
fn ratio_profiles(quantity: &[f64], n_runs: usize, n_precursors: usize) -> Vec<Vec<f64>> {
    let mut profiles: Vec<Vec<f64>> = (0..n_precursors)
        .into_par_iter()
        .map(|index| {
            let mut profile: Vec<f64> = (0..n_runs)
                .map(|run| quantity[run * n_precursors + index])
                .collect();
            centre(&mut profile);
            profile
        })
        .collect();
    let shifts: Vec<f64> = (0..n_runs)
        .into_par_iter()
        .map(|run| {
            let mut values: Vec<f64> = profiles
                .iter()
                .map(|profile| profile[run])
                .filter(|value| value.is_finite())
                .collect();
            if values.is_empty() {
                0.0
            } else {
                median(&mut values)
            }
        })
        .collect();
    profiles.par_iter_mut().for_each(|profile| {
        for (value, shift) in profile.iter_mut().zip(&shifts) {
            *value -= shift;
        }
        centre(profile);
    });
    profiles
}

fn centre(profile: &mut [f64]) {
    let (sum, n) = profile
        .iter()
        .filter(|value| value.is_finite())
        .fold((0.0, 0), |(sum, n), value| (sum + value, n + 1));
    if n > 0 {
        let mean = sum / n as f64;
        profile.iter_mut().for_each(|value| *value -= mean);
    }
}

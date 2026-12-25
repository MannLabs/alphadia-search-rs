use super::algorithm::{decoy_rt, SEED};
use super::linear::LinearRt;
use super::network::{Network, NetworkParameters};
use super::peptide::{Peptide, Peptides, AMINO_ACIDS};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

/// Peptides of 7 to 19 residues without modifications, and their RT.
pub struct Library {
    sequences: Vec<u8>,
    naa: Vec<u8>,
    no_modifications: Vec<u8>,
    pub rt: Vec<f32>,
}

const WIDTH: usize = 20;

impl Library {
    pub fn peptides(&self) -> Peptides<'_> {
        Peptides {
            sequences: &self.sequences,
            sequence_width: WIDTH,
            naa: &self.naa,
            num_oxidations: &self.no_modifications,
            num_acetylations: &self.no_modifications,
        }
    }

    /// The decoys and their RT: the third residue of each target becomes another one.
    fn decoys(&self) -> (Vec<u8>, Vec<f32>) {
        let mut decoys = self.sequences.clone();
        for row in decoys.chunks_mut(WIDTH) {
            row[2] = if b"FILVWY".contains(&row[2]) {
                b'G'
            } else {
                b'L'
            };
        }
        let rt = decoys.chunks(WIDTH).map(synthetic_rt).collect();
        (decoys, rt)
    }

    fn row(&mut self, from: &Library, i: usize) {
        self.sequences
            .extend_from_slice(&from.sequences[i * WIDTH..][..WIDTH]);
        self.naa.push(from.naa[i]);
        self.no_modifications.push(0);
        self.rt.push(from.rt[i]);
    }
}

/// An RT that depends on the composition, and on the combination of two positions, which a linear model misses.
fn synthetic_rt(row: &[u8]) -> f32 {
    let hydrophobic = row.iter().filter(|aa| b"FILVWY".contains(aa)).count() as f64;
    let combination = (row[3] < b'L') == (row[4] < b'L');
    let logit = 0.3 * hydrophobic - 1.5 + if combination { 0.8 } else { -0.8 };
    (1.0 / (1.0 + (-logit).exp())) as f32
}

pub fn synthetic(num_peptides: usize, seed: u64) -> Library {
    let mut rng = StdRng::seed_from_u64(seed);
    let naa: Vec<u8> = (0..num_peptides).map(|_| rng.random_range(7..20)).collect();
    let mut sequences = vec![0; num_peptides * WIDTH];
    for (row, &n) in sequences.chunks_mut(WIDTH).zip(&naa) {
        row[..n as usize].fill_with(|| AMINO_ACIDS[rng.random_range(0..AMINO_ACIDS.len())]);
    }
    let rt = sequences.chunks(WIDTH).map(synthetic_rt).collect();
    Library {
        sequences,
        no_modifications: vec![0; num_peptides],
        naa,
        rt,
    }
}

/// A small network, which trains fast.
fn small_network() -> NetworkParameters {
    NetworkParameters {
        min_peptides: 5_000,
        widths: (32, 16),
        batch_size: 256,
        ..NetworkParameters::default()
    }
}

fn root_mean_square_error(a: &[f32], b: &[f32]) -> f64 {
    let sum: f64 = a.iter().zip(b).map(|(a, b)| f64::from(a - b).powi(2)).sum();
    (sum / a.len() as f64).sqrt()
}

#[test]
fn test_decoy_rt_is_closer_to_the_rt_of_the_decoy_than_the_rt_of_the_target() {
    // Given: a library for the linear model only, and one that also trains the network
    for num_peptides in [4_900, 15_000] {
        let library = synthetic(num_peptides, 1);
        let (decoys, expected) = library.decoys();

        // When: the RT of the decoys is predicted
        let targets = library.peptides();
        let rt = decoy_rt(&targets, &decoys, &library.rt, &small_network()).unwrap();

        // Then: the error is smaller than that of the RT of the target
        let error = root_mean_square_error(&rt, &expected);
        let copied = root_mean_square_error(&library.rt, &expected);
        assert!(error < 0.6 * copied, "{error} and {copied}");
    }
}

#[test]
fn test_network_learns_what_the_linear_model_misses() {
    // Given: peptides, of which a part is not used for the fit
    let library = synthetic(12_000, 1);
    let targets = library.peptides();
    let peptides: Vec<Peptide> = (0..targets.len()).map(|i| targets.get(i)).collect();
    let y: Vec<f64> = library
        .rt
        .iter()
        .map(|&rt| f64::from(rt / (1.0 - rt)).ln())
        .collect();
    let (fit, held_out) = peptides.split_at(10_000);

    // When: both models are fit
    let linear = LinearRt::fit(fit, &y[..fit.len()]);
    let y_linear = linear.predict(&peptides);
    let (linear_fit, linear_held_out) = y_linear.split_at(fit.len());
    let network = Network::fit(fit, &y[..fit.len()], linear_fit, &small_network(), SEED);

    // Then: the network removes most of the error of the linear model for the other peptides
    let missed: Vec<f32> = linear_held_out
        .iter()
        .zip(&y[fit.len()..])
        .map(|(linear, y)| (y - linear) as f32)
        .collect();
    let error = root_mean_square_error(&network.predict(held_out, linear_held_out), &missed);
    let error_linear = root_mean_square_error(&missed, &vec![0.0; missed.len()]);
    assert!(error < 0.5 * error_linear, "{error} and {error_linear}");
}

#[test]
fn test_decoy_rt_does_not_depend_on_the_number_of_threads_or_the_order_of_the_targets() {
    // Given: a library that trains the network, and the same library reversed with some targets repeated
    let library = synthetic(5_100, 5);
    let n = library.naa.len();
    let order: Vec<usize> = (0..n).rev().chain(0..100).collect();
    let mut reordered = synthetic(0, 0);
    order.iter().for_each(|&i| reordered.row(&library, i));
    let rt_with_threads = |library: &Library, num_threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(num_threads)
            .build()
            .unwrap();
        let (targets, decoys) = (library.peptides(), library.decoys().0);
        pool.install(|| decoy_rt(&targets, &decoys, &library.rt, &small_network()).unwrap())
    };

    // When: the RT of the decoys is predicted
    let rt = rt_with_threads(&library, 1);
    let rt_threads = rt_with_threads(&library, 3);
    let rt_reordered = rt_with_threads(&reordered, 2);

    // Then: all values are the same
    assert_eq!(rt, rt_threads);
    for (&i, &value) in order.iter().zip(&rt_reordered) {
        assert!((value - rt[i]).abs() < 1e-6, "{value} is not {}", rt[i]);
    }
}

#[test]
fn test_decoy_rt_on_a_scale_with_negative_values() {
    // Given: a library with an indexed RT from -30 to 130
    let mut library = synthetic(6_000, 1);
    let indexed = |rt: &f32| 160.0 * rt - 30.0;
    let (decoys, expected) = library.decoys();
    let expected: Vec<f32> = expected.iter().map(indexed).collect();
    library.rt = library.rt.iter().map(indexed).collect();

    // When: the RT of the decoys is predicted
    let parameters = NetworkParameters::default();
    let rt = decoy_rt(&library.peptides(), &decoys, &library.rt, &parameters).unwrap();

    // Then: the error is smaller than that of the RT of the target
    let error = root_mean_square_error(&rt, &expected);
    let copied = root_mean_square_error(&library.rt, &expected);
    assert!(error < 0.6 * copied, "{error} and {copied}");
}

#[test]
fn test_decoys_keep_the_rt_of_the_target_without_a_model_or_a_finite_rt() {
    // Given: too few targets for a fit, targets with one RT, and a target without RT
    let small = synthetic(100, 1);
    let mut one_rt = synthetic(6_000, 1);
    one_rt.rt.fill(0.5);
    let mut missing = synthetic(6_000, 1);
    missing.rt[7] = f32::NAN;

    // When: the RT of the decoys is predicted
    let predict =
        |l: &Library| decoy_rt(&l.peptides(), &l.decoys().0, &l.rt, &small_network()).unwrap();

    // Then: the decoys have the RT of their target
    assert_eq!(predict(&small), small.rt);
    assert_eq!(predict(&one_rt), one_rt.rt);
    let rt = predict(&missing);
    assert!(rt[7].is_nan() && rt.iter().filter(|rt| rt.is_nan()).count() == 1);
}

#[test]
fn test_decoy_rt_of_a_decoy_that_is_its_target_is_the_rt_of_the_target() {
    let (library, parameters) = (synthetic(6_000, 4), small_network());
    let targets = library.peptides();
    let rt = decoy_rt(&targets, &library.sequences, &library.rt, &parameters).unwrap();
    assert_eq!(rt, library.rt);
}

#[test]
fn test_columns_of_different_lengths_are_an_error() {
    let library = synthetic(10, 4);
    let is_error = |decoys: &[u8], rt: &[f32]| {
        decoy_rt(&library.peptides(), decoys, rt, &small_network()).is_err()
    };
    assert!(is_error(&library.sequences[WIDTH..], &library.rt));
    assert!(is_error(&library.sequences, &library.rt[1..]));
}

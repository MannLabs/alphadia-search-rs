use super::*;
use crate::decoy_rt::tests::synthetic;

#[test]
fn test_one_cycle_is_that_of_torch() {
    // torch.optim.lr_scheduler.OneCycleLR(optimizer, 3e-3, total_steps=100)
    for (step, rate, beta) in [(0, 1.2e-4, 0.95), (29, 3e-3, 0.85), (99, 1.2e-8, 0.95)] {
        let (r, b) = one_cycle(step, 100, 3e-3);
        assert!((r - rate).abs() < 1e-6 * rate, "rate of step {step}: {r}");
        assert!((b - beta).abs() < 1e-6, "beta of step {step}: {b}");
    }
}

#[test]
fn test_gradient_is_the_finite_difference_of_the_loss() {
    // Given: a small network with random parameters
    let library = synthetic(UNIT_ROWS, 2);
    let targets = library.peptides();
    let peptides: Vec<Peptide> = (0..UNIT_ROWS).map(|i| targets.get(i)).collect();
    let (linear, y) = (vec![0.0; UNIT_ROWS], &library.rt);
    let x = Inputs::new(&peptides, &linear);
    let rows: Vec<u32> = (0..UNIT_ROWS as u32).collect();
    let mut network = Network::new((16, 8), &mut StdRng::seed_from_u64(3));

    // When: the gradient is computed
    let (mut unit, mut d0) = (network.unit(), vec![0.0; UNIT_ROWS * 16]);
    network.gradient(get_backend(), &x, y, &rows, 1.0, &mut unit, &mut d0);
    let mut grad = vec![0.0; NUM_EMBEDDINGS * 16];
    embedding_gradient(&x, &rows, &d0, 16, &mut grad);
    grad.extend(unit.dense_grad.iter().chain(&unit.hidden_grad));

    // Then: it is the finite difference, for the largest gradient of the weights and of the biases of each layer
    let num_input = network.input.len();
    let mut loss_after_shift = |i: usize, by: f32| -> f64 {
        match i.checked_sub(num_input) {
            None => network.input[i] += by,
            Some(i) => network.hidden.update(|params| params[i] += by),
        }
        let output = network.predict(&peptides, &linear);
        let errors = output.iter().zip(y).map(|(z, y)| f64::from(z - y));
        errors.map(|e| 0.5 * e * e).sum()
    };
    let mut layers = vec![0, NUM_EMBEDDINGS * 16, num_input - 16];
    layers.extend([0, 128, 136, 200, 208, 216, 217].map(|start| num_input + start));
    for layer in layers.windows(2) {
        let largest = (layer[0]..layer[1]).max_by(|&i, &j| grad[i].abs().total_cmp(&grad[j].abs()));
        let i = largest.unwrap();
        let step = 2e-3;
        let above = loss_after_shift(i, step);
        let below = loss_after_shift(i, -2.0 * step);
        loss_after_shift(i, step);
        let expected = (above - below) / (2.0 * f64::from(step));
        assert!(
            (expected - f64::from(grad[i])).abs() < 5e-2 * expected.abs(),
            "parameter {i}: {} is not {expected}",
            grad[i]
        );
    }
}

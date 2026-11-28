//! What the exact search ([`super::search`]) and the slow-mode search
//! ([`super::slow_search`]) share: a sparse graph as a weight per full edge
//! (0 for one left out), its spanning-tree start, the batched adds and the
//! Adam fit of the log-weights, each driven by a gradient of the error.

use super::spectral::Edge;
use crate::matrix::graph::maximum_spanning_tree;

/// A weight's ceiling in the fit, as a multiple of the largest full weight.
const MAX_WEIGHT_GAIN: f64 = 20.0;

/// Adam's moment decays.
const ADAM_BETAS: (f64, f64) = (0.9, 0.999);

/// An error at one sparse graph and its gradient in every edge weight.
pub(super) trait ErrorGradient {
    /// The error (Φ or Φ_k).
    fn error(&self) -> f64;
    /// `∂error/∂w̃` on `edge`: negative where more weight on it lowers the
    /// error.
    fn at(&self, edge: &Edge) -> f64;
}

/// `Σ (pᵢ − qᵢ)²`: two nodes' rows of a node-major table apart.
pub(super) fn gap(p: &[f64], q: &[f64]) -> f64 {
    p.iter().zip(q).map(|(a, b)| (a - b).powi(2)).sum()
}

/// The edges kept, by index.
pub(super) fn kept(w: &[f64]) -> impl Iterator<Item = usize> + '_ {
    (0..w.len()).filter(|&e| w[e] > 0.0)
}

/// The maximum spanning tree of the connected `n`-node graph `edges`, at
/// the full weights.
pub(super) fn spanning_tree(n: usize, edges: &[Edge]) -> Vec<f64> {
    let mut w = vec![0.0; edges.len()];
    for e in maximum_spanning_tree(n, edges) {
        w[e] = edges[e].2;
    }
    w
}

/// The first-order change in the error of adding each edge left out at its
/// full weight, lowest (best) first.
pub(super) fn addition_gains(
    edges: &[Edge],
    w: &[f64],
    g: &impl ErrorGradient,
) -> Vec<(f64, usize)> {
    let mut gains: Vec<(f64, usize)> = (0..w.len())
        .filter(|&e| w[e] == 0.0)
        .map(|e| (g.at(&edges[e]) * edges[e].2, e))
        .collect();
    gains.sort_by(|a, b| a.0.total_cmp(&b.0));
    gains
}

/// Add edges at their full weight, in `rounds` batches, those whose weight
/// lowers the error most first (by `gradient` at the graph so far), until
/// `keep` are kept.
pub(super) fn add_in_batches<G: ErrorGradient>(
    edges: &[Edge],
    w: &mut [f64],
    keep: usize,
    rounds: usize,
    mut gradient: impl FnMut(&[f64]) -> G,
) {
    let mut kept_now = kept(w).count();
    let mut rounds = rounds.max(1);
    while kept_now < keep {
        let g = gradient(w);
        let batch = (keep - kept_now).div_ceil(rounds);
        for (_, e) in addition_gains(edges, w, &g).into_iter().take(batch) {
            w[e] = edges[e].2;
        }
        kept_now += batch;
        rounds = (rounds - 1).max(1);
    }
}

/// Fit the kept weights from `w`, whose gradient is `g` and evaluation
/// state `state`: Adam on their logs, `steps` steps at `rate`, each weight
/// at most 20 times the largest full weight, `evaluate(w, state)` giving the
/// next gradient and state. Returns the weights with the lowest error seen,
/// with their gradient and state.
pub(super) fn fit_log_weights<G: ErrorGradient, S: Clone>(
    edges: &[Edge],
    mut w: Vec<f64>,
    (g, state): (G, S),
    steps: usize,
    rate: f64,
    mut evaluate: impl FnMut(&[f64], S) -> (G, S),
) -> (Vec<f64>, G, S) {
    let ceiling = (MAX_WEIGHT_GAIN * edges.iter().map(|e| e.2).fold(0.0, f64::max)).ln();
    let kept: Vec<usize> = kept(&w).collect();
    let mut theta: Vec<f64> = kept.iter().map(|&e| w[e].ln()).collect();
    let (mut m1, mut m2) = (vec![0.0; kept.len()], vec![0.0; kept.len()]);
    let (b1, b2) = ADAM_BETAS;
    let mut slopes: Vec<f64> = kept.iter().map(|&e| g.at(&edges[e]) * w[e]).collect();
    let mut current_state = state.clone();
    let mut best = (w.clone(), g, state);
    for step in 1..=steps {
        for (q, &e) in kept.iter().enumerate() {
            let grad = slopes[q];
            m1[q] = b1 * m1[q] + (1.0 - b1) * grad;
            m2[q] = b2 * m2[q] + (1.0 - b2) * grad * grad;
            let m1_hat = m1[q] / (1.0 - b1.powi(step as i32));
            let m2_hat = m2[q] / (1.0 - b2.powi(step as i32));
            theta[q] = (theta[q] - rate * m1_hat / (m2_hat.sqrt() + 1e-12)).min(ceiling);
            w[e] = theta[q].exp();
        }
        let (g, next_state) = evaluate(&w, current_state);
        slopes = kept.iter().map(|&e| g.at(&edges[e]) * w[e]).collect();
        current_state = next_state;
        if g.error() < best.1.error() {
            best = (w.clone(), g, current_state.clone());
        }
    }
    best
}

/// Each kept weight as it will be written: its f32 value, never 0.
pub(super) fn as_written(w: &mut [f64]) {
    for x in w.iter_mut().filter(|x| **x > 0.0) {
        *x = f64::from((*x as f32).max(f32::MIN_POSITIVE));
    }
}

/// What a search gives for one piece.
pub(super) struct PieceResult {
    /// A weight per full edge, 0 for one left out.
    pub weights: Vec<f64>,
    /// The error minimised, at these weights.
    pub error: f64,
    /// Whether the solves this rests on converged.
    pub converged: bool,
}

//! DSE on one connected piece: the search of Fitz-Gibbon et al. (2026,
//! Algorithm 1), each step ranked by Φ's exact gradient ([`Gradient`]):
//!
//! 1. the maximum spanning tree, so the sparse graph is connected;
//! 2. edges added in batches, those whose weight lowers Φ most first, to
//!    the budget;
//! 3. every weight rescaled by `(n − 1) / Σ w̃ R` (`R` the full graph's
//!    effective resistance), kept when it lowers Φ;
//! 4. swaps of a kept edge for one left out, ranked over the 20 best of
//!    each, a few checked exactly, the best that lowers Φ taken, and none
//!    that disconnects;
//! 5. the kept weights fitted by Adam on their logs, each at most 20 times
//!    the largest full weight;
//!
//! 4 and 5 done `swap_rounds` times. Each step costs one eigendecomposition
//! of the sparse Laplacian, O(n³); a spectrum already in hand (a swap
//! checked, a rescale, the best fit) is passed on, not computed again. The
//! adds and the fit are [`super::common`]'s, shared with the slow-mode
//! search.

use super::common::{
    add_in_batches, addition_gains, as_written, fit_log_weights, kept, spanning_tree,
    ErrorGradient, PieceResult,
};
use super::spectral::{phi, Edge, Gradient, Spectrum};
use super::DseArgs;
use crate::matrix::graph::is_connected;

/// Candidates of each kind a swap is chosen among.
const SWAP_CANDIDATES: usize = 20;

/// One connected piece and the search over its sparse subgraphs.
pub(super) struct Piece<'a> {
    n: usize,
    edges: &'a [Edge],
    full: Spectrum,
    args: &'a DseArgs,
}

impl<'a> Piece<'a> {
    /// The connected `n`-node graph `edges` (each pair once).
    pub fn new(n: usize, edges: &'a [Edge], args: &'a DseArgs) -> Self {
        Self {
            n,
            edges,
            full: Spectrum::of(n, edges),
            args,
        }
    }

    /// The sparse graph of `keep` edges (at least a spanning tree's), each
    /// kept weight as it will be written (f32), and Φ of those.
    pub fn sparsify(&self, keep: usize) -> PieceResult {
        let mut w = spanning_tree(self.n, self.edges);
        add_in_batches(self.edges, &mut w, keep, self.args.add_rounds, |w| {
            self.gradient(w).0
        });
        let (mut w, mut spectrum) = self.rescaled(w);
        // Without an exact check no swap can be taken.
        let swaps = if self.args.exact_checks == 0 {
            0
        } else {
            self.args.max_swaps
        };
        for _ in 0..self.args.swap_rounds {
            let mut g = Gradient::new(&self.full, &spectrum);
            for _ in 0..swaps {
                let Some((next, next_spectrum)) = self.swap(&w, &g) else {
                    break;
                };
                (w, spectrum) = (next, next_spectrum);
                g = Gradient::new(&self.full, &spectrum);
            }
            let fitted = fit_log_weights(
                self.edges,
                w,
                (g, spectrum),
                self.args.fit_steps,
                self.args.fit_rate,
                |w, _| self.gradient(w),
            );
            (w, _, spectrum) = fitted;
        }
        as_written(&mut w);
        let error = phi(&self.full, &self.spectrum(&w));
        PieceResult {
            weights: w,
            error,
            converged: true,
        }
    }

    fn spectrum(&self, w: &[f64]) -> Spectrum {
        let edges: Vec<Edge> = kept(w)
            .map(|e| (self.edges[e].0, self.edges[e].1, w[e]))
            .collect();
        Spectrum::of(self.n, &edges)
    }

    /// The gradient at `w`, with the spectrum it came from.
    fn gradient(&self, w: &[f64]) -> (Gradient, Spectrum) {
        let spectrum = self.spectrum(w);
        (Gradient::new(&self.full, &spectrum), spectrum)
    }

    /// `w` with every weight scaled by `(n − 1) / Σ w̃ R` where that lowers
    /// Φ, and its spectrum (a scaled spectrum is the same eigenvectors, the
    /// eigenvalues scaled: no decomposition more).
    fn rescaled(&self, mut w: Vec<f64>) -> (Vec<f64>, Spectrum) {
        let spectrum = self.spectrum(&w);
        let y = self.full.weighted_vectors(|l| l.sqrt().recip());
        let total: f64 = kept(&w)
            .map(|e| w[e] * (y.row(self.edges[e].0) - y.row(self.edges[e].1)).norm_squared())
            .sum();
        let scale = (self.n - 1) as f64 / total;
        if scale.is_finite() && scale > 0.0 {
            let scaled = spectrum.scaled(scale);
            if phi(&self.full, &scaled) < phi(&self.full, &spectrum) {
                w.iter_mut().for_each(|x| *x *= scale);
                return (w, scaled);
            }
        }
        (w, spectrum)
    }

    /// One swap of a kept edge for one left out (taking the removed one's
    /// scale, `w̃/w`), the best of a few checked exactly that lowers Φ and
    /// keeps the graph connected, with its spectrum; `None` when none does.
    fn swap(&self, w: &[f64], g: &Gradient) -> Option<(Vec<f64>, Spectrum)> {
        // First order: removing e changes Φ by −∂Φ/∂w̃ₑ · w̃ₑ; adding k at
        // weight x by ∂Φ/∂w̃ₖ · x.
        let mut removals: Vec<(f64, usize)> =
            kept(w).map(|e| (-g.at(&self.edges[e]) * w[e], e)).collect();
        removals.sort_by(|a, b| a.0.total_cmp(&b.0));
        removals.truncate(SWAP_CANDIDATES);
        let mut additions = addition_gains(self.edges, w, g);
        additions.truncate(SWAP_CANDIDATES);
        let scale = |e: usize| w[e] / self.edges[e].2;
        let mut pairs: Vec<(f64, usize, usize)> = removals
            .iter()
            .flat_map(|&(dr, e)| {
                additions
                    .iter()
                    .map(move |&(da, k)| (dr + da * scale(e), e, k))
            })
            .collect();
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut best: Option<(f64, Vec<f64>, Spectrum)> = None;
        let mut checked = 0;
        for (_, e, k) in pairs {
            if checked == self.args.exact_checks {
                break;
            }
            let mut trial = w.to_vec();
            trial[k] = self.edges[k].2 * scale(e);
            trial[e] = 0.0;
            if !is_connected(
                self.n,
                kept(&trial).map(|e| (self.edges[e].0, self.edges[e].1)),
            ) {
                continue;
            }
            checked += 1;
            let spectrum = self.spectrum(&trial);
            let p = phi(&self.full, &spectrum);
            if p < g.error() && best.as_ref().is_none_or(|(b, ..)| p < *b) {
                best = Some((p, trial, spectrum));
            }
        }
        best.map(|(_, w, spectrum)| (w, spectrum))
    }
}

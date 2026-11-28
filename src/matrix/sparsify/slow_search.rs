//! DSE on a large connected piece, by its slowest modes.
//!
//! Φ is the trajectory error summed over an orthonormal basis of starting
//! states. Keeping only the full graph's `k` slowest eigenvectors `vᵢ` as
//! starting states — the ones the long-run diffusion is made of — gives
//!
//! ```text
//! Φ_k = Σᵢ≤ₖ ∫ ‖e^{−L̃t} vᵢ − e^{−λᵢt} vᵢ‖² dt
//!     = Σᵢ ½ vᵢᵀ yᵢ + 1/(2λᵢ) − 2 vᵢᵀ zᵢ,   yᵢ = L̃⁺ vᵢ,  zᵢ = (L̃ + λᵢ)⁻¹ vᵢ,
//! ∂Φ_k/∂w̃_ab = Σᵢ 2 (z_ia − z_ib)² − ½ (y_ia − y_ib)²,
//! ```
//!
//! which is Φ itself when `k = n − 1`. It needs no decomposition of the
//! sparse graph, only `2k` sparse solves per step (warm-started from the
//! last), and the full graph's `k` slowest modes once.
//!
//! The search, every step on Φ_k's exact gradient:
//!
//! 1. the maximum spanning tree, and past it a `seed_fraction` of the
//!    budget by slow-mode resistance `w Σᵢ (vᵢ(a) − vᵢ(b))² / λᵢ` (no solve:
//!    a bare tree would take CG on the order of `n` iterations);
//! 2. the rest added in batches by the gradient, then the weights scaled to
//!    the full graph's total (`match_total_weight`);
//! 3. `exchange_rounds` batched exchanges: the kept edges whose removal
//!    costs least for the left-out edges whose addition gains most, taken
//!    when Φ_k falls on converged solves;
//! 4. the kept weights fitted by Adam on their logs.
//!
//! The adds and the fit are [`super::common`]'s, shared with the exact
//! search; the solves are [`super::operators`]'.

use super::common::{
    add_in_batches, addition_gains, as_written, fit_log_weights, gap, kept, spanning_tree,
    ErrorGradient, PieceResult,
};
use super::operators::{slow_modes, solve_shifted, Block, SparseLaplacian};
use super::spectral::{Edge, Spectrum};
use super::SlowModeArgs;
use anyhow::Result;

/// The two families of solves, `Y = L̃⁺ V` and `Z` (column `i` `(L̃ + λᵢ)⁻¹
/// vᵢ`), node-major; kept to warm-start the next step's.
#[derive(Clone)]
pub(super) struct Solves {
    y: Block,
    z: Block,
}

/// Φ_k and its gradient at one sparse graph.
pub(super) struct SlowGradient {
    pub phi: f64,
    /// Whether the solves it rests on converged.
    pub converged: bool,
    solves: Solves,
}

impl ErrorGradient for SlowGradient {
    fn error(&self) -> f64 {
        self.phi
    }

    fn at(&self, edge: &Edge) -> f64 {
        let Solves { y, z } = &self.solves;
        let (a, b) = (edge.0, edge.1);
        2.0 * gap(z.row(a), z.row(b)) - 0.5 * gap(y.row(a), y.row(b))
    }
}

/// One connected piece, its slowest modes, and the search.
pub(super) struct SlowPiece<'a> {
    n: usize,
    edges: &'a [Edge],
    modes: Spectrum,
    /// The modes' vectors, node-major: the solves' right-hand sides.
    rhs: Block,
    /// The spanning tree's edges, never exchanged out.
    tree: Vec<bool>,
    modes_converged: bool,
    args: &'a SlowModeArgs,
}

impl<'a> SlowPiece<'a> {
    /// The connected `n`-node graph `edges`, with its `min(k, n − 1)`
    /// slowest modes.
    pub fn new(n: usize, edges: &'a [Edge], args: &'a SlowModeArgs) -> Result<Self> {
        let k = args.slow_modes.min(n - 1);
        let (modes, modes_converged) = slow_modes(&SparseLaplacian::new(n, edges), k, &args.eigen)?;
        Ok(Self {
            n,
            edges,
            rhs: Block::from_columns(&modes.vectors),
            modes,
            tree: spanning_tree(n, edges).iter().map(|&w| w > 0.0).collect(),
            modes_converged,
            args,
        })
    }

    /// Φ_k and its gradient at the sparse graph `w`, the solves started from
    /// `warm`.
    pub fn gradient(&self, w: &[f64], warm: Option<Solves>) -> SlowGradient {
        let edges: Vec<Edge> = kept(w)
            .map(|e| (self.edges[e].0, self.edges[e].1, w[e]))
            .collect();
        let laplacian = SparseLaplacian::new(self.n, &edges);
        let k = self.modes.values.len();
        let warm = warm.unwrap_or_else(|| Solves {
            y: Block::zeros(self.n, k),
            z: Block::zeros(self.n, k),
        });
        let (y, y_done) = solve_shifted(&laplacian, &vec![0.0; k], &self.rhs, warm.y, self.args.cg);
        let shifts: Vec<f64> = self.modes.values.iter().copied().collect();
        let (z, z_done) = solve_shifted(&laplacian, &shifts, &self.rhs, warm.z, self.args.cg);
        // Σᵢ ½ vᵢᵀyᵢ − 2 vᵢᵀzᵢ + 1/(2λᵢ).
        let cross: f64 = (0..self.n)
            .map(|i| {
                self.rhs
                    .row(i)
                    .iter()
                    .zip(y.row(i).iter().zip(z.row(i)))
                    .map(|(v, (a, b))| v * (0.5 * a - 2.0 * b))
                    .sum::<f64>()
            })
            .sum();
        let own: f64 = shifts.iter().map(|l| 0.5 / l).sum();
        SlowGradient {
            phi: cross + own,
            converged: y_done && z_done,
            solves: Solves { y, z },
        }
    }

    /// The sparse graph of `keep` edges, each kept weight as it will be
    /// written (f32), Φ_k of those, and whether the slow modes and the
    /// solves of that last evaluation converged.
    pub fn sparsify(&self, keep: usize) -> PieceResult {
        let tree = self.n - 1;
        let seeded = tree + ((keep - tree) as f64 * self.args.seed_fraction).round() as usize;
        let mut w = self.start(seeded);
        let mut warm = None;
        add_in_batches(self.edges, &mut w, keep, self.args.add_rounds, |w| {
            let g = self.gradient(w, warm.take());
            warm = Some(g.solves.clone());
            g
        });
        if self.args.match_total_weight {
            let full: f64 = self.edges.iter().map(|e| e.2).sum();
            let sparse: f64 = w.iter().sum();
            w.iter_mut().for_each(|x| *x *= full / sparse);
        }
        let mut g = self.gradient(&w, warm);
        for _ in 0..self.args.exchange_rounds {
            let Some((next, next_g)) = self.exchange(&w, &g) else {
                break;
            };
            (w, g) = (next, next_g);
        }
        let start = g.solves.clone();
        let (mut w, _, solves) = fit_log_weights(
            self.edges,
            w,
            (g, start),
            self.args.fit_steps,
            self.args.fit_rate,
            |w, solves| {
                let g = self.gradient(w, Some(solves));
                let solves = g.solves.clone();
                (g, solves)
            },
        );
        as_written(&mut w);
        let last = self.gradient(&w, Some(solves));
        let converged = self.modes_converged && last.converged;
        if !converged {
            log::warn!(
                "DSE: the slow modes or the sparse solves did not converge (tol {}, {} iterations)",
                self.args.cg.tol,
                self.args.cg.max_iters
            );
        }
        PieceResult {
            weights: w,
            error: last.phi,
            converged,
        }
    }

    /// The maximum spanning tree, and past it the edges of largest
    /// slow-mode resistance, to `seeded`, at their full weights.
    fn start(&self, seeded: usize) -> Vec<f64> {
        let mut w = spanning_tree(self.n, self.edges);
        let y = Block::from_columns(&self.modes.weighted_vectors(|l| l.sqrt().recip()));
        let mut score: Vec<(f64, usize)> = (0..w.len())
            .filter(|&e| w[e] == 0.0)
            .map(|e| {
                let (a, b, weight) = self.edges[e];
                (-weight * gap(y.row(a), y.row(b)), e)
            })
            .collect();
        score.sort_by(|p, q| p.0.total_cmp(&q.0));
        for &(_, e) in score.iter().take(seeded + 1 - self.n) {
            w[e] = self.edges[e].2;
        }
        w
    }

    /// Exchange a batch of kept edges (never the spanning tree's, so the
    /// graph stays connected) for left-out ones, the removals that cost
    /// least for the additions that gain most, each added at its full
    /// weight scaled as the removed one was; `None` unless Φ_k falls on
    /// converged solves.
    fn exchange(&self, w: &[f64], g: &SlowGradient) -> Option<(Vec<f64>, SlowGradient)> {
        let batch = ((kept(w).count() as f64 * self.args.exchange_fraction).ceil() as usize).max(1);
        let mut removals: Vec<(f64, usize)> = kept(w)
            .filter(|&e| !self.tree[e])
            .map(|e| (-g.at(&self.edges[e]) * w[e], e))
            .collect();
        removals.sort_by(|p, q| p.0.total_cmp(&q.0));
        let additions = addition_gains(self.edges, w, g);
        let pairs: Vec<(usize, usize)> = removals
            .iter()
            .zip(&additions)
            .take(batch)
            .take_while(|(r, a)| r.0 + a.0 < 0.0)
            .map(|(r, a)| (r.1, a.1))
            .collect();
        if pairs.is_empty() {
            return None;
        }
        let mut trial = w.to_vec();
        for &(e, k) in &pairs {
            trial[k] = self.edges[k].2 * w[e] / self.edges[e].2;
            trial[e] = 0.0;
        }
        let next = self.gradient(&trial, Some(g.solves.clone()));
        (next.converged && next.phi < g.phi).then_some((trial, next))
    }
}

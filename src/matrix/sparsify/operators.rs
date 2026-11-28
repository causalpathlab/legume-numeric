//! Sparse Laplacian products and solves for DSE on large graphs: `L · X`
//! as `D X − A X` over compressed neighbour lists, the full graph's slowest
//! modes as the top of `cI − L` ([`top_eigen_op`]), and `(L + σⱼ I) xⱼ = bⱼ`
//! for a block of right-hand sides, each with its own shift, by Jacobi-
//! preconditioned conjugate gradients.
//!
//! A block is node-major ([`Block`]): a node's values for every column sit
//! together, so a product reads each neighbour's row once and a CG step is
//! a few parallel passes over the nodes.

use super::spectral::{Edge, Spectrum};
use crate::matrix::dmatrix_top_eigen::{top_eigen_op, SymOp};
use crate::matrix::traits::TopEigenArgs;
use anyhow::{ensure, Result};
use nalgebra::{DMatrix, DVector};
use rayon::prelude::*;

/// Nodes a task takes at least.
const MIN_NODES_PER_TASK: usize = 256;

/// `n` rows (nodes) of `m` values, node-major.
#[derive(Clone)]
pub(super) struct Block {
    pub data: Vec<f64>,
    pub m: usize,
}

impl Block {
    pub fn zeros(n: usize, m: usize) -> Self {
        Self {
            data: vec![0.0; n * m],
            m,
        }
    }

    /// Node `i`'s values.
    pub fn row(&self, i: usize) -> &[f64] {
        &self.data[i * self.m..(i + 1) * self.m]
    }

    /// The columns of `x` (`n × m`, column-major) as a node-major block.
    pub fn from_columns(x: &DMatrix<f64>) -> Self {
        Self {
            data: x.transpose().as_slice().to_vec(),
            m: x.ncols(),
        }
    }
}

/// A graph's Laplacian `D − A` by neighbour lists, built from its edges by a
/// counting pass, no sort.
pub(super) struct SparseLaplacian {
    offsets: Vec<usize>,
    neighbours: Vec<(usize, f64)>,
    degree: Vec<f64>,
}

impl SparseLaplacian {
    pub fn new(n: usize, edges: &[Edge]) -> Self {
        let mut offsets = vec![0usize; n + 1];
        for &(a, b, _) in edges {
            offsets[a + 1] += 1;
            offsets[b + 1] += 1;
        }
        for i in 0..n {
            offsets[i + 1] += offsets[i];
        }
        let mut fill = offsets.clone();
        let mut neighbours = vec![(0, 0.0); offsets[n]];
        let mut degree = vec![0.0; n];
        for &(a, b, w) in edges {
            neighbours[fill[a]] = (b, w);
            fill[a] += 1;
            neighbours[fill[b]] = (a, w);
            fill[b] += 1;
            degree[a] += w;
            degree[b] += w;
        }
        Self {
            offsets,
            neighbours,
            degree,
        }
    }

    pub fn n(&self) -> usize {
        self.degree.len()
    }

    fn neighbours(&self, i: usize) -> &[(usize, f64)] {
        &self.neighbours[self.offsets[i]..self.offsets[i + 1]]
    }

    /// `(L + diag(σ)) X` into `out`, node by node in parallel.
    fn times_into(&self, shifts: &[f64], x: &Block, out: &mut Block) {
        out.data
            .par_chunks_mut(x.m)
            .with_min_len(MIN_NODES_PER_TASK)
            .enumerate()
            .for_each(|(i, row)| {
                for ((o, v), s) in row.iter_mut().zip(x.row(i)).zip(shifts) {
                    *o = (self.degree[i] + s) * v;
                }
                for &(k, w) in self.neighbours(i) {
                    for (o, v) in row.iter_mut().zip(x.row(k)) {
                        *o -= w * v;
                    }
                }
            });
    }
}

/// `cI − L`, whose top eigenpairs are `L`'s slowest, `c` above `L`'s
/// largest eigenvalue (twice the largest degree, by Gershgorin).
struct Shifted<'a> {
    laplacian: &'a SparseLaplacian,
    c: f64,
}

impl SymOp<f64> for Shifted<'_> {
    fn dim(&self) -> usize {
        self.laplacian.n()
    }

    fn apply(&self, x: &DMatrix<f64>) -> Result<DMatrix<f64>> {
        let mut out = Block::zeros(self.dim(), x.ncols());
        self.laplacian
            .times_into(&vec![-self.c; x.ncols()], &Block::from_columns(x), &mut out);
        // That is (L − cI) X; negated.
        Ok(-DMatrix::from_row_slice(self.dim(), x.ncols(), &out.data))
    }

    fn dense(&self) -> Result<DMatrix<f64>> {
        self.apply(&DMatrix::identity(self.dim(), self.dim()))
    }
}

/// The `k` slowest nonzero modes of a connected graph's Laplacian, found by
/// `eigen`, and whether that solve converged (not a refusal when not: the
/// block is still near the slow subspace). A mode found at zero, which a
/// graph nearly in two pieces can give within the solver's tolerance, is
/// refused: Φ_k weighs it by 1/λ.
pub(super) fn slow_modes(
    laplacian: &SparseLaplacian,
    k: usize,
    eigen: &TopEigenArgs,
) -> Result<(Spectrum, bool)> {
    let c = 2.0 * laplacian.degree.iter().copied().fold(0.0, f64::max);
    let top = top_eigen_op(&Shifted { laplacian, c }, k + 1, eigen, None)?;
    // The first is the zero mode, the constant vector.
    let values = DVector::from_iterator(k, (1..=k).map(|i| c - top.values[i]));
    let floor = eigen.tol * c;
    ensure!(
        values.iter().all(|&l| l > floor),
        "a slow Laplacian mode came out at {:.3e}, within the solver's tolerance {floor:.3e} of \\
         zero: the piece is nearly in two",
        values.min()
    );
    let spectrum = Spectrum {
        values,
        vectors: top.vectors.columns(1, k).into_owned(),
    };
    Ok((spectrum, top.converged))
}

/// How [`solve_shifted`] stops.
#[derive(Clone, Copy, Debug)]
pub struct CgArgs {
    /// A column stops once its residual is below `tol` times its
    /// right-hand side's norm.
    pub tol: f64,
    /// Iterations at most; a column still above `tol` then is unconverged.
    pub max_iters: usize,
}

/// Per-column sums over all nodes of `f(node)`'s `m` values, in parallel.
fn column_sums(n: usize, m: usize, f: impl Fn(usize, &mut [f64]) + Sync) -> Vec<f64> {
    (0..n)
        .into_par_iter()
        .with_min_len(MIN_NODES_PER_TASK)
        .fold(
            || vec![0.0; m],
            |mut acc, i| {
                f(i, &mut acc);
                acc
            },
        )
        .reduce(
            || vec![0.0; m],
            |mut a, b| {
                a.iter_mut().zip(b).for_each(|(x, y)| *x += y);
                a
            },
        )
}

/// `(L + σⱼ I) xⱼ = bⱼ` for every column `j`, from `x`, by conjugate
/// gradients preconditioned by the diagonal; a column stops once its
/// residual is below `cg.tol` of its right-hand side, or if it breaks down.
/// With every shift 0 the columns are solved on the space orthogonal to the
/// constant vector (the pseudo-inverse, for a connected graph and right-
/// hand sides of zero sum): the preconditioned residual is kept centred.
/// Returns the solution and whether every column met `tol`.
pub(super) fn solve_shifted(
    laplacian: &SparseLaplacian,
    shifts: &[f64],
    b: &Block,
    mut x: Block,
    cg: CgArgs,
) -> (Block, bool) {
    let (n, m) = (laplacian.n(), b.m);
    let centred = shifts.iter().all(|&s| s == 0.0);
    let inv_diag: Vec<f64> = (0..n)
        .flat_map(|i| {
            shifts
                .iter()
                .map(move |s| (laplacian.degree[i] + s).max(f64::EPSILON).recip())
        })
        .collect();
    let mut r = Block::zeros(n, m);
    laplacian.times_into(shifts, &x, &mut r);
    r.data
        .par_iter_mut()
        .zip(&b.data)
        .for_each(|(r, b)| *r = b - *r);
    let squares = |v: &Block| {
        column_sums(n, m, |i, acc| {
            acc.iter_mut().zip(v.row(i)).for_each(|(a, x)| *a += x * x);
        })
    };
    let goal: Vec<f64> = squares(b).into_iter().map(|s| cg.tol * s.sqrt()).collect();
    // z = D⁻¹ r, centred where the columns are pseudo-inverse ones; returns rᵀz.
    let precondition = |r: &Block, z: &mut Block| -> Vec<f64> {
        z.data
            .par_iter_mut()
            .zip(&r.data)
            .zip(&inv_diag)
            .for_each(|((z, r), d)| *z = r * d);
        if centred {
            let mean: Vec<f64> = column_sums(n, m, |i, acc| {
                acc.iter_mut().zip(z.row(i)).for_each(|(a, v)| *a += v);
            })
            .into_iter()
            .map(|s| s / n as f64)
            .collect();
            z.data
                .par_chunks_mut(m)
                .for_each(|row| row.iter_mut().zip(&mean).for_each(|(v, mu)| *v -= mu));
        }
        column_sums(n, m, |i, acc| {
            for ((a, r), z) in acc.iter_mut().zip(r.row(i)).zip(z.row(i)) {
                *a += r * z;
            }
        })
    };
    let mut z = Block::zeros(n, m);
    let mut rz = precondition(&r, &mut z);
    let mut p = z.clone();
    let mut ap = Block::zeros(n, m);
    let mut active: Vec<bool> = squares(&r)
        .iter()
        .zip(&goal)
        .map(|(s, g)| s.sqrt() > *g)
        .collect();
    for _ in 0..cg.max_iters {
        if !active.contains(&true) {
            break;
        }
        laplacian.times_into(shifts, &p, &mut ap);
        let pap = column_sums(n, m, |i, acc| {
            for ((a, p), q) in acc.iter_mut().zip(p.row(i)).zip(ap.row(i)) {
                *a += p * q;
            }
        });
        // A converged or broken-down column takes no further step.
        let alpha: Vec<f64> = (0..m)
            .map(|j| {
                if active[j] && pap[j] > 0.0 && rz[j] != 0.0 {
                    rz[j] / pap[j]
                } else {
                    active[j] = false;
                    0.0
                }
            })
            .collect();
        x.data
            .par_chunks_mut(m)
            .zip(r.data.par_chunks_mut(m))
            .enumerate()
            .with_min_len(MIN_NODES_PER_TASK)
            .for_each(|(i, (xr, rr))| {
                for j in 0..m {
                    xr[j] += alpha[j] * p.data[i * m + j];
                    rr[j] -= alpha[j] * ap.data[i * m + j];
                }
            });
        let next = precondition(&r, &mut z);
        let beta: Vec<f64> = (0..m)
            .map(|j| if active[j] { next[j] / rz[j] } else { 0.0 })
            .collect();
        rz = next;
        for (j, s) in squares(&r).iter().enumerate() {
            if s.sqrt() <= goal[j] {
                active[j] = false;
            }
        }
        p.data
            .par_chunks_mut(m)
            .zip(z.data.par_chunks(m))
            .with_min_len(MIN_NODES_PER_TASK)
            .for_each(|(pr, zr)| {
                for j in 0..m {
                    if active[j] {
                        pr[j] = zr[j] + beta[j] * pr[j];
                    }
                }
            });
    }
    let converged = squares(&r).iter().zip(&goal).all(|(s, g)| s.sqrt() <= *g);
    (x, converged)
}

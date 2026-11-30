//! Numeric / ML foundation for the legume ecosystem.
//!
//! Modules:
//! - [`fast_math`]: fast, approximate `f32` `ln` and `ln Γ`, and `ln Γ` increments
//! - [`leiden`] — vendored CWTS/10x Leiden port (see `NOTICE`)
//! - [`matrix`] — matrix IO, KNN, layout, stats (ex `matrix-util`)
//! - `param` — parametric helpers (ex `matrix-param`)
//! - `candle` — candle training helpers (ex `candle-util`; feature `candle`)
//! - `mcmc` — MCMC engine: elliptical slice sampler, chain runner, diagnostics (feature `mcmc`)
//! - `count_quantile` — exact quantiles (inverse CDFs) of Poisson, negative binomial and
//!   Poisson-mixture counts, scalar and element-wise over matrices (feature `count_quantile`)
//! - `continuous_distribution` — the standard normal and Student t (any real degrees of
//!   freedom): CDF, survival, density, quantile and two-sided p and critical value from one
//!   tail function (feature `continuous_distribution`)
//!
//! Features: `matrix` and `param` work on nalgebra `DMatrix` alone.
//! `tensor` (default) adds candle `Tensor` support to the matrix code:
//! conversions, tensor IO, sampling and fused ops. `ndarray` (default) adds
//! ndarray `Array2` support: IO, sampling, `ndarray_stat`, `ndarray_gamma`
//! and kNN from ndarray views. `candle` builds on `tensor`. `metal` and
//! `cuda` also run matrix code on the GPU (`Umap::fit_on`). A crate
//! that only needs `DMatrix` sets `default-features = false` with `matrix`
//! (or `param`) and links neither candle nor ndarray; with no features the
//! crate is `leiden` and `fast_math` alone.

pub mod fast_math;
pub mod leiden;

/// candle-core, for crates that use `Tensor` through the `tensor` feature
/// without a direct dependency on candle.
#[cfg(feature = "tensor")]
pub use candle_core;

#[cfg(feature = "matrix")]
pub mod matrix;

#[cfg(feature = "param")]
pub mod param;

/// Regularized incomplete gamma and beta functions and the masses they rest
/// on, shared by the count and continuous distributions.
#[cfg(any(feature = "count_quantile", feature = "continuous_distribution"))]
pub(crate) mod special_functions;

#[cfg(feature = "count_quantile")]
pub mod count_quantile;

#[cfg(feature = "continuous_distribution")]
pub mod continuous_distribution;

#[cfg(feature = "candle")]
pub mod candle;

#[cfg(feature = "mcmc")]
pub mod mcmc;

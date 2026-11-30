//! Element-wise exact count quantiles over matrices: nalgebra `DMatrix`,
//! ndarray `Array2` (feature `ndarray`) and candle `Tensor` (feature `tensor`).
//! Each entry `x[i, j]` is the least count with `F_{ij}(x) ≥ u[i, j]`, the entries in parallel;
//! see [`super`] for the search.
//!
//! The search runs once, on an `f64` `DMatrix`: each backend only converts to and from it.
//! A `Tensor` is moved to the CPU first,
//! computed there and returned on its own device and in its own dtype.
//! Counts come back in the matrix's own float type, any of `f16`,
//! `f32` or `f64` (`DMatrix` and `Array2` take any `num_traits::Float`; a `Tensor`, any float
//! dtype): the search is exact in `f64`,
//! and the stored count as exact as the type holds (`f32` to `2^24`, `f16` to `2^11` and `bf16` to
//! `2^8`, beyond which they round; `f16` turns counts above 65504 into infinity).

use super::{
    DiscreteCountDistribution, InvalidCountDistributionParameter, NegativeBinomialDistribution,
    PoissonDistribution,
};
use anyhow::{ensure, Result};
use nalgebra::DMatrix;
use rayon::prelude::*;

/// Exact count quantiles, entry by entry, of a matrix of quantiles `u`.
pub trait ElementwiseExactCountQuantileOps: Sized {
    /// This matrix's entries as an `f64` `DMatrix` of the same shape.
    fn to_f64_dmatrix_for_count_quantiles(&self) -> Result<DMatrix<f64>>;

    /// Counts in an `f64` `DMatrix` as a matrix like `like` (its type, and for a `Tensor` its
    /// device and dtype).
    fn from_f64_dmatrix_of_count_quantiles(counts: DMatrix<f64>, like: &Self) -> Result<Self>;

    /// `x[i, j]`: the quantile at `quantiles[i, j]` of the distribution `distribution_at(i, j)`,
    /// any [`DiscreteCountDistribution`].
    fn elementwise_exact_quantile_of_distribution<D, F>(
        quantiles: &Self,
        distribution_at: F,
    ) -> Result<Self>
    where
        D: DiscreteCountDistribution,
        F: Fn(usize, usize) -> D + Sync,
    {
        let u = quantiles.to_f64_dmatrix_for_count_quantiles()?;
        let counts = exact_quantiles_of_f64_dmatrix(&u, |i, j| Ok(distribution_at(i, j)))?;
        Self::from_f64_dmatrix_of_count_quantiles(counts, quantiles)
    }

    /// `x[i, j]`: the Poisson quantile at `quantiles[i, j]` of rate `rates[i, j]`.
    /// The two matrices have one shape;
    /// an error names an entry `(i, j)` whose rate is outside [`PoissonDistribution::new`]'s
    /// domain.
    fn elementwise_poisson_exact_quantile(quantiles: &Self, rates: &Self) -> Result<Self> {
        let u = quantiles.to_f64_dmatrix_for_count_quantiles()?;
        let rates = rates.to_f64_dmatrix_for_count_quantiles()?;
        ensure!(
            u.shape() == rates.shape(),
            "quantiles and rates differ in shape"
        );
        let counts =
            exact_quantiles_of_f64_dmatrix(&u, |i, j| PoissonDistribution::new(rates[(i, j)]))?;
        Self::from_f64_dmatrix_of_count_quantiles(counts, quantiles)
    }

    /// `x[i, j]`:
    /// the negative binomial quantile at `quantiles[i, j]` of mean `means[i, j]` and size `size`
    /// (variance `μ + μ²/size`); an error names an entry `(i, j)` whose mean, with the size,
    /// is outside [`NegativeBinomialDistribution::new`]'s domain. For a size per entry,
    /// use [`Self::elementwise_exact_quantile_of_distribution`].
    fn elementwise_negative_binomial_exact_quantile(
        quantiles: &Self,
        means: &Self,
        size: f64,
    ) -> Result<Self> {
        let u = quantiles.to_f64_dmatrix_for_count_quantiles()?;
        let means = means.to_f64_dmatrix_for_count_quantiles()?;
        ensure!(
            u.shape() == means.shape(),
            "quantiles and means differ in shape"
        );
        let counts = exact_quantiles_of_f64_dmatrix(&u, |i, j| {
            NegativeBinomialDistribution::new(means[(i, j)], size)
        })?;
        Self::from_f64_dmatrix_of_count_quantiles(counts, quantiles)
    }
}

/// The exact quantile at each `u[i, j]` of `distribution_at(i, j)`,
/// the entries in parallel (column-major, as `DMatrix` stores them);
/// an invalid distribution's error, with its `(i, j)`. With several,
/// which one is reported depends on the threads' order.
fn exact_quantiles_of_f64_dmatrix<D, F>(
    u: &DMatrix<f64>,
    distribution_at: F,
) -> Result<DMatrix<f64>>
where
    D: DiscreteCountDistribution,
    F: Fn(usize, usize) -> std::result::Result<D, InvalidCountDistributionParameter> + Sync,
{
    let (nrow, ncol) = u.shape();
    let counts: Vec<f64> = u
        .as_slice()
        .par_iter()
        .enumerate()
        .map(|(k, &u)| {
            let (i, j) = (k % nrow, k / nrow);
            let d = distribution_at(i, j).map_err(|e| {
                InvalidCountDistributionParameter(format!("entry ({i}, {j}): {}", e.0))
            })?;
            Ok(d.exact_quantile(u) as f64)
        })
        .collect::<std::result::Result<_, InvalidCountDistributionParameter>>()?;
    Ok(DMatrix::from_vec(nrow, ncol, counts))
}

impl<T> ElementwiseExactCountQuantileOps for DMatrix<T>
where
    T: nalgebra::Scalar + num_traits::Float,
{
    fn to_f64_dmatrix_for_count_quantiles(&self) -> Result<DMatrix<f64>> {
        Ok(self.map(|x| x.to_f64().unwrap_or(f64::NAN)))
    }

    fn from_f64_dmatrix_of_count_quantiles(counts: DMatrix<f64>, _like: &Self) -> Result<Self> {
        Ok(counts.map(|x| <T as num_traits::NumCast>::from(x).unwrap()))
    }
}

#[cfg(feature = "ndarray")]
impl<T> ElementwiseExactCountQuantileOps for ndarray::Array2<T>
where
    T: num_traits::Float,
{
    fn to_f64_dmatrix_for_count_quantiles(&self) -> Result<DMatrix<f64>> {
        let (nrow, ncol) = self.dim();
        Ok(DMatrix::from_fn(nrow, ncol, |i, j| {
            self[(i, j)].to_f64().unwrap_or(f64::NAN)
        }))
    }

    fn from_f64_dmatrix_of_count_quantiles(counts: DMatrix<f64>, _like: &Self) -> Result<Self> {
        Ok(ndarray::Array2::from_shape_fn(counts.shape(), |(i, j)| {
            <T as num_traits::NumCast>::from(counts[(i, j)]).unwrap()
        }))
    }
}

#[cfg(feature = "tensor")]
impl ElementwiseExactCountQuantileOps for candle_core::Tensor {
    fn to_f64_dmatrix_for_count_quantiles(&self) -> Result<DMatrix<f64>> {
        use crate::matrix::traits::ConvertMatOps;
        // to the CPU before any cast: Metal has no f64
        let on_cpu = self.to_device(&candle_core::Device::Cpu)?;
        DMatrix::<f64>::from_tensor(&on_cpu.to_dtype(candle_core::DType::F64)?)
    }

    fn from_f64_dmatrix_of_count_quantiles(counts: DMatrix<f64>, like: &Self) -> Result<Self> {
        use crate::matrix::traits::ConvertMatOps;
        let on_cpu = counts.to_tensor(&candle_core::Device::Cpu)?;
        // contiguous: `to_tensor` builds a transposed view,
        // which an f64 tensor on the CPU would otherwise keep
        Ok(on_cpu
            .to_dtype(like.dtype())?
            .to_device(like.device())?
            .contiguous()?)
    }
}

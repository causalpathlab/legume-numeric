//! Exact quantiles (inverse CDFs) of count distributions: the least `x` with `F(x) ≥ u`,
//! for simulators that draw a count at a given quantile (a copula's, or common random numbers),
//! where a sampler drawing its own uniforms would not do.
//!
//! The search follows Giles (2016),
//! *Algorithm 955: approximation of the inverse Poisson cumulative distribution function*:
//! an approximate quantile (Cornish–Fisher, from the distribution's first three cumulants) as the
//! start, then the exact CDF to settle it: two CDF values when the start is right,
//! and where it is off, a bracket galloping out from it and a bisection inside,
//! so the cost grows with the logarithm of the start's error, never with the count.
//! Each CDF is a regularized incomplete gamma or beta,
//! both tails computed directly (*Numerical Recipes*, 3rd ed., §6.2 and §6.4, with Loader's
//! saddle-point forms for every front), bounded in cost at any parameter.
//! A walk up from 0 instead costs a step per count, and gathers rounding as it goes.
//!
//! Distributions,
//! each built by a constructor that rejects parameters outside its domain (NaN, negative, infinite
//! where it may not be, or quantiles past 2^53): [`PoissonDistribution`],
//! [`NegativeBinomialDistribution`] and [`PoissonMixtureDistribution`],
//! also with its rates scaled ([`PoissonMixtureDistribution::with_rates_scaled_by`]).
//!
//! Element-wise over matrices: [`ops::ElementwiseExactCountQuantileOps`],
//! for `DMatrix` (feature `matrix`),
//! ndarray `Array2` (feature `ndarray`) and candle `Tensor` (feature `tensor`).

#[cfg(feature = "matrix")]
pub mod ops;

#[cfg(test)]
mod tests;

use crate::special_functions::{
    binomial_mass, poisson_mass, regularized_incomplete_beta_tails,
    regularized_incomplete_gamma_tails,
};
use special::{Error, Gamma};

/// The smallest quantile searched for: a smaller positive `u` is taken as this one.
/// The CDFs are accurate to about `1e-14` in absolute terms,
/// so a quantile is the exact one but where `u` falls within that of a CDF step.
pub const MIN_QUANTILE: f64 = 1e-12;

/// The largest quantile searched for: a larger `u` is taken as this one.
pub const MAX_QUANTILE: f64 = 1.0 - 1e-12;

/// The largest mean a distribution may have: counts stay exact in `f64`.
pub const MAX_MEAN: f64 = (1u64 << 50) as f64;

/// A count no search goes past: `2^53`, the last integer exact in `f64`.
const MAX_COUNT: u64 = 1 << 53;

/// A Poisson or negative binomial of mean below this draws by summing its mass up from 0,
/// each by the ratio of the one before:
/// a few dozen multiplies where the search's two exact CDF values cost a few hundred nanoseconds,
/// and most simulated counts are small.
const WALK_FROM_ZERO_BELOW_MEAN: f64 = 30.0;

/// Counts walked at most before the walk hands over to the search.
const MAX_WALK_FROM_ZERO_STEPS: u64 = 1000;

/// A negative binomial whose size is this many times its mean (or more, at a mean below 1) is taken
/// as the Poisson: its extra variance is below `1e-10` of the Poisson's,
/// less than its CDFs resolve.
const NEGATIVE_BINOMIAL_AS_POISSON_SIZE_PER_MEAN: f64 = 1e10;

/// A parameter outside its distribution's domain, and why.
#[derive(Debug, Clone, PartialEq)]
pub struct InvalidCountDistributionParameter(pub String);

impl std::fmt::Display for InvalidCountDistributionParameter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "invalid count distribution parameter: {}", self.0)
    }
}

impl std::error::Error for InvalidCountDistributionParameter {}

fn check_mean(what: &str, mean: f64) -> Result<f64, InvalidCountDistributionParameter> {
    if mean.is_finite() && (0.0..=MAX_MEAN).contains(&mean) {
        Ok(mean)
    } else {
        Err(InvalidCountDistributionParameter(format!(
            "{what} {mean}: must be finite, at least 0 and at most 2^50"
        )))
    }
}

/// A distribution on the counts `0, 1, 2, …`.
///
/// An implementation outside this crate must give CDF values that are never NaN and reach
/// [`MAX_QUANTILE`] by `2^53`:
/// otherwise [`Self::exact_quantile`] panics rather than return a count that is not the quantile.
pub trait DiscreteCountDistribution {
    /// `P(X ≤ x)`.
    fn cumulative_probability(&self, x: u64) -> f64;

    /// `P(X > x)`. By default `1 − F(x)`;
    /// a distribution that can compute its upper tail directly should, for quantiles near 1.
    fn survival_probability(&self, x: u64) -> f64 {
        1.0 - self.cumulative_probability(x)
    }

    /// `P(X = x)`.
    fn probability_mass(&self, x: u64) -> f64;

    /// An approximate quantile at `u`: where the exact search starts.
    /// Any start gives the exact quantile; a close one saves CDF values. By default 0.
    fn approximate_quantile(&self, _u: f64) -> f64 {
        0.0
    }

    /// The least `x` with `F(x) ≥ u`. 0 for `u ≤ 0` or NaN;
    /// `u` clamped to [`MIN_QUANTILE`]`..=`[`MAX_QUANTILE`].
    fn exact_quantile(&self, u: f64) -> u64 {
        exact_quantile_search(self, u)
    }

    /// [`Self::exact_quantile`] at each of `us`, in parallel: many draws of one distribution.
    fn exact_quantiles(&self, us: &[f64]) -> Vec<u64>
    where
        Self: Sync,
    {
        use rayon::prelude::*;
        us.par_iter().map(|&u| self.exact_quantile(u)).collect()
    }
}

/// The least `x` with `F(x) ≥ u`, from `d`'s approximate quantile: see the module's notes.
fn exact_quantile_search<D: DiscreteCountDistribution + ?Sized>(d: &D, u: f64) -> u64 {
    if u.is_nan() || u <= 0.0 {
        return 0;
    }
    let u = u.clamp(MIN_QUANTILE, MAX_QUANTILE);
    let start = d.approximate_quantile(u);
    let x = if start.is_finite() && start > 0.0 {
        (start.round() as u64).min(MAX_COUNT)
    } else {
        0
    };
    // F(x) ≥ u, read on the tail that is small there
    let reaches = |x: u64| {
        if u <= 0.5 {
            d.cumulative_probability(x) >= u
        } else {
            d.survival_probability(x) <= 1.0 - u
        }
    };
    if reaches(x) {
        if x == 0 || !reaches(x - 1) {
            return x;
        }
        // down: gallop for a `lo` short of u, then bisect above it
        let (mut hi, mut step) = (x - 1, 1u64);
        loop {
            let lo = hi.saturating_sub(step);
            if !reaches(lo) {
                return bisect_exact_quantile(&reaches, lo + 1, hi);
            }
            if lo == 0 {
                return 0;
            }
            hi = lo;
            step = step.saturating_mul(2);
        }
    } else {
        // up: gallop for a `hi` reaching u, then bisect below it
        let (mut lo, mut step) = (x, 1u64);
        loop {
            let hi = lo.saturating_add(step).min(MAX_COUNT);
            if reaches(hi) {
                return bisect_exact_quantile(&reaches, lo + 1, hi);
            }
            // the crate's distributions refuse, when built,
            // any whose quantiles pass 2^53 (the Poisson and mixtures by their mean bound, the
            // negative binomial by its tail); only an outside implementation gets here
            assert!(
                hi < MAX_COUNT,
                "this distribution's CDF does not reach {u} by 2^53"
            );
            lo = hi;
            step = step.saturating_mul(2);
        }
    }
}

/// `u` as the search reads it: `None` for `u ≤ 0` or NaN (the quantile 0),
/// else clamped to [`MIN_QUANTILE`]`..=`[`MAX_QUANTILE`].
fn quantile_as_searched(u: f64) -> Option<f64> {
    (u > 0.0).then(|| u.clamp(MIN_QUANTILE, MAX_QUANTILE))
}

/// The least `x` with `F(x) ≥ u` by summing `P(0), P(1), …` up from `p0`,
/// each the one before times `ratio(x) = P(x + 1) / P(x)`;
/// `None` where `P(0)` underflows or the walk passes [`MAX_WALK_FROM_ZERO_STEPS`],
/// for the search to take over.
fn walk_from_zero(u: f64, p0: f64, ratio: impl Fn(u64) -> f64) -> Option<u64> {
    if p0 <= 0.0 {
        return None;
    }
    let (mut x, mut mass, mut cdf) = (0u64, p0, p0);
    while cdf < u {
        if x >= MAX_WALK_FROM_ZERO_STEPS {
            return None;
        }
        mass *= ratio(x);
        x += 1;
        cdf += mass;
    }
    Some(x)
}

/// The least `x` in `lo..=hi` that `reaches`, given that `hi` does.
fn bisect_exact_quantile(reaches: &impl Fn(u64) -> bool, mut lo: u64, mut hi: u64) -> u64 {
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if reaches(mid) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    lo
}

/// The standard normal quantile `Φ⁻¹(u)`.
fn standard_normal_quantile(u: f64) -> f64 {
    std::f64::consts::SQRT_2 * (2.0 * u - 1.0).inv_error()
}

/// Cornish–Fisher: the quantile at `u` of a distribution of mean `mean`,
/// variance `var` and skewness `skew`, as a continuous one.
/// The skewness term only within three standard deviations, where the expansion holds;
/// farther out the normal quantile alone.
fn cornish_fisher_quantile(u: f64, mean: f64, var: f64, skew: f64) -> f64 {
    let z = standard_normal_quantile(u);
    let skew_term = if z.abs() <= 3.0 {
        skew * (z * z - 1.0) / 6.0
    } else {
        0.0
    };
    (mean + var.sqrt() * (z + skew_term)).max(0.0)
}

/// Poisson of mean `rate`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PoissonDistribution {
    rate: f64,
}

impl PoissonDistribution {
    /// Poisson of mean `rate`: finite, at least 0 and at most [`MAX_MEAN`].
    pub fn new(rate: f64) -> Result<Self, InvalidCountDistributionParameter> {
        Ok(Self {
            rate: check_mean("Poisson rate", rate)?,
        })
    }

    pub fn rate(&self) -> f64 {
        self.rate
    }
}

impl DiscreteCountDistribution for PoissonDistribution {
    /// `Q(x + 1, λ)`, the regularized upper incomplete gamma.
    fn cumulative_probability(&self, x: u64) -> f64 {
        regularized_incomplete_gamma_tails(x as f64 + 1.0, self.rate).1
    }

    /// `P(x + 1, λ)`, the regularized lower incomplete gamma.
    fn survival_probability(&self, x: u64) -> f64 {
        regularized_incomplete_gamma_tails(x as f64 + 1.0, self.rate).0
    }

    /// Loader's saddle-point form, accurate at any rate.
    fn probability_mass(&self, x: u64) -> f64 {
        poisson_mass(x as f64, self.rate)
    }

    fn approximate_quantile(&self, u: f64) -> f64 {
        if self.rate <= 0.0 {
            return 0.0;
        }
        cornish_fisher_quantile(u, self.rate, self.rate, 1.0 / self.rate.sqrt())
    }

    /// Below a rate of [`WALK_FROM_ZERO_BELOW_MEAN`],
    /// the walk up from 0 (`P(x + 1) / P(x) = λ / (x + 1)`); above it,
    /// or where the walk hands over, the search.
    fn exact_quantile(&self, u: f64) -> u64 {
        let Some(u) = quantile_as_searched(u) else {
            return 0;
        };
        let rate = self.rate;
        if rate < WALK_FROM_ZERO_BELOW_MEAN {
            if let Some(x) = walk_from_zero(u, (-rate).exp(), |x| rate / (x + 1) as f64) {
                return x;
            }
        }
        exact_quantile_search(self, u)
    }
}

/// The Poisson quantile at `u` of mean `rate`.
pub fn poisson_exact_quantile(u: f64, rate: f64) -> Result<u64, InvalidCountDistributionParameter> {
    Ok(PoissonDistribution::new(rate)?.exact_quantile(u))
}

/// Negative binomial of mean `mean` and size `size` (`r`): variance `μ + μ²/r`. An infinite size,
/// or one past `1e10 · max(μ, 1)`, is the Poisson.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NegativeBinomialDistribution {
    mean: f64,
    size: f64,
}

impl NegativeBinomialDistribution {
    /// Mean finite, at least 0 and at most [`MAX_MEAN`];
    /// size above 0 (infinite allowed, the Poisson), not NaN;
    /// and quantiles up to [`MAX_QUANTILE`] within 2^53 (a small size at a large mean passes them).
    pub fn new(mean: f64, size: f64) -> Result<Self, InvalidCountDistributionParameter> {
        let mean = check_mean("negative binomial mean", mean)?;
        if size.is_nan() || size <= 0.0 {
            return Err(InvalidCountDistributionParameter(format!(
                "negative binomial size {size}: must be above 0"
            )));
        }
        let refuse = |why: &str| {
            Err(InvalidCountDistributionParameter(format!(
                "negative binomial of mean {mean} and size {size}: {why}"
            )))
        };
        if mean > 0.0 && size.is_finite() {
            if size / (size + mean) <= 0.0 {
                return refuse("its size is too small against its mean to hold p = r / (r + μ)");
            }
            // P(X > 2^53): out there the Poisson noise is nothing to the gamma it mixes over,
            // so the gamma's tail, Q(r, 2^53 · r / μ); with a margin of 2 for that.
            // At x = 2^53 · r / μ past r + 40 √r + 50 (40 standard deviations, or e^{−50} for a
            // small r) that tail is below 1e-20 and needs no incomplete gamma:
            // every size and mean a simulation draws from, so building one per draw stays cheap
            let x = MAX_COUNT as f64 * size / mean;
            if x < size + 40.0 * size.sqrt() + 50.0 {
                let tail = regularized_incomplete_gamma_tails(size, x).1;
                if tail > 0.5 * (1.0 - MAX_QUANTILE) {
                    return refuse("its quantiles up to 1 − 1e-12 pass 2^53");
                }
            }
        }
        Ok(Self { mean, size })
    }

    pub fn mean(&self) -> f64 {
        self.mean
    }

    pub fn size(&self) -> f64 {
        self.size
    }

    /// The Poisson,
    /// where the size is so large that the negative binomial differs from it by less than its CDFs
    /// resolve.
    fn as_poisson_when_size_is_large(&self) -> Option<PoissonDistribution> {
        (self.size >= NEGATIVE_BINOMIAL_AS_POISSON_SIZE_PER_MEAN * self.mean.max(1.0))
            .then_some(PoissonDistribution { rate: self.mean })
    }

    /// `(F(x), 1 − F(x))`, both from the incomplete beta,
    /// `p = r / (r + μ)` and its complement `μ / (r + μ)` each computed directly.
    fn beta_tails(&self, x: u64) -> (f64, f64) {
        if self.mean <= 0.0 {
            return (1.0, 0.0);
        }
        let (r, m) = (self.size, self.mean);
        regularized_incomplete_beta_tails(r, x as f64 + 1.0, r / (r + m), m / (r + m))
    }
}

impl DiscreteCountDistribution for NegativeBinomialDistribution {
    /// `I_p(r, x + 1)` with `p = r / (r + μ)`, the regularized incomplete beta.
    fn cumulative_probability(&self, x: u64) -> f64 {
        match self.as_poisson_when_size_is_large() {
            Some(p) => p.cumulative_probability(x),
            None => self.beta_tails(x).0,
        }
    }

    fn survival_probability(&self, x: u64) -> f64 {
        match self.as_poisson_when_size_is_large() {
            Some(p) => p.survival_probability(x),
            None => self.beta_tails(x).1,
        }
    }

    /// Loader's saddle-point form (as R's `dnbinom_mu`), accurate at any mean and size.
    fn probability_mass(&self, x: u64) -> f64 {
        if let Some(p) = self.as_poisson_when_size_is_large() {
            return p.probability_mass(x);
        }
        let (r, m, k) = (self.size, self.mean, x as f64);
        if m <= 0.0 {
            return if x == 0 { 1.0 } else { 0.0 };
        }
        if x == 0 {
            let ln_p0 = if r < m {
                (r / (r + m)).ln()
            } else {
                (-m / (r + m)).ln_1p()
            };
            return (r * ln_p0).exp();
        }
        if k < 1e-10 * r {
            // the Poisson's form,
            // p^r = (1 − μ/(r + μ))^r kept whole and corrected to first order in k / r
            let ln_p = k * (r * m / (r + m)).ln() + r * (-m / (r + m)).ln_1p()
                - Gamma::ln_gamma(k + 1.0).0
                + (k * (k - 1.0) / (2.0 * r)).ln_1p();
            return ln_p.exp();
        }
        r / (r + k) * binomial_mass(r, k, r / (r + m), m / (r + m))
    }

    fn approximate_quantile(&self, u: f64) -> f64 {
        if let Some(p) = self.as_poisson_when_size_is_large() {
            return p.approximate_quantile(u);
        }
        let (m, r) = (self.mean, self.size);
        if m <= 0.0 {
            return 0.0;
        }
        let var = m + m * m / r;
        let third_cumulant = m + 3.0 * m * m / r + 2.0 * m * m * m / (r * r);
        cornish_fisher_quantile(u, m, var, third_cumulant / var.powf(1.5))
    }

    /// Below a mean of [`WALK_FROM_ZERO_BELOW_MEAN`],
    /// the walk up from 0 (`P(x + 1) / P(x) = (x + r) / (x + 1) · μ / (r + μ)`); above it,
    /// or where the walk hands over, the search.
    fn exact_quantile(&self, u: f64) -> u64 {
        if let Some(p) = self.as_poisson_when_size_is_large() {
            return p.exact_quantile(u);
        }
        let Some(u) = quantile_as_searched(u) else {
            return 0;
        };
        let (r, m) = (self.size, self.mean);
        if m < WALK_FROM_ZERO_BELOW_MEAN {
            let q = m / (r + m);
            let walked = walk_from_zero(u, self.probability_mass(0), |x| {
                (x as f64 + r) / (x + 1) as f64 * q
            });
            if let Some(x) = walked {
                return x;
            }
        }
        exact_quantile_search(self, u)
    }
}

/// The negative binomial quantile at `u` of mean `mean` and size `size`.
pub fn negative_binomial_exact_quantile(
    u: f64,
    mean: f64,
    size: f64,
) -> Result<u64, InvalidCountDistributionParameter> {
    Ok(NegativeBinomialDistribution::new(mean, size)?.exact_quantile(u))
}

/// A Poisson mixture `P(x) = Σ_k w_k · Poisson(x; λ_k)`, its atoms in increasing rate.
#[derive(Debug, Clone, PartialEq)]
pub struct PoissonMixtureDistribution {
    rates: Vec<f64>,
    weights: Vec<f64>,
}

impl PoissonMixtureDistribution {
    /// The mixture of atoms `rates` (each finite, at least 0 and at most [`MAX_MEAN`]) with weights
    /// `weights` (finite, at least 0, not all 0; normalized to 1). At least one atom.
    pub fn new(rates: &[f64], weights: &[f64]) -> Result<Self, InvalidCountDistributionParameter> {
        let invalid = |why: String| Err(InvalidCountDistributionParameter(why));
        if rates.is_empty() || rates.len() != weights.len() {
            return invalid(format!(
                "Poisson mixture of {} rates and {} weights: needs one weight per rate, at least one",
                rates.len(),
                weights.len()
            ));
        }
        for &r in rates {
            check_mean("Poisson mixture rate", r)?;
        }
        if let Some(&w) = weights.iter().find(|w| !w.is_finite() || **w < 0.0) {
            return invalid(format!(
                "Poisson mixture weight {w}: must be finite and at least 0"
            ));
        }
        // over the largest weight first, so the sum cannot overflow
        let largest = weights.iter().fold(0.0_f64, |a, &w| a.max(w));
        if largest <= 0.0 {
            return invalid("Poisson mixture weights: must not all be 0".into());
        }
        let total: f64 = weights.iter().map(|w| w / largest).sum();
        let mut atoms: Vec<(f64, f64)> = rates
            .iter()
            .zip(weights)
            .map(|(&r, &w)| (r, w / largest / total))
            .collect();
        atoms.sort_by(|a, b| a.0.total_cmp(&b.0));
        let (rates, weights) = atoms.into_iter().unzip();
        Ok(Self { rates, weights })
    }

    /// This mixture with every rate multiplied by `scale`: finite, at least 0,
    /// and keeping the largest rate within [`MAX_MEAN`].
    pub fn with_rates_scaled_by(
        &self,
        scale: f64,
    ) -> Result<ScaledPoissonMixtureDistribution<'_>, InvalidCountDistributionParameter> {
        let largest = self.rates.last().copied().unwrap_or(0.0);
        check_mean("Poisson mixture scale", scale)?;
        check_mean("Poisson mixture's largest scaled rate", largest * scale)?;
        Ok(ScaledPoissonMixtureDistribution { mix: self, scale })
    }

    fn at_its_own_rates(&self) -> ScaledPoissonMixtureDistribution<'_> {
        ScaledPoissonMixtureDistribution {
            mix: self,
            scale: 1.0,
        }
    }
}

/// The mixture at its own rates: scale 1.
impl DiscreteCountDistribution for PoissonMixtureDistribution {
    fn cumulative_probability(&self, x: u64) -> f64 {
        self.at_its_own_rates().cumulative_probability(x)
    }

    fn survival_probability(&self, x: u64) -> f64 {
        self.at_its_own_rates().survival_probability(x)
    }

    fn probability_mass(&self, x: u64) -> f64 {
        self.at_its_own_rates().probability_mass(x)
    }

    fn approximate_quantile(&self, u: f64) -> f64 {
        self.at_its_own_rates().approximate_quantile(u)
    }
}

/// A [`PoissonMixtureDistribution`] with its rates multiplied by `scale`.
#[derive(Debug, Clone, Copy)]
pub struct ScaledPoissonMixtureDistribution<'a> {
    mix: &'a PoissonMixtureDistribution,
    scale: f64,
}

/// Standard deviations past which a mixture atom's CDF is taken as 0 or 1 and its mass as 0:
/// its tail there is below `1e-100` of its weight, at any rate.
const ATOM_TAIL_SD: f64 = 40.0;

/// Where an atom of scaled rate `rate` lies against the count `a`: far below it,
/// far above it ([`ATOM_TAIL_SD`] standard deviations or more), or near.
enum AtomPlace {
    FarBelow,
    FarAbove,
    Near,
}

fn atom_place(rate: f64, a: f64) -> AtomPlace {
    let far = ATOM_TAIL_SD * (rate.sqrt() + 1.0);
    if a > rate + far {
        AtomPlace::FarBelow
    } else if a < rate - far {
        AtomPlace::FarAbove
    } else {
        AtomPlace::Near
    }
}

impl ScaledPoissonMixtureDistribution<'_> {
    fn scaled_atoms_with_weights(&self) -> impl Iterator<Item = (PoissonDistribution, f64)> + '_ {
        let s = self.scale;
        self.mix
            .rates
            .iter()
            .zip(&self.mix.weights)
            .map(move |(&r, &w)| (PoissonDistribution { rate: r * s }, w))
    }

    /// `(Σ_k w_k F_k(x), Σ_k w_k (1 − F_k(x)))`, each tail of each atom computed directly;
    /// an atom far from `x` adds its whole weight to one sum and nothing to the other.
    fn weighted_tails(&self, x: u64) -> (f64, f64) {
        let a = x as f64 + 1.0;
        self.scaled_atoms_with_weights()
            .map(|(p, w)| match atom_place(p.rate, a) {
                AtomPlace::FarBelow => (w, 0.0),
                AtomPlace::FarAbove => (0.0, w),
                AtomPlace::Near => {
                    let (survival, cdf) = regularized_incomplete_gamma_tails(a, p.rate);
                    (w * cdf, w * survival)
                }
            })
            .fold((0.0, 0.0), |(l, u), (dl, du)| (l + dl, u + du))
    }
}

impl DiscreteCountDistribution for ScaledPoissonMixtureDistribution<'_> {
    /// The smaller of `Σ_k w_k F_k(x)` and `1 − Σ_k w_k (1 − F_k(x))`:
    /// each the sum of the tail that is small, so a weight sum a little off 1 moves neither end.
    fn cumulative_probability(&self, x: u64) -> f64 {
        let (lower, upper) = self.weighted_tails(x);
        if lower <= upper {
            lower
        } else {
            1.0 - upper
        }
    }

    fn survival_probability(&self, x: u64) -> f64 {
        let (lower, upper) = self.weighted_tails(x);
        if upper <= lower {
            upper
        } else {
            1.0 - lower
        }
    }

    /// `Σ_k w_k · P(Poisson(λ_k s) = x)`, each by Loader's form; atoms far from `x` left out.
    fn probability_mass(&self, x: u64) -> f64 {
        let k = x as f64;
        self.scaled_atoms_with_weights()
            .map(|(p, w)| match atom_place(p.rate, k) {
                AtomPlace::Near => w * poisson_mass(k, p.rate),
                _ => 0.0,
            })
            .sum()
    }

    /// The approximate quantile of the atom whose share of the weight holds `u`,
    /// at `u`'s place within that share.
    fn approximate_quantile(&self, u: f64) -> f64 {
        let mut below = 0.0;
        for (p, w) in self.scaled_atoms_with_weights() {
            if w > 0.0 && u <= below + w {
                let within = ((u - below) / w).clamp(MIN_QUANTILE, MAX_QUANTILE);
                return p.approximate_quantile(within);
            }
            below += w;
        }
        self.scaled_atoms_with_weights()
            .last()
            .map_or(0.0, |(p, _)| p.approximate_quantile(MAX_QUANTILE))
    }
}

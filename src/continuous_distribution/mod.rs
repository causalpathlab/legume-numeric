//! The standard normal and Student t distributions (any real degrees of freedom): CDF,
//! survival function, density and quantile, each tail computed directly,
//! and the two-sided p-value and critical value from the same tail function,
//! so a critical value's p-value is the `α` it was asked for, to rounding.
//!
//! - The normal's tails are `½ erfc(∓z/√2)`;
//!   the Student t's upper tail is `½ I_{ν/(ν+t²)}(ν/2, ½)` from the crate's regularized incomplete
//!   beta (*Numerical Recipes*, 3rd ed., §6.4, with Loader's saddle-point fronts),
//!   so neither loses its precision to a `1 − ·`.
//! - A quantile solves the tail on its own side by Newton's method on the logarithm of the tail,
//!   safeguarded by a bracket that bisects when a step leaves it, from an approximate start:
//!   the normal's from Abramowitz & Stegun 26.2.23 in the tails and `erf⁻¹` in the middle,
//!   the t's from the normal's with the first Cornish–Fisher corrections in `1/ν`.
//!   A quantile is as accurate as the tail it solves: to a few units in the last place,
//!   but for the t at about 1e4 to 5e5 degrees of freedom,
//!   where the tail is good to about `2e-11` relative.

#[cfg(test)]
mod tests;

use crate::special_functions::{ln_gamma_ratio, regularized_incomplete_beta_tails};
use special::Error;
use std::f64::consts::{PI, SQRT_2};

/// A parameter outside its distribution's domain, and why.
#[derive(Debug, Clone, PartialEq)]
pub struct InvalidContinuousDistributionParameter(pub String);

impl std::fmt::Display for InvalidContinuousDistributionParameter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "invalid continuous distribution parameter: {}", self.0)
    }
}

impl std::error::Error for InvalidContinuousDistributionParameter {}

/// Newton steps at most when solving a tail for its quantile.
const MAX_NEWTON_STEPS: usize = 200;

/// A continuous distribution symmetric about 0: `F(−x) = 1 − F(x)`.
pub trait ContinuousDistributionSymmetricAboutZero {
    /// `P(X > x)` for `x ≥ 0`, computed directly (it is the small tail there).
    /// The other tails follow by symmetry.
    fn upper_tail_at_or_above_zero(&self, x: f64) -> f64;

    /// The density at `x`.
    fn probability_density(&self, x: f64) -> f64;

    /// An approximate `x ≥ 0` with `P(X > x) = p`, for `0 < p ≤ ½`: where the solve starts.
    fn approximate_upper_tail_quantile(&self, p: f64) -> f64;

    /// `P(X ≤ x)`.
    fn cumulative_probability(&self, x: f64) -> f64 {
        if x.is_nan() {
            f64::NAN
        } else if x < 0.0 {
            self.upper_tail_at_or_above_zero(-x)
        } else {
            1.0 - self.upper_tail_at_or_above_zero(x)
        }
    }

    /// `P(X > x)`.
    fn survival_probability(&self, x: f64) -> f64 {
        if x.is_nan() {
            f64::NAN
        } else if x < 0.0 {
            1.0 - self.upper_tail_at_or_above_zero(-x)
        } else {
            self.upper_tail_at_or_above_zero(x)
        }
    }

    /// The `x` with `P(X ≤ x) = u`: `−∞` at 0, `+∞` at 1, NaN outside.
    fn quantile(&self, u: f64) -> f64 {
        // F(x) = u ⟺ P(X > −x) = u: below ½ the lower tail is the small one
        if u.is_nan() || !(0.0..=1.0).contains(&u) {
            f64::NAN
        } else if u <= 0.5 {
            -solve_upper_tail_quantile(self, u)
        } else {
            solve_upper_tail_quantile(self, 1.0 - u)
        }
    }

    /// The `x` with `P(X > x) = p`: `+∞` at 0, `−∞` at 1, NaN outside.
    fn inverse_survival(&self, p: f64) -> f64 {
        if p.is_nan() || !(0.0..=1.0).contains(&p) {
            f64::NAN
        } else if p <= 0.5 {
            solve_upper_tail_quantile(self, p)
        } else {
            -solve_upper_tail_quantile(self, 1.0 - p)
        }
    }

    /// `P(|X| ≥ |x|) = 2 P(X > |x|)`.
    fn two_sided_p_value(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        (2.0 * self.upper_tail_at_or_above_zero(x.abs())).min(1.0)
    }

    /// The `c ≥ 0` with `P(|X| ≥ c) = alpha`, for `0 < alpha ≤ 1`:
    /// solved on the tail [`Self::two_sided_p_value`] reads, so the two agree.
    fn two_sided_critical_value(&self, alpha: f64) -> f64 {
        if alpha.is_nan() || !(0.0..=1.0).contains(&alpha) {
            return f64::NAN;
        }
        solve_upper_tail_quantile(self, 0.5 * alpha)
    }
}

/// The `x ≥ 0` with `P(X > x) = p`, for `0 ≤ p ≤ ½`:
/// Newton's method on `ln P(X > x) − ln p` (its derivative `−f(x) / P(X > x)`),
/// from the distribution's approximate start,
/// inside a bracket `[lo, hi]` that bisects (or, while unbounded above, doubles) when a step would
/// leave it.
fn solve_upper_tail_quantile<D: ContinuousDistributionSymmetricAboutZero + ?Sized>(
    d: &D,
    p: f64,
) -> f64 {
    if p <= 0.0 {
        return f64::INFINITY;
    }
    if p >= 0.5 {
        return 0.0;
    }
    let ln_p = p.ln();
    let (mut lo, mut hi) = (0.0_f64, f64::INFINITY);
    let mut x = d.approximate_upper_tail_quantile(p);
    if !(x.is_finite() && x > 0.0) {
        x = 1.0;
    }
    for _ in 0..MAX_NEWTON_STEPS {
        let tail = d.upper_tail_at_or_above_zero(x);
        if tail == p {
            return x;
        }
        // the tail falls as x grows: above p, x is too small
        if tail > p {
            lo = x;
        } else {
            hi = x;
        }
        let density = d.probability_density(x);
        let newton = if tail > 0.0 && density > 0.0 {
            x + (tail.ln() - ln_p) * tail / density
        } else {
            f64::NAN
        };
        let next = if newton.is_finite() && newton > lo && newton < hi {
            newton
        } else if hi.is_finite() {
            0.5 * (lo + hi)
        } else {
            2.0 * x.max(1.0)
        };
        if (next - x).abs() <= 4.0 * f64::EPSILON * x.abs().max(1.0) {
            return beyond_f64_if_the_tail_vanished(d, next, p);
        }
        x = next;
    }
    beyond_f64_if_the_tail_vanished(d, x, p)
}

/// `x`,
/// or `+∞` where the solve could not reach `p` (the tail at `x` reads 0, or is still well above
/// `p`): a quantile past what this tail's formula holds, as a heavy tail's far quantiles are.
/// A guard, not an answer: such quantiles are out of range.
fn beyond_f64_if_the_tail_vanished<D: ContinuousDistributionSymmetricAboutZero + ?Sized>(
    d: &D,
    x: f64,
    p: f64,
) -> f64 {
    let tail = d.upper_tail_at_or_above_zero(x);
    if !x.is_finite() || tail == 0.0 || tail > p * (1.0 + 1e-6) {
        f64::INFINITY
    } else {
        x
    }
}

/// The standard normal: mean 0, variance 1.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct StandardNormalDistribution;

impl ContinuousDistributionSymmetricAboutZero for StandardNormalDistribution {
    /// `½ erfc(z / √2)`.
    fn upper_tail_at_or_above_zero(&self, z: f64) -> f64 {
        0.5 * (z / SQRT_2).compl_error()
    }

    fn probability_density(&self, z: f64) -> f64 {
        (-0.5 * z * z).exp() / (2.0 * PI).sqrt()
    }

    /// Abramowitz & Stegun 26.2.23 (error below `4.5e-4`) in the tail;
    /// `√2 erf⁻¹(1 − 2p)` in the middle, where `1 − 2p` keeps its digits.
    fn approximate_upper_tail_quantile(&self, p: f64) -> f64 {
        if p > 1e-3 {
            return SQRT_2 * (1.0 - 2.0 * p).inv_error();
        }
        let t = (-2.0 * p.ln()).sqrt();
        t - (2.515517 + 0.802853 * t + 0.010328 * t * t)
            / (1.0 + 1.432788 * t + 0.189269 * t * t + 0.001308 * t * t * t)
    }
}

/// Student's t with `degrees_of_freedom` (`ν`), any real `ν > 0`; `ν = ∞` is the standard normal.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StudentTDistribution {
    degrees_of_freedom: f64,
    /// `ln(√ν B(ν/2, ½))`, the density's normalizer
    ln_normalizer: f64,
}

impl StudentTDistribution {
    /// Degrees of freedom above 0, not NaN; `f64::INFINITY` is the normal.
    pub fn new(degrees_of_freedom: f64) -> Result<Self, InvalidContinuousDistributionParameter> {
        if degrees_of_freedom.is_nan() || degrees_of_freedom <= 0.0 {
            return Err(InvalidContinuousDistributionParameter(format!(
                "Student t degrees of freedom {degrees_of_freedom}: must be above 0"
            )));
        }
        let nu = degrees_of_freedom;
        // ln B(ν/2, ½) = ln Γ(½) − (ln Γ(ν/2 + ½) − ln Γ(ν/2)),
        // the difference through Stirling's series so a large ν keeps its digits
        let ln_normalizer = if nu.is_finite() {
            0.5 * nu.ln() + 0.5 * PI.ln() - ln_gamma_ratio(0.5 * nu, 0.5)
        } else {
            0.0
        };
        Ok(Self {
            degrees_of_freedom,
            ln_normalizer,
        })
    }

    pub fn degrees_of_freedom(&self) -> f64 {
        self.degrees_of_freedom
    }
}

impl ContinuousDistributionSymmetricAboutZero for StudentTDistribution {
    /// `½ I_{ν/(ν+t²)}(ν/2, ½)`,
    /// the argument and its complement `t²/(ν+t²)` each computed directly.
    fn upper_tail_at_or_above_zero(&self, t: f64) -> f64 {
        let nu = self.degrees_of_freedom;
        if !nu.is_finite() {
            return StandardNormalDistribution.upper_tail_at_or_above_zero(t);
        }
        if t.is_infinite() {
            return 0.0;
        }
        // t/√ν squared: past about 1e154 it overflows and the tail reads 0,
        // where a quantile solve then gives ±∞
        let w = t / nu.sqrt();
        let w2 = w * w;
        let (x, y) = (1.0 / (1.0 + w2), w2 / (1.0 + w2));
        0.5 * regularized_incomplete_beta_tails(0.5 * nu, 0.5, x, y).0
    }

    /// `(1 + t²/ν)^{−(ν+1)/2} / (√ν B(ν/2, ½))`.
    fn probability_density(&self, t: f64) -> f64 {
        let nu = self.degrees_of_freedom;
        if !nu.is_finite() {
            return StandardNormalDistribution.probability_density(t);
        }
        let w = t / nu.sqrt();
        (-0.5 * (nu + 1.0) * (w * w).ln_1p() - self.ln_normalizer).exp()
    }

    /// The normal quantile with its first two Cornish–Fisher corrections in `1/ν` (Abramowitz &
    /// Stegun 26.7.5).
    fn approximate_upper_tail_quantile(&self, p: f64) -> f64 {
        let z = StandardNormalDistribution.approximate_upper_tail_quantile(p);
        let nu = self.degrees_of_freedom;
        if !nu.is_finite() {
            return z;
        }
        let z2 = z * z;
        let g1 = (z2 + 1.0) * z / 4.0;
        let g2 = ((5.0 * z2 + 16.0) * z2 + 3.0) * z / 96.0;
        z + g1 / nu + g2 / (nu * nu)
    }
}

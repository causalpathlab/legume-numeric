//! Regularized incomplete gamma and beta functions,
//! both tails of each computed directly so neither loses its precision to a `1 − ·`,
//! and the Poisson and binomial masses they rest on.
//!
//! - The series, continued fractions and quadratures follow *Numerical Recipes*, 3rd ed.
//!   (Press et al. 2007),
//!   §6.2 (`gammp`, `gammq`, `gser`, `gcf`, `gammpapprox`) and §6.4 (`betai`, `betacf`,
//!   `betaiapprox`): small parameters take the series or the continued fraction,
//!   large ones an 18-point Gauss–Legendre quadrature over the tail on `x`'s side.
//! - Every exponential front and integrand goes through Loader's saddle-point form (Loader 2000,
//!   *Fast and accurate computation of binomial probabilities*; as R's `dpois_raw` and
//!   `dbinom_raw`):
//!   [`stirling_error`] and [`deviance_term`] in place of differences of `ln Γ` and of `x ln x`
//!   terms, which cancel in rounding at large arguments.

use special::Gamma;
use std::f64::consts::PI;
use std::sync::OnceLock;

/// Parameter at or above which the gamma functions integrate by quadrature.
const GAMMA_QUADRATURE_FROM: f64 = 100.0;

/// Both parameters above which the beta function integrates by quadrature.
const BETA_QUADRATURE_FROM: f64 = 3000.0;

const EPS: f64 = f64::EPSILON;
const FPMIN: f64 = f64::MIN_POSITIVE / f64::EPSILON;

/// Iterations at most of a series or continued fraction.
const MAX_ITERATIONS: usize = 100_000;

/// Iterations at most of the beta's continued fraction:
/// it takes about `√max(a, b)` of them near the mean,
/// so a size of a few at a count of `1e12` needs about a million.
const MAX_BETA_FRACTION_ITERATIONS: usize = 10_000_000;

fn ln_gamma(x: f64) -> f64 {
    Gamma::ln_gamma(x).0
}

/// Stirling's error `ln Γ(z + 1) − (z ln z − z + ½ ln 2πz)`, for `z > 0`:
/// its series past 15 (first omitted term below `1e-16`), directly below.
pub(crate) fn stirling_error(z: f64) -> f64 {
    if z > 15.0 {
        let z2 = z * z;
        (1.0 / 12.0
            - (1.0 / 360.0 - (1.0 / 1260.0 - (1.0 / 1680.0 - 1.0 / (1188.0 * z2)) / z2) / z2) / z2)
            / z
    } else {
        ln_gamma(z + 1.0) - (z + 0.5) * z.ln() + z - 0.5 * (2.0 * PI).ln()
    }
}

/// `ln Γ(z + a) − ln Γ(z)`, for `z > 0`, `z + a > 0`:
/// through Stirling's series where both are past 15, so its leading terms cancel exactly;
/// directly below.
pub(crate) fn ln_gamma_ratio(z: f64, a: f64) -> f64 {
    if z <= 15.0 || z + a <= 15.0 {
        return ln_gamma(z + a) - ln_gamma(z);
    }
    // ln Γ(w) = ln Γ(w + 1) − ln w and ln Γ(y + 1) = y ln y − y + ½ ln 2πy + s(y) give a ln z + (z
    // + a − ½) ln(1 + a/z) − a + s(z + a) − s(z)
    let ln_one_plus = (a / z).ln_1p();
    a * z.ln() + (z + a - 0.5) * ln_one_plus - a + stirling_error(z + a) - stirling_error(z)
}

/// `x ln(x / m) + m − x`, the deviance term of Loader's saddle point, for `x ≥ 0`, `m > 0`:
/// by its series where `x` is near `m`, where the direct form cancels to nothing.
pub(crate) fn deviance_term(x: f64, m: f64) -> f64 {
    deviance_term_given_difference(x, m, x - m)
}

/// [`deviance_term`] with `x − m` given: where `x` and `m` are both large,
/// their difference computed from smaller parts keeps the digits that `x − m` itself would lose.
fn deviance_term_given_difference(x: f64, m: f64, x_minus_m: f64) -> f64 {
    if x == 0.0 {
        return m;
    }
    if x_minus_m.abs() < 0.1 * (x + m) {
        let mut v = x_minus_m / (x + m);
        let mut s = x_minus_m * v;
        if s.abs() < f64::MIN_POSITIVE {
            return s;
        }
        let mut ej = 2.0 * x * v;
        v *= v;
        for j in 1..1000 {
            ej *= v;
            let s1 = s + ej / (2 * j + 1) as f64;
            if s1 == s {
                return s1;
            }
            s = s1;
        }
        return s;
    }
    x * (x / m).ln() + m - x
}

/// `P(X = x)` for `X ~ Poisson(m)`, `x ≥ 0` real (Loader's `dpois_raw`).
pub(crate) fn poisson_mass(x: f64, m: f64) -> f64 {
    if m <= 0.0 {
        return if x == 0.0 { 1.0 } else { 0.0 };
    }
    if x == 0.0 {
        return (-m).exp();
    }
    (-stirling_error(x) - deviance_term(x, m)).exp() / (2.0 * PI * x).sqrt()
}

/// `Γ(n + 1) / (Γ(x + 1) Γ(n − x + 1)) · p^x q^(n − x)`, `n = x + y`, `p + q = 1` given as both,
/// for real `x, y ≥ 0` (Loader's `dbinom_raw`, with `n − x` given so that `1 − x/n` keeps its
/// digits when `y ≪ x`).
pub(crate) fn binomial_mass(x: f64, y: f64, p: f64, q: f64) -> f64 {
    let n = x + y;
    if x == 0.0 {
        if n == 0.0 {
            return 1.0;
        }
        let lc = if p < 0.1 {
            -deviance_term(n, n * q) - n * p
        } else {
            n * q.ln()
        };
        return lc.exp();
    }
    if y == 0.0 {
        let lc = if q < 0.1 {
            -deviance_term(n, n * p) - n * q
        } else {
            n * p.ln()
        };
        return lc.exp();
    }
    if x < 0.0 || y < 0.0 {
        return 0.0;
    }
    let lc = stirling_error(n)
        - stirling_error(x)
        - stirling_error(y)
        - deviance_term(x, n * p)
        - deviance_term(y, n * q);
    let lf = (2.0 * PI).ln() + x.ln() + y.ln() - n.ln();
    (lc - 0.5 * lf).exp()
}

/// The 18-point Gauss–Legendre nodes and weights on `[0, 1]`,
/// computed once (Newton on the Legendre polynomial, as *Numerical Recipes* `gauleg`).
fn gauss_legendre_18() -> &'static ([f64; 18], [f64; 18]) {
    static NODES: OnceLock<([f64; 18], [f64; 18])> = OnceLock::new();
    NODES.get_or_init(|| {
        const N: usize = 18;
        let (mut x, mut w) = ([0.0; N], [0.0; N]);
        for i in 0..N.div_ceil(2) {
            let mut z = (PI * (i as f64 + 0.75) / (N as f64 + 0.5)).cos();
            let mut pp;
            loop {
                let (mut p1, mut p2) = (1.0, 0.0);
                for j in 0..N {
                    let p3 = p2;
                    p2 = p1;
                    p1 = ((2.0 * j as f64 + 1.0) * z * p2 - j as f64 * p3) / (j as f64 + 1.0);
                }
                pp = N as f64 * (z * p1 - p2) / (z * z - 1.0);
                let z1 = z;
                z = z1 - p1 / pp;
                if (z - z1).abs() <= 1e-15 {
                    break;
                }
            }
            // on [0, 1]: nodes (1 ∓ z)/2, weights halved
            x[i] = 0.5 * (1.0 - z);
            x[N - 1 - i] = 0.5 * (1.0 + z);
            w[i] = 1.0 / ((1.0 - z * z) * pp * pp);
            w[N - 1 - i] = w[i];
        }
        (x, w)
    })
}

/// Panels of the quadratures' interval, each with the 18 Gauss–Legendre nodes:
/// one panel over some 11 standard deviations of a Gaussian-shaped integrand leaves errors near
/// `1e-10`; eight leave them at rounding.
const QUADRATURE_PANELS: usize = 8;

/// `∫_0^1 f`,
/// by [`QUADRATURE_PANELS`] equal panels of Gauss–Legendre `nodes` and `weights` on `[0, 1]`.
fn sum_over_panels(nodes: &[f64; 18], weights: &[f64; 18], f: impl Fn(f64) -> f64) -> f64 {
    let width = 1.0 / QUADRATURE_PANELS as f64;
    (0..QUADRATURE_PANELS)
        .map(|panel| {
            let start = panel as f64 * width;
            nodes
                .iter()
                .zip(weights)
                .map(|(&y, &w)| w * f(start + width * y))
                .sum::<f64>()
        })
        .sum::<f64>()
        * width
}

/// `x^a e^{−x} / Γ(a)`, the front of the gamma's series and fraction: `a · P(Poisson(x) = a)`,
/// Loader's form.
fn gamma_front(a: f64, x: f64) -> f64 {
    a * poisson_mass(a, x)
}

/// `P(a, x)` by its series (`x < a + 1`).
fn gamma_series(a: f64, x: f64) -> f64 {
    let (mut ap, mut del) = (a, 1.0 / a);
    let mut sum = del;
    for _ in 0..MAX_ITERATIONS {
        ap += 1.0;
        del *= x / ap;
        sum += del;
        if del.abs() < sum.abs() * EPS {
            break;
        }
    }
    sum * gamma_front(a, x)
}

/// `Q(a, x)` by its continued fraction (`x ≥ a + 1`), modified Lentz.
fn gamma_continued_fraction(a: f64, x: f64) -> f64 {
    let mut b = x + 1.0 - a;
    let mut c = 1.0 / FPMIN;
    let mut d = 1.0 / b;
    let mut h = d;
    for i in 1..MAX_ITERATIONS {
        let an = -(i as f64) * (i as f64 - a);
        b += 2.0;
        d = an * d + b;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = b + an / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() <= EPS {
            break;
        }
    }
    gamma_front(a, x) * h
}

/// The tail of the gamma on `x`'s side of `a − 1`, for `a ≥` [`GAMMA_QUADRATURE_FROM`],
/// by quadrature:
/// the integrand `t^{a−1} e^{−t} / Γ(a)` as `exp(−D(a−1, t)) / √(2π(a−1)) · e^{−s(a−1)}`,
/// `D` the [`deviance_term`] and `s` the [`stirling_error`].
fn gamma_tail_by_quadrature(a: f64, x: f64) -> f64 {
    let (nodes, weights) = gauss_legendre_18();
    let a1 = a - 1.0;
    let sqrt_a1 = a1.sqrt();
    let xu = if x > a1 {
        (a1 + 11.5 * sqrt_a1).max(x + 6.0 * sqrt_a1)
    } else {
        (a1 - 7.5 * sqrt_a1).min(x - 5.0 * sqrt_a1).max(0.0)
    };
    // a1 − t from a1 − x, exact for x within a factor 2 of a1, and the step
    let a1_minus_x = a1 - x;
    let sum = sum_over_panels(nodes, weights, |y| {
        let step = (xu - x) * y;
        (-deviance_term_given_difference(a1, x + step, a1_minus_x - step)).exp()
    });
    let front = (-stirling_error(a1)).exp() / (2.0 * PI * a1).sqrt();
    (sum * (xu - x) * front).abs()
}

/// `(P(a, x), Q(a, x))`, the regularized lower and upper incomplete gamma, for `a > 0`, `x ≥ 0`,
/// each computed directly where it is the smaller.
pub(crate) fn regularized_incomplete_gamma_tails(a: f64, x: f64) -> (f64, f64) {
    if x <= 0.0 {
        return (0.0, 1.0);
    }
    if a >= GAMMA_QUADRATURE_FROM {
        let tail = gamma_tail_by_quadrature(a, x);
        // the tail on x's side of a − 1, decided by x:
        // a tail that underflows keeps no sign to tell by
        return if x > a - 1.0 {
            (1.0 - tail, tail)
        } else {
            (tail, 1.0 - tail)
        };
    }
    if x < a + 1.0 {
        let p = gamma_series(a, x);
        (p, 1.0 - p)
    } else {
        let q = gamma_continued_fraction(a, x);
        (1.0 - q, q)
    }
}

/// The continued fraction of the incomplete beta (`betacf`), modified Lentz.
fn beta_continued_fraction(a: f64, b: f64, x: f64) -> f64 {
    let (qab, qap, qam) = (a + b, a + 1.0, a - 1.0);
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < FPMIN {
        d = FPMIN;
    }
    d = 1.0 / d;
    let mut h = d;
    for m in 1..MAX_BETA_FRACTION_ITERATIONS {
        let m = m as f64;
        let m2 = 2.0 * m;
        for aa in [
            m * (b - m) * x / ((qam + m2) * (a + m2)),
            -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2)),
        ] {
            d = 1.0 + aa * d;
            if d.abs() < FPMIN {
                d = FPMIN;
            }
            c = 1.0 + aa / c;
            if c.abs() < FPMIN {
                c = FPMIN;
            }
            d = 1.0 / d;
            h *= d * c;
        }
        if (d * c - 1.0).abs() <= EPS {
            break;
        }
    }
    h
}

/// `(I_x(a, b), 1 − I_x(a, b))` for `a, b >` [`BETA_QUADRATURE_FROM`] and `x ≤ ½`,
/// by quadrature of the tail on `x`'s side of the mean `a/(a+b)`:
/// the integrand `t^{a−1} (1−t)^{b−1} / B(a, b)` as `exp(−D(a−1, n t) − D(b−1, n (1−t)))` times a
/// front of Stirling errors, `n = a + b − 2`, so nothing of order `a ln a` is left to cancel.
fn beta_tails_by_quadrature(a: f64, b: f64, x: f64, y: f64) -> (f64, f64) {
    let (nodes, weights) = gauss_legendre_18();
    let (a1, b1) = (a - 1.0, b - 1.0);
    let n = a1 + b1;
    let mu = a / (a + b);
    let sd = (a * b / ((a + b) * (a + b) * (a + b + 1.0))).sqrt();
    let xu = if x > mu {
        (mu + 10.0 * sd).max(x + 5.0 * sd).min(1.0)
    } else {
        (mu - 10.0 * sd).min(x - 5.0 * sd).max(0.0)
    };
    let sum = sum_over_panels(nodes, weights, |node| {
        let step = (xu - x) * node;
        // t and 1 − t, each from the side it is precise on
        let (t, one_minus_t) = (x + step, y - step);
        (-deviance_term(a1, n * t) - deviance_term(b1, n * one_minus_t)).exp()
    });
    let ln_front = 0.5 * (n / (2.0 * PI * a1 * b1)).ln() + (n + 1.0).ln() + stirling_error(n)
        - stirling_error(a1)
        - stirling_error(b1);
    let tail = (sum * (xu - x) * ln_front.exp()).abs();
    if x > mu {
        (1.0 - tail, tail)
    } else {
        (tail, 1.0 - tail)
    }
}

/// `(I_x(a, b), 1 − I_x(a, b))` for `b` far above `a`,
/// by the large-`b` expansion (as in DiDonato & Morris's BGRAT, TOMS 708),
/// or `None` where its omitted terms might reach `1e-17`.
/// With `β = b − 1` and the exact substitution `s = −β ln(1 − t)`:
///
/// `I_x(a, b) = K ∫_0^S s^{a−1} e^{−s} g(s) ds / Γ(a)`, `S = −β ln(1 − x)`,
/// `K = Γ(a + b) / (Γ(b) β^a)`, and `g = ((1 − e^{−u}) / u)^{a−1} e^{−u}`,
/// `u = s/β` (the `e^{−u}` from `dt = e^{−u} ds / β`).
/// With `ln((1 − e^{−u})/u) = −u/2 + u²/24 − u⁴/2880 + …`, `ln g = −A u + B u² − C u⁴`,
/// `A = (a + 1)/2`, `B = (a − 1)/24`, `C = (a − 1)/2880`,
/// and `g = Σ_{k ≤ 4} g_k u^k + O(((a + 2) u)⁵)`: each power a regularized incomplete gamma,
/// both tails directly.
fn beta_tails_for_large_b(a: f64, b: f64, x: f64, y: f64) -> Option<(f64, f64)> {
    let beta = b - 1.0;
    if beta <= 0.0 {
        return None;
    }
    // S = −β ln(1 − x), from whichever of x and y is precise
    let big_s = if x <= 0.5 {
        -beta * (-x).ln_1p()
    } else {
        -beta * y.ln()
    };
    // u where the integrand still counts:
    // out to 10 standard deviations of the gamma past S and its mode
    let reach = big_s.max(a) + 10.0 * (big_s + a).sqrt() + 10.0;
    if ((a + 2.0) * reach / beta).powi(5) >= 1e-17 {
        return None;
    }
    // ln K = ln Γ(β + 1 + a) − ln Γ(β + 1) − a ln β, through Stirling's series
    let ln_k = ln_gamma_ratio(beta + 1.0, a) - a * beta.ln();
    let k = ln_k.exp();
    let (big_a, big_b, big_c) = (0.5 * (a + 1.0), (a - 1.0) / 24.0, (a - 1.0) / 2880.0);
    let g = [
        1.0,
        -big_a,
        big_b + 0.5 * big_a * big_a,
        -big_a * big_b - big_a.powi(3) / 6.0,
        -big_c + 0.5 * big_b * big_b + 0.5 * big_a * big_a * big_b + big_a.powi(4) / 24.0,
    ];
    let (mut lower, mut upper, mut rising) = (0.0, 0.0, 1.0);
    for (j, gj) in g.iter().enumerate() {
        // Γ(a + j) / (Γ(a) β^j)
        if j > 0 {
            rising *= (a + j as f64 - 1.0) / beta;
        }
        let (p, q) = regularized_incomplete_gamma_tails(a + j as f64, big_s);
        lower += gj * rising * p;
        upper += gj * rising * q;
    }
    Some((k * lower, k * upper))
}

/// `(I_x(a, b), 1 − I_x(a, b))`, the regularized incomplete beta and its complement,
/// for `a, b > 0` and `x + y = 1` given as both, `0 ≤ x ≤ 1`:
/// each computed directly where it is the smaller,
/// but where the fraction's argument is within `1e-6` of 1,
/// whose other branch gives the smaller tail to about `1e-16` absolute.
pub(crate) fn regularized_incomplete_beta_tails(a: f64, b: f64, x: f64, y: f64) -> (f64, f64) {
    if x <= 0.0 {
        return (0.0, 1.0);
    }
    if y <= 0.0 {
        return (1.0, 0.0);
    }
    if a > BETA_QUADRATURE_FROM && b > BETA_QUADRATURE_FROM {
        // on the side where the argument is small: I_x(a, b) = 1 − I_y(b, a)
        return if x > 0.5 {
            let (lower, upper) = beta_tails_by_quadrature(b, a, y, x);
            (upper, lower)
        } else {
            beta_tails_by_quadrature(a, b, x, y)
        };
    }
    // b far above a (or a far above b): the large-b expansion,
    // where its omitted terms are below 1e-17
    if b > a {
        if let Some(tails) = beta_tails_for_large_b(a, b, x, y) {
            return tails;
        }
    } else if let Some((lower, upper)) = beta_tails_for_large_b(b, a, y, x) {
        return (upper, lower);
    }
    // x^a y^b / B(a, b) = (a b / (a + b)) · binomial mass of a in a + b
    let front = binomial_mass(a, b, x, y) * a * b / (a + b);
    // the fraction converges fast below the mean (NR's rule),
    // but never at an argument within 1e-6 of 1, where it is ill-conditioned:
    // there the other branch, which converges more slowly but stays accurate
    let below_mean = x < (a + 1.0) / (a + b + 2.0);
    let lower_branch = if below_mean { y >= 1e-6 } else { x < 1e-6 };
    if lower_branch {
        let lower = front * beta_continued_fraction(a, b, x) / a;
        (lower, 1.0 - lower)
    } else {
        let upper = front * beta_continued_fraction(b, a, y) / b;
        (1.0 - upper, upper)
    }
}

use super::*;

const STANDARD_NORMAL_REFERENCE: [(f64, f64, f64, f64); 7] = [
    // (z, Φ(z), 1 − Φ(z), φ(z)), mpmath at 60 digits, each tail directly
    (-37.0, 5.725571222524577e-300, 1.0, 2.1200065515246056e-298),
    (-10.0, 7.619853024160525e-24, 1.0, 7.694598626706419e-23),
    (
        -1.959963984540054,
        0.025000000000000012,
        0.975,
        0.05844506980503538,
    ),
    (0.0, 0.5, 0.5, 0.3989422804014327),
    (
        1.0,
        0.8413447460685429,
        0.15865525393145705,
        0.24197072451914334,
    ),
    (
        8.0,
        0.9999999999999993,
        6.220960574271784e-16,
        5.052271083536892e-15,
    ),
    (30.0, 1.0, 4.906713927148187e-198, 1.4736461348785476e-196),
];
const STANDARD_NORMAL_QUANTILE_REFERENCE: [(f64, f64); 7] = [
    // (u, Φ⁻¹(u)), mpmath at 60 digits
    (1e-300, -37.0470962993612),
    (1e-100, -21.273453560965326),
    (1e-12, -7.034483825301132),
    (0.025, -1.9599639845400543),
    (0.5, 0.0),
    (0.975, 1.9599639845400543),
    (0.999999, 4.753424308822899),
];

const STUDENT_T_REFERENCE: [(f64, f64, f64, f64); 10] = [
    // (degrees of freedom, t, F(t), 1 − F(t)), mpmath at 60 digits
    (1.0, 0.5, 0.6475836176504333, 0.35241638234956674),
    (1.0, 12.7062047361747, 0.975, 0.025000000000000012),
    (2.0, 4.30265272974946, 0.975, 0.02500000000000004),
    (2.5, 1.0, 0.7979694863608633, 0.20203051363913674),
    (3.7, -2.0, 0.060908600952617, 0.939091399047383),
    (10.0, 2.228138851986274, 0.975, 0.025000000000000036),
    (49.3, 2.5, 0.9921028870100189, 0.00789711298998106),
    (1000.0, 1.96, 0.9748634075221256, 0.02513659247787436),
    (
        1000000000.0,
        1.959963984540054,
        0.9749999998613524,
        0.025000000138647567,
    ),
    (0.5, 100.0, 0.9679301429784634, 0.032069857021536655),
];

const STUDENT_T_CRITICAL_975_REFERENCE: [(f64, f64); 9] = [
    // (degrees of freedom, the t with 1 − F(t) = 0.025), mpmath at 60 digits
    (1.0, 12.706204736174705),
    (2.0, 4.302652729749464),
    (2.5, 3.574654842003683),
    (3.7, 2.8675207071911895),
    (10.0, 2.228138851986275),
    (23.45, 2.066463227435974),
    (49.3, 2.009265966149753),
    (1000.0, 1.9623390808264085),
    (1000000000.0, 1.9599639869123255),
];

/// Relative error, or absolute below `1e-300`.
fn relative_error(got: f64, want: f64) -> f64 {
    if want.abs() < 1e-300 {
        (got - want).abs()
    } else {
        ((got - want) / want).abs()
    }
}

#[test]
fn standard_normal_tails_and_density_match_mpmath() {
    let d = StandardNormalDistribution;
    for (z, lower, upper, density) in STANDARD_NORMAL_REFERENCE {
        let checks = [
            ("Φ", d.cumulative_probability(z), lower),
            ("1 − Φ", d.survival_probability(z), upper),
            ("φ", d.probability_density(z), density),
        ];
        // erfc's relative sensitivity to its argument is about z²,
        // and the argument z/√2 is itself rounded: so about 1e-16 · (1 + z²)
        let tolerance = 4e-16 * (1.0 + z * z);
        for (what, got, want) in checks {
            let err = relative_error(got, want);
            assert!(err < tolerance, "{what}({z}) = {got}, mpmath {want}: {err}");
        }
    }
}

#[test]
fn standard_normal_quantile_matches_mpmath_down_to_1e_minus_300() {
    let d = StandardNormalDistribution;
    for (u, z) in STANDARD_NORMAL_QUANTILE_REFERENCE {
        // u itself is rounded, by up to an ulp of u (and of 1 − u above ½):
        // worth that over the density in z
        let rounding_of_u = 2.0 * f64::EPSILON * u.max(1.0 - u).min(1.0);
        let tolerance = 1e-14 * z.abs().max(1.0) + rounding_of_u / d.probability_density(z);
        let got = d.quantile(u);
        assert!((got - z).abs() <= tolerance, "Φ⁻¹({u}) = {got}, mpmath {z}");
        // and the inverse survival, by symmetry
        let back = d.inverse_survival(u);
        assert!((back + z).abs() <= tolerance, "S⁻¹({u}) = {back}");
    }
}

#[test]
fn student_t_tails_match_mpmath_at_fractional_degrees_of_freedom() {
    for (nu, t, lower, upper) in STUDENT_T_REFERENCE {
        let d = StudentTDistribution::new(nu).unwrap();
        let checks = [
            ("F", d.cumulative_probability(t), lower),
            ("1 − F", d.survival_probability(t), upper),
        ];
        for (what, got, want) in checks {
            let err = relative_error(got, want);
            assert!(
                err < 1e-12,
                "t({nu}) {what}({t}) = {got}, mpmath {want}: {err}"
            );
        }
    }
}

/// The t's tail at large degrees of freedom (1e4 to 3e5),
/// where the incomplete beta's fraction sits near its switch point, against mpmath:
/// to `2e-11` relative, the accuracy the module documents there.
#[test]
fn student_t_tail_at_large_degrees_of_freedom_matches_mpmath() {
    for (nu, t, upper) in [
        (1e4, 2.0, 0.02276363033071772),
        (1e5, 2.0, 0.022751481728753232),
        (3e5, 2.0, 0.02275058187361252),
    ] {
        let got = StudentTDistribution::new(nu)
            .unwrap()
            .survival_probability(t);
        let err = relative_error(got, upper);
        assert!(
            err < 2e-11,
            "t({nu}) 1 − F({t}) = {got}, mpmath {upper}: {err}"
        );
    }
}

/// The density integrates to the CDF: the derivative of the upper tail.
#[test]
fn student_t_density_is_the_derivative_of_the_tail() {
    for nu in [0.5, 1.0, 2.5, 10.0, 49.3, 1e6] {
        let d = StudentTDistribution::new(nu).unwrap();
        for t in [0.0_f64, 0.3, 1.0, 2.0, 5.0] {
            let h = 1e-5 * t.max(1.0);
            let slope = (d.survival_probability(t - h) - d.survival_probability(t + h)) / (2.0 * h);
            let density = d.probability_density(t);
            let err = relative_error(density, slope);
            assert!(
                err < 1e-7,
                "t({nu}) f({t}) = {density}, slope {slope}: {err}"
            );
        }
    }
}

#[test]
fn student_t_critical_values_match_mpmath() {
    for (nu, critical) in STUDENT_T_CRITICAL_975_REFERENCE {
        let d = StudentTDistribution::new(nu).unwrap();
        let got = d.two_sided_critical_value(0.05);
        assert!(
            relative_error(got, critical) < 1e-13,
            "t({nu}) critical value {got}, mpmath {critical}"
        );
        assert!(
            relative_error(d.quantile(0.975), critical) < 1e-13,
            "t({nu}) quantile"
        );
    }
}

/// A critical value's two-sided p-value is the α it was asked for, to rounding:
/// both read one tail function.
#[test]
fn critical_value_and_p_value_agree() {
    for nu in [1.0, 2.0, 2.5, 3.7, 7.25, 23.45, 49.3, 1e3, f64::INFINITY] {
        let d = StudentTDistribution::new(nu).unwrap();
        for alpha in [0.2, 0.1, 0.05, 0.01, 1e-3, 1e-6, 1e-12] {
            let c = d.two_sided_critical_value(alpha);
            let back = d.two_sided_p_value(c);
            assert!(
                relative_error(back, alpha) < 1e-13,
                "t({nu}) α {alpha}: critical {c}, its p {back}"
            );
        }
    }
}

/// Quantiles invert the CDF over the range the module serves, 1e-12 to 1 − 1e-9;
/// far past it (1e-200) a quantile is either accurate or ±∞.
#[test]
fn quantile_inverts_the_cdf() {
    for nu in [0.5, 1.0, 3.7, 30.0, f64::INFINITY] {
        let d = StudentTDistribution::new(nu).unwrap();
        let far = d.quantile(1e-200);
        let far_back = d.cumulative_probability(far);
        assert!(
            far == f64::NEG_INFINITY || relative_error(far_back, 1e-200) < 1e-6,
            "t({nu}) F⁻¹(1e-200) = {far}"
        );
        for u in [1e-12, 1e-3, 0.025, 0.3, 0.5, 0.7, 0.975, 1.0 - 1e-9] {
            let x = d.quantile(u);
            let back = d.cumulative_probability(x);
            assert!(
                relative_error(back, u) < 1e-12,
                "t({nu}) F(F⁻¹({u})) = {back}"
            );
        }
    }
}

#[test]
fn edges_and_invalid_degrees_of_freedom() {
    let d = StudentTDistribution::new(5.0).unwrap();
    assert_eq!(d.quantile(0.0), f64::NEG_INFINITY);
    assert_eq!(d.quantile(1.0), f64::INFINITY);
    assert_eq!(d.quantile(0.5), 0.0);
    assert!(d.quantile(f64::NAN).is_nan());
    assert!(d.quantile(1.5).is_nan());
    assert_eq!(d.two_sided_p_value(0.0), 1.0);
    for nu in [0.0, -1.0, f64::NAN] {
        assert!(StudentTDistribution::new(nu).is_err(), "ν {nu}");
    }
    let normal_limit = StudentTDistribution::new(f64::INFINITY).unwrap();
    assert_eq!(
        normal_limit.cumulative_probability(1.3),
        StandardNormalDistribution.cumulative_probability(1.3)
    );
}

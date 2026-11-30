use super::*;

/// Quantiles across the range and in both tails.
fn quantile_grid() -> impl Iterator<Item = f64> {
    (1..200).map(|i| i as f64 / 200.0).chain([
        MIN_QUANTILE,
        1e-9,
        1e-7,
        1e-3,
        0.999,
        1.0 - 1e-7,
        MAX_QUANTILE,
    ])
}

/// `x` is the exact quantile at `u` under `d`'s own CDF: `F(x) ≥ u` and `F(x − 1) < u`,
/// `u` clamped as the search clamps it,
/// and each read on the tail the search reads (the upper above ½, as `1 − F ≤ 1 − u`).
fn assert_exact_quantile<D: DiscreteCountDistribution>(d: &D, u: f64, what: &str) {
    let x = d.exact_quantile(u);
    let u = u.clamp(MIN_QUANTILE, MAX_QUANTILE);
    let reaches = |x: u64| {
        if u <= 0.5 {
            d.cumulative_probability(x) >= u
        } else {
            d.survival_probability(x) <= 1.0 - u
        }
    };
    assert!(
        reaches(x),
        "{what} u {u}: F({x}) = {} < u",
        d.cumulative_probability(x)
    );
    if x > 0 {
        let below = d.cumulative_probability(x - 1);
        assert!(!reaches(x - 1), "{what} u {u}: F({}) = {below} ≥ u", x - 1);
    }
}

/// `F(x)` by summing the pmf: the lower tail from 0, the upper from far out, each tail directly.
/// Exact to rounding, for moderate rates.
fn cdf_by_summing<D: DiscreteCountDistribution>(d: &D, x: u64, far: u64) -> f64 {
    let lower: f64 = (0..=x).map(|k| d.probability_mass(k)).sum();
    if lower < 0.5 {
        lower
    } else {
        1.0 - ((x + 1)..=far).map(|k| d.probability_mass(k)).sum::<f64>()
    }
}

/// Relative error in the smaller tail, `F` or `1 − F`.
fn tail_relative_error(got: f64, want: f64) -> f64 {
    let (g, w) = if want < 0.5 {
        (got, want)
    } else {
        (1.0 - got, 1.0 - want)
    };
    if w <= 1e-280 {
        g.abs()
    } else {
        ((g - w) / w).abs()
    }
}

/// The Poisson CDF against summing the pmf, in both tails,
/// on both sides of the quadrature's switch at `a = 100`.
#[test]
fn poisson_cdf_matches_summing_the_pmf_in_both_tails() {
    for rate in [0.5, 30.0, 98.5, 100.5, 1e3, 1e4] {
        let d = PoissonDistribution::new(rate).unwrap();
        let sd = f64::sqrt(rate);
        let far = (rate + 60.0 * sd + 60.0) as u64;
        let lo = (rate - 8.0 * sd).max(0.0) as u64;
        let hi = (rate + 8.0 * sd + 8.0) as u64;
        for x in (lo..=hi).step_by(((hi - lo) / 40).max(1) as usize) {
            let (got, want) = (d.cumulative_probability(x), cdf_by_summing(&d, x, far));
            let err = tail_relative_error(got, want);
            assert!(
                err < 1e-9,
                "Poisson({rate}) F({x}) = {got}, summed {want}: {err}"
            );
        }
    }
}

/// The negative binomial CDF against summing the pmf, small sizes included.
#[test]
fn negative_binomial_cdf_matches_summing_the_pmf_in_both_tails() {
    for (mean, size) in [
        (0.5, 0.05),
        (30.0, 0.3),
        (30.0, 2.0),
        (200.0, 20.0),
        (1e3, 5e3),
        // through the beta's quadrature (both parameters above 3000)
        (1e4, 5e3),
        (2e4, 1e5),
    ] {
        let d = NegativeBinomialDistribution::new(mean, size).unwrap();
        let sd = f64::sqrt(mean + mean * mean / size);
        let far = (mean + 400.0 * sd + 100.0) as u64;
        for x in [0, 1, 2, 5]
            .into_iter()
            .chain((1..=40).map(|i| (mean + sd * (i as f64 / 5.0 - 2.0)).max(0.0) as u64))
        {
            let (got, want) = (d.cumulative_probability(x), cdf_by_summing(&d, x, far));
            let err = tail_relative_error(got, want);
            assert!(
                err < 1e-8,
                "NB({mean}, {size}) F({x}) = {got}, summed {want}: {err}"
            );
        }
    }
}

#[test]
fn poisson_exact_quantile_at_every_rate() {
    for rate in [
        0.0, 1e-3, 0.3, 5.0, 80.0, 3000.0, 2.0e5, 9.0e7, 1.01e8, 1e9, 1e12,
    ] {
        let d = PoissonDistribution::new(rate).unwrap();
        for u in quantile_grid().chain([0.57279, 0.58746]) {
            assert_exact_quantile(&d, u, &format!("Poisson({rate})"));
        }
    }
}

/// Large rates sit where the normal approximation puts them.
#[test]
fn poisson_exact_quantile_at_large_rates_is_near_the_normal() {
    for rate in [1.01e8, 1e9, 1e12] {
        let sd = f64::sqrt(rate);
        for (u, z) in [(0.5, 0.0), (0.975, 1.959964), (0.025, -1.959964)] {
            let x = poisson_exact_quantile(u, rate).unwrap() as f64;
            assert!(
                (x - (rate + z * sd)).abs() < 2.0,
                "Poisson({rate}) at {u}: {x}"
            );
        }
    }
}

/// For small rates, the same counts as summing the pmf up from 0.
#[test]
fn poisson_exact_quantile_matches_the_walk_from_zero() {
    for rate in [0.05_f64, 1.0, 7.5, 40.0] {
        for u in quantile_grid() {
            let u_clamped = u.clamp(MIN_QUANTILE, MAX_QUANTILE);
            let (mut x, mut p) = (0u64, (-rate).exp());
            let mut f = p;
            while f < u_clamped {
                x += 1;
                p *= rate / x as f64;
                f += p;
            }
            let got = poisson_exact_quantile(u, rate).unwrap();
            assert_eq!(got, x, "rate {rate} u {u}");
        }
    }
}

#[test]
fn negative_binomial_exact_quantile_at_every_mean_and_size() {
    for size in [0.05, 0.3, 2.0, 20.0, 1e6, f64::INFINITY] {
        for mean in [0.0, 0.5, 30.0, 5000.0, 1e6] {
            let d = NegativeBinomialDistribution::new(mean, size).unwrap();
            for u in quantile_grid() {
                assert_exact_quantile(&d, u, &format!("NB({mean}, {size})"));
            }
        }
    }
}

/// A negative binomial with a very large size gives the Poisson's quantiles, monotone in `u`.
#[test]
fn negative_binomial_with_a_large_size_is_the_poisson() {
    let mut sorted: Vec<f64> = quantile_grid().collect();
    sorted.sort_by(f64::total_cmp);
    for size in [1e12, 1e14, 1e16, 1e20] {
        let mut last = 0;
        for &u in &sorted {
            let x = negative_binomial_exact_quantile(u, 10.0, size).unwrap();
            assert_eq!(
                x,
                poisson_exact_quantile(u, 10.0).unwrap(),
                "size {size} u {u}"
            );
            assert!(x >= last, "size {size} not monotone at u {u}");
            last = x;
        }
    }
}

/// Separated atoms (a rate-0 atom, a low and a very high one),
/// overlapping atoms and two atoms far apart, scaled up to 8000 times: where the start is far off,
/// the search brackets and bisects.
#[test]
fn poisson_mixture_exact_quantile_at_every_scale() {
    let separated =
        PoissonMixtureDistribution::new(&[0.0, 0.3, 2.0, 40.0], &[0.1, 0.4, 0.3, 0.2]).unwrap();
    let overlapping = PoissonMixtureDistribution::new(
        &(1..=50).map(|k| 0.01 * 1.2f64.powi(k)).collect::<Vec<_>>(),
        &[1.0; 50],
    )
    .unwrap();
    let far_apart = PoissonMixtureDistribution::new(&[1.0, 1e9], &[0.5, 0.5]).unwrap();
    for mix in [&separated, &overlapping, &far_apart] {
        for scale in [0.5, 1.0, 200.0, 8000.0] {
            let d = mix.with_rates_scaled_by(scale).unwrap();
            for u in quantile_grid() {
                assert_exact_quantile(&d, u, &format!("mixture scale {scale}"));
            }
        }
    }
}

/// The mixture at its own rates is the mixture scaled by 1.
#[test]
fn poisson_mixture_at_its_own_rates_is_scale_one() {
    let mix = PoissonMixtureDistribution::new(&[0.0, 3.0, 300.0], &[0.2, 0.5, 0.3]).unwrap();
    let scaled = mix.with_rates_scaled_by(1.0).unwrap();
    for u in quantile_grid() {
        assert_eq!(mix.exact_quantile(u), scaled.exact_quantile(u));
    }
}

/// A distribution with no start of its own (the default, 0) still gets the exact quantile:
/// the search gallops and bisects.
#[test]
fn exact_quantile_without_an_approximate_start() {
    struct PoissonWithoutStart(PoissonDistribution);
    impl DiscreteCountDistribution for PoissonWithoutStart {
        fn cumulative_probability(&self, x: u64) -> f64 {
            self.0.cumulative_probability(x)
        }
        fn probability_mass(&self, x: u64) -> f64 {
            self.0.probability_mass(x)
        }
    }
    for rate in [0.5, 50.0, 5000.0] {
        let d = PoissonWithoutStart(PoissonDistribution::new(rate).unwrap());
        for u in quantile_grid() {
            let want = poisson_exact_quantile(u, rate).unwrap();
            assert_eq!(d.exact_quantile(u), want, "rate {rate} u {u}");
        }
    }
}

#[test]
fn exact_quantile_of_zero_or_nan_is_zero_and_tiny_u_is_clamped() {
    let d = PoissonDistribution::new(1e4).unwrap();
    assert_eq!(d.exact_quantile(0.0), 0);
    assert_eq!(d.exact_quantile(-1.0), 0);
    assert_eq!(d.exact_quantile(f64::NAN), 0);
    assert_eq!(d.exact_quantile(1e-40), d.exact_quantile(MIN_QUANTILE));
    assert_eq!(d.exact_quantile(1.0), d.exact_quantile(MAX_QUANTILE));
}

#[test]
fn parameters_outside_their_domain_are_refused() {
    for rate in [f64::NAN, -1.0, f64::INFINITY, 1e20] {
        assert!(PoissonDistribution::new(rate).is_err(), "rate {rate}");
    }
    for (mean, size) in [
        (f64::NAN, 2.0),
        (-1.0, 2.0),
        (5.0, 0.0),
        (5.0, -2.0),
        (5.0, f64::NAN),
    ] {
        let refused = NegativeBinomialDistribution::new(mean, size).is_err();
        assert!(refused, "NB({mean}, {size})");
    }
    assert!(NegativeBinomialDistribution::new(5.0, f64::INFINITY).is_ok());
    assert!(PoissonMixtureDistribution::new(&[], &[]).is_err());
    assert!(PoissonMixtureDistribution::new(&[1.0, 2.0], &[0.0, 0.0]).is_err());
    assert!(PoissonMixtureDistribution::new(&[1.0, 2.0], &[1.0, -1.0]).is_err());
    assert!(PoissonMixtureDistribution::new(&[1.0, -2.0], &[1.0, 1.0]).is_err());
    assert!(PoissonMixtureDistribution::new(&[1.0], &[1.0, 1.0]).is_err());
    let mix = PoissonMixtureDistribution::new(&[1.0, 2.0], &[1.0, 1.0]).unwrap();
    for scale in [f64::NAN, -1.0, f64::INFINITY, 1e30] {
        assert!(mix.with_rates_scaled_by(scale).is_err(), "scale {scale}");
    }
}

const POISSON_REFERENCE: [(f64, f64, f64, f64, f64); 14] = [
    // (rate, x, F(x), 1 - F(x), P(X = x)), mpmath at 50 digits
    (
        0.5,
        0.0,
        0.6065306597126334,
        0.3934693402873666,
        0.6065306597126334,
    ),
    (
        0.5,
        3.0,
        0.9982483774437092,
        0.0017516225562908237,
        0.012636055410679864,
    ),
    (
        30.0,
        10.0,
        2.2348775738450595e-05,
        0.9999776512242615,
        1.5227024875635016e-05,
    ),
    (
        30.0,
        50.0,
        0.9997019870181733,
        0.00029801298182676876,
        0.0002208784807212655,
    ),
    (
        98.5,
        60.0,
        1.9976911998461535e-05,
        0.9999800230880015,
        8.090819509195377e-06,
    ),
    (
        100.5,
        140.0,
        0.9999207011639264,
        7.929883607361691e-05,
        3.369327494606448e-05,
    ),
    (
        10000.0,
        9500.0,
        2.3793771979994753e-07,
        0.9999997620622803,
        1.2318370376821462e-08,
    ),
    (
        10000.0,
        10400.0,
        0.9999655943430839,
        3.4405656916171295e-05,
        1.4569812748085031e-06,
    ),
    (
        100000000.0,
        99970000.0,
        0.0013495286998510588,
        0.998650471300149,
        4.430518853727203e-07,
    ),
    (
        100000000.0,
        100020000.0,
        0.9772498681417957,
        0.02275013185820426,
        5.399276601712068e-06,
    ),
    (
        1000000000000.0,
        1000000000000.0,
        0.5000002659615203,
        0.49999973403847975,
        3.9894228040139945e-07,
    ),
    (
        1000000000000.0,
        999998000000.0,
        0.02275013194817021,
        0.9772498680518298,
        5.3990948516179714e-08,
    ),
    (
        1000000000000000.0,
        1000000000000000.0,
        0.5000000084104418,
        0.49999999158955827,
        1.2615662610100799e-08,
    ),
    (
        1000000000000000.0,
        999999968377224.0,
        0.1586552623613061,
        0.8413447376386939,
        7.651786391863216e-09,
    ),
];

const NEGATIVE_BINOMIAL_REFERENCE: [(f64, f64, f64, f64, f64, f64); 12] = [
    // (mean, size, x, F(x), 1 - F(x), P(X = x)), mpmath at 50 digits:
    // F by summing the masses up to x = 2e5,
    // past it by quadrature of the beta density over the tail on x's side,
    // to 400 standard deviations or 800 times 1/b,
    // whichever is farther (a size below 1 decays on the scale 1/b, not the standard deviation)
    (
        0.5,
        0.05,
        0.0,
        0.8870137779069569,
        0.11298622209304311,
        0.8870137779069569,
    ),
    (
        0.5,
        0.05,
        5.0,
        0.972917734604895,
        0.027082265395105058,
        0.00610174032117148,
    ),
    (
        30.0,
        0.3,
        100.0,
        0.91585929156399,
        0.08414070843600997,
        0.0012308662838402622,
    ),
    (
        1000.0,
        0.1,
        10.0,
        0.5296107963324174,
        0.47038920366758263,
        0.005238906566823276,
    ),
    (
        10000.0,
        0.05,
        100000.0,
        0.9713174539936766,
        0.028682546006323317,
        3.0090800126502746e-07,
    ),
    (
        10000.0,
        5000.0,
        10000.0,
        0.5030710221395924,
        0.49692897786040763,
        0.002303249543965743,
    ),
    (
        20000.0,
        100000.0,
        19500.0,
        0.0006006526544151738,
        0.9993993473455848,
        1.3582494459391764e-05,
    ),
    (
        1000000000000.0,
        2.0,
        500000000000.0,
        0.26424111765785113,
        0.7357588823421489,
        7.357588823421489e-13,
    ),
    (
        1000000000000.0,
        2.0,
        3000000000000.0,
        0.9826487347632908,
        0.017351265236709126,
        2.974502612006571e-14,
    ),
    (
        100.0,
        990000000000.0,
        100.0,
        0.5265621985299984,
        0.47343780147000153,
        0.03986099680713395,
    ),
    (
        100000000.0,
        9e+17,
        100000000.0,
        0.5000265961519927,
        0.4999734038480072,
        3.989422800468173e-05,
    ),
    (
        1000000000.0,
        0.001,
        10000000000000.0,
        0.9999999958306922,
        4.169307817210748e-09,
        4.553082352284766e-21,
    ),
];

/// Relative error, or absolute below `1e-300`.
fn relative_error(got: f64, want: f64) -> f64 {
    if want.abs() < 1e-300 {
        got.abs()
    } else {
        ((got - want) / want).abs()
    }
}

/// Both CDF tails and the mass against mpmath at 50 digits, from rate 0.5 to 1e15:
/// each tail to 1e-10 relative where it is above 1e-280, the mass to 1e-10.
#[test]
fn poisson_tails_and_mass_match_mpmath() {
    for (rate, x, lower, upper, mass) in POISSON_REFERENCE {
        let d = PoissonDistribution::new(rate).unwrap();
        let x = x as u64;
        let checks = [
            ("F", d.cumulative_probability(x), lower),
            ("1 - F", d.survival_probability(x), upper),
            ("P", d.probability_mass(x), mass),
        ];
        for (what, got, want) in checks {
            let err = relative_error(got, want);
            assert!(
                err < 1e-10,
                "Poisson({rate}) {what}({x}) = {got}, mpmath {want}: {err}"
            );
        }
    }
}

/// Both CDF tails and the mass against mpmath,
/// from sizes 0.001 to 9e17 and means 0.5 to 1e12 (NB(1e15, 2), whose quantiles pass 2^53, is
/// refused instead: see the test below).
#[test]
fn negative_binomial_tails_and_mass_match_mpmath() {
    for (mean, size, x, lower, upper, mass) in NEGATIVE_BINOMIAL_REFERENCE {
        let d = NegativeBinomialDistribution::new(mean, size).unwrap();
        let x = x as u64;
        let checks = [
            ("F", d.cumulative_probability(x), lower),
            ("1 - F", d.survival_probability(x), upper),
            ("P", d.probability_mass(x), mass),
        ];
        for (what, got, want) in checks {
            let err = relative_error(got, want);
            assert!(
                err < 1e-9,
                "NB({mean}, {size}) {what}({x}) = {got}, mpmath {want}: {err}"
            );
        }
    }
}

/// A negative binomial whose quantiles pass 2^53, or whose `p` underflows, is refused when built,
/// not a panic in the search.
#[test]
fn negative_binomials_with_quantiles_past_max_count_are_refused() {
    assert!(NegativeBinomialDistribution::new(1e15, 2.0).is_err());
    assert!(NegativeBinomialDistribution::new(5.0, 5e-324).is_err());
    assert!(NegativeBinomialDistribution::new(1e12, 2.0).is_ok());
}

/// 100,000 equal weights sum to a little under 1, yet the CDF reaches every quantile:
/// the upper tail is summed directly.
#[test]
fn a_mixture_of_many_atoms_reaches_every_quantile() {
    let rates: Vec<f64> = (0..100_000)
        .map(|k| 1.0 + 9.0 * k as f64 / 99_999.0)
        .collect();
    let mix = PoissonMixtureDistribution::new(&rates, &vec![1.0; 100_000]).unwrap();
    for u in [0.5, 1.0 - 1e-9, 1.0] {
        assert_exact_quantile(&mix, u, "100,000 atoms");
    }
}

/// Weights each finite but overflowing when summed are normalized, not zeroed.
#[test]
fn mixture_weights_that_overflow_when_summed_are_normalized() {
    let mix = PoissonMixtureDistribution::new(&[1.0, 5.0], &[1e308, 1e308]).unwrap();
    let even = PoissonMixtureDistribution::new(&[1.0, 5.0], &[1.0, 1.0]).unwrap();
    for u in quantile_grid() {
        assert_eq!(mix.exact_quantile(u), even.exact_quantile(u), "u {u}");
    }
}

/// Many quantiles of one distribution at once are each the single one.
#[test]
fn exact_quantiles_are_each_the_exact_quantile() {
    let d = NegativeBinomialDistribution::new(300.0, 2.0).unwrap();
    let us: Vec<f64> = quantile_grid().collect();
    let many = d.exact_quantiles(&us);
    for (&u, &x) in us.iter().zip(&many) {
        assert_eq!(x, d.exact_quantile(u), "u {u}");
    }
}

const POISSON_NEAR_THE_RATE_REFERENCE: [(f64, f64, f64, f64); 25] = [
    // (rate, x within half a standard deviation of it, F(x), 1 - F(x)), mpmath at 50 digits
    (150.5, 144.0, 0.3160761646630197, 0.6839238353369803),
    (150.5, 148.0, 0.4404753528547529, 0.5595246471452471),
    (150.5, 150.0, 0.50542398791677, 0.49457601208323),
    (150.5, 154.0, 0.6323800495835362, 0.3676199504164638),
    (150.5, 156.0, 0.6912489667117953, 0.3087510332882047),
    (1000.0, 984.0, 0.31343299489829035, 0.6865670051017096),
    (1000.0, 993.0, 0.4205469249222995, 0.5794530750777005),
    (1000.0, 1000.0, 0.508409367168506, 0.491590632831494),
    (1000.0, 1009.0, 0.6198951252329427, 0.3801048747670573),
    (1000.0, 1015.0, 0.6894007474916508, 0.31059925250834924),
    (10000.0, 9950.0, 0.31074449807411925, 0.6892555019258807),
    (10000.0, 9979.0, 0.41941008809870894, 0.5805899119012911),
    (10000.0, 10000.0, 0.5026595812190077, 0.4973404187809924),
    (10000.0, 10029.0, 0.616583885636685, 0.383416114363315),
    (10000.0, 10050.0, 0.693656310085737, 0.306343689914263),
    (1000000.0, 999500.0, 0.30875764510482173, 0.6912423548951783),
    (1000000.0, 999799.0, 0.42060732948446716, 0.5793926705155329),
    (
        1000000.0,
        1000000.0,
        0.5002659614862837,
        0.49973403851371634,
    ),
    (1000000.0, 1000299.0, 0.6177785817625894, 0.3822214182374106),
    (
        1000000.0,
        1000500.0,
        0.6916824365452102,
        0.30831756345478983,
    ),
    (
        1000000000.0,
        999984188.0,
        0.3085376868033214,
        0.6914623131966786,
    ),
    (
        1000000000.0,
        999993675.0,
        0.4207429531863327,
        0.5792570468136673,
    ),
    (
        1000000000.0,
        1000000000.0,
        0.5000084104417389,
        0.499991589558261,
    ),
    (
        1000000000.0,
        1000009486.0,
        0.6179092354542011,
        0.38209076454579893,
    ),
    (
        1000000000.0,
        1000015811.0,
        0.6914650964994492,
        0.3085349035005508,
    ),
];

/// The Poisson's tails within half a standard deviation of the rate,
/// where the quadrature's integrand is widest, against mpmath: to `1e-13` absolute.
#[test]
fn poisson_tails_near_the_rate_match_mpmath() {
    for (rate, x, lower, upper) in POISSON_NEAR_THE_RATE_REFERENCE {
        let d = PoissonDistribution::new(rate).unwrap();
        let x = x as u64;
        let (f, s) = (d.cumulative_probability(x), d.survival_probability(x));
        assert!(
            (f - lower).abs() < 1e-13,
            "Poisson({rate}) F({x}) = {f}, mpmath {lower}"
        );
        assert!(
            (s - upper).abs() < 1e-13,
            "Poisson({rate}) 1 - F({x}) = {s}, mpmath {upper}"
        );
    }
}

/// The negative binomial's mass at small counts against a size far above them (its Poisson-form
/// shortcut, `k < 1e-10 r`), against mpmath.
#[test]
fn negative_binomial_mass_at_small_counts_matches_mpmath() {
    for (mean, size, k, mass) in [
        (700.0, 1e12, 50.0, 5.830286381928248e-227),
        (100.0, 2e10, 1.0, 3.720076887439559e-42),
        (100.0, 2e10, 0.0, 3.720076906039943e-44),
    ] {
        let got = NegativeBinomialDistribution::new(mean, size)
            .unwrap()
            .probability_mass(k as u64);
        let err = relative_error(got, mass);
        assert!(
            err < 1e-10,
            "NB({mean}, {size}) P({k}) = {got}, mpmath {mass}: {err}"
        );
    }
}

/// Below a mean of 30 the Poisson and negative binomial walk up from 0:
/// the walk's count is the search's on every quantile of the grid,
/// and the exact quantile under the CDF.
#[test]
fn the_walk_from_zero_gives_the_searchs_counts() {
    for mean in [0.0, 1e-3, 0.3, 2.0, 7.5, 29.9] {
        let poisson = PoissonDistribution::new(mean).unwrap();
        for u in quantile_grid() {
            assert_eq!(
                poisson.exact_quantile(u),
                exact_quantile_search(&poisson, u),
                "Poisson({mean}) u {u}"
            );
        }
        for size in [0.05, 0.5, 2.0, 100.0] {
            let nb = NegativeBinomialDistribution::new(mean, size).unwrap();
            for u in quantile_grid() {
                assert_exact_quantile(&nb, u, &format!("NB({mean}, {size})"));
            }
        }
    }
}

#[cfg(feature = "matrix")]
mod elementwise {
    use super::super::ops::ElementwiseExactCountQuantileOps;
    use super::*;

    fn quantiles_and_rates() -> (Vec<f64>, Vec<f64>) {
        let u: Vec<f64> = (0..12).map(|k| (k as f64 + 0.5) / 12.0).collect();
        let r: Vec<f64> = (0..12).map(|k| 0.1 * 4f64.powi(k % 6)).collect();
        (u, r)
    }

    fn poisson(u: f64, rate: f64) -> f64 {
        poisson_exact_quantile(u, rate).unwrap() as f64
    }

    #[test]
    fn dmatrix_entries_are_the_scalar_quantiles() {
        let (u, r) = quantiles_and_rates();
        let u = nalgebra::DMatrix::from_vec(3, 4, u);
        let r = nalgebra::DMatrix::from_vec(3, 4, r);
        let x = nalgebra::DMatrix::elementwise_poisson_exact_quantile(&u, &r).unwrap();
        for i in 0..3 {
            for j in 0..4 {
                assert_eq!(x[(i, j)], poisson(u[(i, j)], r[(i, j)]));
            }
        }
        let nb =
            nalgebra::DMatrix::elementwise_negative_binomial_exact_quantile(&u, &r, 2.0).unwrap();
        let want = negative_binomial_exact_quantile(u[(2, 3)], r[(2, 3)], 2.0).unwrap();
        assert_eq!(nb[(2, 3)], want as f64);
        let bad_shape = nalgebra::DMatrix::<f64>::zeros(4, 3);
        assert!(nalgebra::DMatrix::elementwise_poisson_exact_quantile(&u, &bad_shape).is_err());
    }

    /// A NaN or negative rate, or a size of 0, is an error, not a hang.
    #[test]
    fn invalid_parameters_in_a_matrix_are_an_error() {
        let (u, r) = quantiles_and_rates();
        let u = nalgebra::DMatrix::from_vec(3, 4, u);
        for bad in [f64::NAN, -1.0] {
            let mut r = nalgebra::DMatrix::from_vec(3, 4, r.clone());
            r[(1, 2)] = bad;
            assert!(nalgebra::DMatrix::elementwise_poisson_exact_quantile(&u, &r).is_err());
        }
        let r = nalgebra::DMatrix::from_vec(3, 4, r);
        let nb = nalgebra::DMatrix::elementwise_negative_binomial_exact_quantile(&u, &r, 0.0);
        assert!(nb.is_err());
    }

    /// f32 and f16 matrices hold the same counts, as far as the type holds them exactly.
    #[test]
    fn f32_and_f16_matrices_hold_the_counts() {
        let (u, r) = quantiles_and_rates();
        let u32m = nalgebra::DMatrix::from_vec(3, 4, u.iter().map(|&v| v as f32).collect());
        let r32m = nalgebra::DMatrix::from_vec(3, 4, r.iter().map(|&v| v as f32).collect());
        let x32 = nalgebra::DMatrix::elementwise_poisson_exact_quantile(&u32m, &r32m).unwrap();
        for k in 0..12 {
            let want = poisson(u32m[k] as f64, r32m[k] as f64);
            assert_eq!(x32[k] as f64, want, "f32 entry {k}");
        }

        use half::f16;
        let to_f16 = |v: &[f64]| v.iter().map(|&x| f16::from_f64(x)).collect::<Vec<_>>();
        let u16m = nalgebra::DMatrix::from_vec(3, 4, to_f16(&u));
        let r16m = nalgebra::DMatrix::from_vec(3, 4, to_f16(&r));
        let x16 = nalgebra::DMatrix::elementwise_poisson_exact_quantile(&u16m, &r16m).unwrap();
        for k in 0..12 {
            let exact = poisson(u16m[k].to_f64(), r16m[k].to_f64());
            let want = f16::from_f64(exact).to_f64();
            assert_eq!(x16[k].to_f64(), want, "f16 entry {k}");
        }
    }

    #[cfg(feature = "ndarray")]
    #[test]
    fn array2_entries_are_the_scalar_quantiles() {
        let (u, r) = quantiles_and_rates();
        let u = ndarray::Array2::from_shape_vec((3, 4), u).unwrap();
        let r = ndarray::Array2::from_shape_vec((3, 4), r).unwrap();
        let x = ndarray::Array2::elementwise_poisson_exact_quantile(&u, &r).unwrap();
        for ((i, j), &v) in x.indexed_iter() {
            assert_eq!(v, poisson(u[(i, j)], r[(i, j)]));
        }
    }

    #[cfg(feature = "tensor")]
    #[test]
    fn tensor_entries_are_the_scalar_quantiles_in_f32_and_f16() {
        use candle_core::{DType, Device, Tensor};
        let (u, r) = quantiles_and_rates();
        let tensor = |v: &[f64]| {
            let v: Vec<f32> = v.iter().map(|&x| x as f32).collect();
            Tensor::from_vec(v, (3, 4), &Device::Cpu).unwrap()
        };
        let (ut, rt) = (tensor(&u), tensor(&r));
        let x = Tensor::elementwise_poisson_exact_quantile(&ut, &rt).unwrap();
        assert_eq!(x.dtype(), DType::F32);
        let x = x.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        for (k, &got) in x.iter().enumerate() {
            let want = poisson(u[k] as f32 as f64, r[k] as f32 as f64);
            assert_eq!(got as f64, want, "f32 entry {k}");
        }

        let half = |t: &Tensor| t.to_dtype(DType::F16).unwrap();
        let (u16, r16) = (half(&ut), half(&rt));
        let x16 = Tensor::elementwise_poisson_exact_quantile(&u16, &r16).unwrap();
        assert_eq!(x16.dtype(), DType::F16);
        let values = |t: &Tensor| t.flatten_all().unwrap().to_vec1::<half::f16>().unwrap();
        let (x16, u16, r16) = (values(&x16), values(&u16), values(&r16));
        for k in 0..12 {
            let exact = poisson(u16[k].to_f64(), r16[k].to_f64());
            let want = half::f16::from_f64(exact).to_f64();
            assert_eq!(x16[k].to_f64(), want, "f16 entry {k}");
        }
    }
}

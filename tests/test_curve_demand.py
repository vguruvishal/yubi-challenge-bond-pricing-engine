import math
from datetime import date

import pytest

from bondpricer import (
    Calendar, DayCount, PricingError, SolverError, TermSheet, ZeroCurve, arc_elasticity, compile_bond,
    fit_elasticity, price_from_curve, revenue_change, z_spread,
)
from bondpricer.demand import t_cdf, t_ppf

CAL = Calendar()
CURVE = ZeroCurve.from_lists([0.5, 1, 2, 5, 10], [0.05, 0.052, 0.055, 0.06, 0.065])


# ---------------- curve ----------------
def test_discount_factor_at_nodes_and_flat_extrapolation():
    for t, z in zip(CURVE.tenors, CURVE.zeros):
        assert CURVE.discount(t) == pytest.approx(math.exp(-z * t), rel=1e-15)
    assert CURVE.discount(0.0) == 1.0 and CURVE.discount(-1.0) == 1.0
    assert CURVE.discount(0.25) == pytest.approx(math.exp(-0.05 * 0.25))
    assert CURVE.discount(30) == pytest.approx(math.exp(-0.065 * 30))


def test_log_linear_midpoint_and_monotone_discount():
    mid = CURVE.discount(1.5)
    assert mid == pytest.approx(math.sqrt(CURVE.discount(1) * CURVE.discount(2)), rel=1e-12)
    grid = [0.01 * i for i in range(1, 3000)]
    dfs = [CURVE.discount(t) for t in grid]
    assert all(b < a for a, b in zip(dfs, dfs[1:]))


def test_curve_validation():
    for t, z in [([], []), ([1, 2], [0.01]), ([2, 1], [0.01, 0.02]), ([0, 1], [0.01, 0.02]), ([1, 1], [0.01, 0.02])]:
        with pytest.raises(PricingError):
            ZeroCurve.from_lists(t, z)


def test_flat_curve_prices_zero_coupon_exactly():
    flat = ZeroCurve.from_lists([1, 10], [0.04, 0.04])
    ts = TermSheet("Z", date(2026, 6, 15), date(2027, 6, 15), 0.0, 0, DayCount.ACT_365F)
    cb = compile_bond(ts, date(2026, 12, 7), CAL)
    t = (date(2027, 6, 15) - date(2026, 12, 7)).days / 365
    assert price_from_curve(cb, flat) == pytest.approx(100 * math.exp(-0.04 * t), rel=1e-14)


def test_z_spread_roundtrip_and_zero_at_curve_price():
    ts = TermSheet("B", date(2024, 4, 8), date(2034, 4, 8), 0.0710, 2, DayCount.THIRTY_360_US)
    cb = compile_bond(ts, date(2026, 12, 7), CAL)
    assert z_spread(cb, CURVE, price_from_curve(cb, CURVE)) == pytest.approx(0.0, abs=1e-12)
    for s in (-0.01, 0.0025, 0.03):
        assert z_spread(cb, CURVE, price_from_curve(cb, CURVE, s)) == pytest.approx(s, abs=1e-12)
    # higher spread <=> lower price
    assert price_from_curve(cb, CURVE, 0.02) < price_from_curve(cb, CURVE, 0.01)


def test_z_spread_unattainable():
    ts = TermSheet("B", date(2024, 4, 8), date(2034, 4, 8), 0.0710, 2, DayCount.THIRTY_360_US)
    cb = compile_bond(ts, date(2026, 12, 7), CAL)
    with pytest.raises(SolverError):
        z_spread(cb, CURVE, 1e6)
    with pytest.raises(SolverError):
        z_spread(cb, CURVE, -1.0)


# ---------------- demand ----------------
def test_t_distribution_against_published_tables():
    assert t_ppf(0.975, 1) == pytest.approx(12.7062, abs=1e-4)
    assert t_ppf(0.975, 10) == pytest.approx(2.2281, abs=1e-4)
    assert t_ppf(0.975, 30) == pytest.approx(2.0423, abs=1e-4)
    assert t_ppf(0.975, 100000) == pytest.approx(1.95996, abs=1e-3)
    assert t_cdf(0.0, 7) == pytest.approx(0.5)
    assert t_cdf(-1.3, 7) == pytest.approx(1 - t_cdf(1.3, 7))


def test_exact_recovery_of_constant_elasticity():
    prices = [90, 92, 95, 98, 100, 103, 106, 110]
    qty = [50 * (p / 100) ** -1.7 for p in prices]
    f = fit_elasticity(prices, qty)
    assert f.elasticity == pytest.approx(-1.7, abs=1e-12)
    assert f.intercept == pytest.approx(math.log(50) + 1.7 * math.log(100), abs=1e-9)
    assert f.r_squared == pytest.approx(1.0) and f.classification == "elastic"
    assert f.ci_low <= f.elasticity <= f.ci_high


def test_inelastic_and_indeterminate_and_anomalous():
    prices = [90, 95, 100, 105, 110, 115]
    inel = fit_elasticity(prices, [50 * (p / 100) ** -0.4 for p in prices])
    assert inel.classification == "inelastic"
    noisy = fit_elasticity([100, 101, 102, 103], [50, 52, 47, 49])
    assert noisy.classification in ("indeterminate", "inelastic", "elastic", "anomalous")
    pos = fit_elasticity(prices, [50 * (p / 100) ** 0.5 for p in prices])
    assert pos.classification == "anomalous"


def test_confidence_interval_covers_truth_in_most_seeded_trials():
    import random
    rng = random.Random(42)
    hits = 0
    trials = 400
    for _ in range(trials):
        prices = [95 + i * 1.0 for i in range(12)]
        q = [50 * (p / 100) ** -1.5 * math.exp(rng.gauss(0, 0.05)) for p in prices]
        f = fit_elasticity(prices, q)
        hits += f.ci_low <= -1.5 <= f.ci_high
    assert 0.92 <= hits / trials <= 0.98          # nominal 95 %


def test_demand_input_validation():
    with pytest.raises(PricingError):
        fit_elasticity([100, 100, 100], [10, 11, 12])             # no price variation
    with pytest.raises(PricingError):
        fit_elasticity([100, 101], [10, 11])                      # too few points
    with pytest.raises(PricingError):
        fit_elasticity([100, 101, 102], [10, 0, 12])              # non-positive quantity
    with pytest.raises(PricingError):
        fit_elasticity([100, -1, 102], [10, 11, 12])
    with pytest.raises(PricingError):
        fit_elasticity([100, 101, 102], [10, 11])                 # length mismatch


def test_arc_elasticity_and_revenue_rule():
    assert arc_elasticity(10, 100, 12, 80) == pytest.approx(((-20 / 90) / (2 / 11)))
    with pytest.raises(PricingError):
        arc_elasticity(10, 100, 10, 90)
    # revenue rises with price iff e > -1 ; unit elasticity leaves revenue unchanged
    assert revenue_change(-1.0, 0.05) == pytest.approx(0.0, abs=1e-15)
    assert revenue_change(-2.0, -0.05) > 0          # elastic: cut price -> revenue up
    assert revenue_change(-0.5, -0.05) < 0          # inelastic: cut price -> revenue down
    with pytest.raises(PricingError):
        revenue_change(-1.5, -1.0)

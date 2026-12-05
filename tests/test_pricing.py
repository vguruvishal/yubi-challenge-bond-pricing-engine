import random
from datetime import date
from decimal import Decimal, getcontext

import pytest

from bondpricer import (
    BusinessDayConvention as B, Calendar, DayCount, MaturedError, PricingError, SolverError,
    TermSheet, analytics, clean_price, compile_bond, dirty_price, yield_from_clean, yield_from_dirty,
)
from conftest import SETTLE, make_bond

CAL = Calendar()


def test_textbook_price_five_year_six_percent_at_five():
    cb = compile_bond(make_bond(), date(2025, 1, 15), CAL)
    assert dirty_price(cb, 0.05) == pytest.approx(104.3760, abs=5e-5)
    assert cb.accrued == 0.0 and cb.times[0] == 1.0


def test_par_at_coupon_on_coupon_date():
    for freq in (1, 2, 4, 12):
        ts = make_bond(coupon=0.07, freq=freq, dc=DayCount.THIRTY_360_US)
        cb = compile_bond(ts, date(2025, 1, 15), CAL)
        assert dirty_price(cb, 0.07) == pytest.approx(100.0, abs=1e-10)


def test_accrued_mid_period_30_360():
    cb = compile_bond(make_bond(), date(2025, 4, 15), CAL)
    assert cb.accrued == pytest.approx(1.5)                      # 90/180 of a 3.00 coupon
    assert cb.times[0] == pytest.approx(0.5)
    assert clean_price(cb, 0.06) == pytest.approx(dirty_price(cb, 0.06) - 1.5)


def test_accrued_act_act_icma_hand_value():
    ts = TermSheet("SDL", date(2024, 8, 15), date(2031, 8, 15), 0.0725, 2, DayCount.ACT_ACT_ICMA)
    cb = compile_bond(ts, SETTLE, CAL)
    assert cb.accrued == pytest.approx(3.625 * 114 / 184, abs=1e-12)


def test_settlement_on_coupon_date_has_zero_accrual_and_full_period():
    cb = compile_bond(make_bond(), date(2026, 1, 15), CAL)
    assert cb.accrued == 0.0 and cb.times[0] == 1.0


def test_settlement_in_payment_lag_pays_full_coupon_next_pay_date():
    # coupon date 2026-12-26 is a Saturday -> paid Monday 12-28; settle Sunday 12-27
    ts = TermSheet("LAG", date(2025, 12, 26), date(2028, 12, 26), 0.06, 2, DayCount.THIRTY_360_US)
    cb = compile_bond(ts, date(2026, 12, 27), CAL)
    assert cb.pay_dates[0] == date(2026, 12, 28)
    assert cb.accrued == pytest.approx(3.0)                      # whole coupon accrued
    assert cb.times[0] == 0.0
    assert dirty_price(cb, 0.06) - cb.accrued == pytest.approx(clean_price(cb, 0.06))


def test_zero_coupon_closed_form_and_yield_freq():
    ts = TermSheet("Z", date(2026, 6, 15), date(2027, 6, 15), 0.0, 0, DayCount.ACT_365F)
    cb = compile_bond(ts, SETTLE, CAL)
    yf = (date(2027, 6, 15) - SETTLE).days / 365
    assert dirty_price(cb, 0.07) == pytest.approx(100 / 1.07 ** yf, rel=1e-14)
    assert cb.accrued == 0.0
    ts2 = TermSheet("Z2", date(2026, 6, 15), date(2027, 6, 15), 0.0, 0, DayCount.ACT_365F, yield_freq=4)
    cb2 = compile_bond(ts2, SETTLE, CAL)
    assert dirty_price(cb2, 0.07) == pytest.approx(100 / (1 + 0.07 / 4) ** (4 * yf), rel=1e-14)


def test_price_strictly_decreasing_and_convex_in_yield(synthetic_compiled):
    ys = [-0.02 + 0.005 * i for i in range(60)]
    for cb in synthetic_compiled[:60]:
        p = [dirty_price(cb, y) for y in ys]
        d1 = [b - a for a, b in zip(p, p[1:])]
        assert all(d < 0 for d in d1)
        assert all(b > a - 1e-9 for a, b in zip(d1, d1[1:]))     # second difference >= 0


def test_yield_price_roundtrip_300_random_bonds(synthetic_compiled):
    rng = random.Random(1)
    for cb in synthetic_compiled:
        y = rng.uniform(-0.01, 0.20)
        back = yield_from_dirty(cb, dirty_price(cb, y))
        assert back == pytest.approx(y, abs=1e-9)


def test_clean_roundtrip():
    cb = compile_bond(make_bond(), date(2025, 4, 15), CAL)
    y = yield_from_clean(cb, 99.5)
    assert clean_price(cb, y) == pytest.approx(99.5, abs=1e-10)


def test_risk_matches_finite_differences(synthetic_compiled):
    h = 1e-5
    for cb in synthetic_compiled[:80]:
        y = 0.07
        a = analytics(cb, y)
        up, dn, mid = dirty_price(cb, y + h), dirty_price(cb, y - h), dirty_price(cb, y)
        assert a.modified == pytest.approx(-(up - dn) / (2 * h) / mid, rel=1e-6)
        assert a.convexity == pytest.approx((up - 2 * mid + dn) / h ** 2 / mid, rel=1e-4)
        assert a.dv01 == pytest.approx(-(up - dn) / (2 * h) * 1e-4, rel=1e-6)
        assert a.macaulay == pytest.approx(a.modified * (1 + y / cb.comp_freq), rel=1e-13)
        assert a.dirty == pytest.approx(mid, rel=1e-14)


def test_zero_coupon_duration_is_maturity():
    ts = TermSheet("Z", date(2026, 6, 15), date(2027, 6, 15), 0.0, 0, DayCount.ACT_365F)
    cb = compile_bond(ts, SETTLE, CAL)
    assert analytics(cb, 0.07).macaulay == pytest.approx((date(2027, 6, 15) - SETTLE).days / 365)


def test_decimal_reference_parity_200_random_bonds(synthetic_compiled):
    """Arithmetic cross-check: float64 sum vs 60-digit Decimal on identical cash flows."""
    getcontext().prec = 60
    rng = random.Random(2)
    for cb in synthetic_compiled[:200]:
        y = rng.uniform(0.0, 0.15)
        x = Decimal(1) + Decimal(y) / Decimal(cb.comp_freq)
        ref = sum(Decimal(a) * x ** (-Decimal(t)) for a, t in zip(cb.amounts, cb.times))
        assert abs(Decimal(dirty_price(cb, y)) - ref) < Decimal("1e-9")


def test_negative_yield_and_deep_discount_solvable():
    cb = compile_bond(make_bond(coupon=0.01), date(2025, 1, 15), CAL)
    # total undiscounted cash is 105, so any price above 105 needs a negative yield
    y = yield_from_dirty(cb, 108.0)
    assert y < 0 and dirty_price(cb, y) == pytest.approx(108.0, abs=1e-9)
    y0 = yield_from_dirty(cb, 103.0)
    assert 0 < y0 < 0.01
    y2 = yield_from_dirty(cb, 40.0)
    assert y2 > 0.1 and dirty_price(cb, y2) == pytest.approx(40.0, abs=1e-9)


def test_matured_and_pre_issue_rejected():
    ts = make_bond()
    with pytest.raises(MaturedError):
        compile_bond(ts, date(2030, 1, 15), CAL)                 # on maturity
    with pytest.raises(MaturedError):
        compile_bond(ts, date(2031, 1, 1), CAL)
    with pytest.raises(PricingError):
        compile_bond(ts, date(2024, 12, 31), CAL)                # before issue


def test_last_day_before_maturity_prices_near_final_flows():
    cb = compile_bond(make_bond(), date(2030, 1, 14), CAL)
    assert len(cb.amounts) == 1
    # 1 day (30/360) of a 180-day period at 6 % p.a. compounded semiannually
    assert dirty_price(cb, 0.06) == pytest.approx(103.0 / 1.03 ** (1 / 180), rel=1e-13)
    assert 102.9 < dirty_price(cb, 0.06) < 103.0


def test_unattainable_or_invalid_prices():
    cb = compile_bond(make_bond(), date(2025, 1, 15), CAL)
    for bad in (0.0, -5.0, float("nan"), float("inf")):
        with pytest.raises(SolverError):
            yield_from_dirty(cb, bad)
    with pytest.raises(SolverError):
        yield_from_dirty(cb, 1e6)                                # above price at the yield floor
    with pytest.raises(SolverError):
        yield_from_dirty(cb, 1e-300)                             # needs yield beyond the ceiling


def test_domain_guard():
    cb = compile_bond(make_bond(), date(2025, 1, 15), CAL)
    with pytest.raises(PricingError):
        dirty_price(cb, -2.5)                                    # 1 + y/f <= 0


def test_term_sheet_validation():
    bad = [
        dict(coupon=-0.01), dict(face=0.0), dict(freq=5),
        dict(maturity=date(2025, 1, 15)),
        dict(freq=0, coupon=0.05),
        dict(freq=0, coupon=0.0, dc=DayCount.ACT_ACT_ICMA),
    ]
    for kw in bad:
        with pytest.raises(PricingError):
            make_bond(**kw)


def test_from_dict_errors_and_defaults():
    ok = {"id": "X", "issue": "2025-01-15", "maturity": "2030-01-15", "coupon": 0.06, "freq": 2, "dc": "30/360"}
    ts = TermSheet.from_dict(ok)
    assert ts.bdc is B.FOLLOWING and ts.face == 100.0 and not ts.eom
    with pytest.raises(PricingError):
        TermSheet.from_dict({k: v for k, v in ok.items() if k != "coupon"})
    with pytest.raises(PricingError):
        TermSheet.from_dict({**ok, "issue": "2025-13-45"})
    with pytest.raises(PricingError):
        TermSheet.from_dict({**ok, "dc": "ACT/7"})


def test_face_value_scales_linearly():
    a = compile_bond(make_bond(), date(2025, 4, 15), CAL)
    b = compile_bond(make_bond(face=1000.0), date(2025, 4, 15), CAL)
    assert dirty_price(b, 0.05) == pytest.approx(10 * dirty_price(a, 0.05), rel=1e-13)
    assert b.accrued == pytest.approx(10 * a.accrued)


def test_identical_inputs_identical_bits(synthetic_compiled):
    cb = synthetic_compiled[0]
    assert dirty_price(cb, 0.0731).hex() == dirty_price(cb, 0.0731).hex()


def test_newton_slope_is_the_true_derivative_and_solver_is_fast(synthetic_compiled):
    from bondpricer import pricing
    h = 1e-6
    for cb in synthetic_compiled[:60]:
        p, dp = pricing._price_and_slope(cb, 0.07)
        fd = (dirty_price(cb, 0.07 + h) - dirty_price(cb, 0.07 - h)) / (2 * h)
        assert dp == pytest.approx(fd, rel=1e-6)

    # a correct slope converges quadratically: count price evaluations instead of trusting the bracket
    calls = {"n": 0}
    real = pricing._price_and_slope

    def counting(cb, y):
        calls["n"] += 1
        return real(cb, y)

    pricing._price_and_slope = counting
    try:
        worst = 0
        for cb in synthetic_compiled[:100]:
            calls["n"] = 0
            pricing.yield_from_dirty(cb, pricing.dirty_price(cb, 0.06))
            worst = max(worst, calls["n"])
    finally:
        pricing._price_and_slope = real
    assert worst <= 12

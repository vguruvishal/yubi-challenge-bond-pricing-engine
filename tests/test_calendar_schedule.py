import random
from datetime import date, timedelta

import pytest

from bondpricer import BusinessDayConvention as B
from bondpricer import Calendar, PricingError, generate_schedule
from bondpricer.schedule import add_months

CAL = Calendar([date(2026, 12, 25)])


def test_following_preceding_over_weekend():
    sat = date(2026, 12, 26)
    assert CAL.adjust(sat, B.FOLLOWING) == date(2026, 12, 28)
    assert CAL.adjust(sat, B.PRECEDING) == date(2026, 12, 24)
    assert CAL.adjust(sat, B.UNADJUSTED) == sat
    mon = date(2026, 12, 28)
    assert CAL.adjust(mon, B.FOLLOWING) == mon


def test_holiday_chain_rolls_through_weekend():
    cal = Calendar([date(2026, 12, 25), date(2026, 12, 28)])       # Fri + Mon holidays
    assert cal.adjust(date(2026, 12, 25), B.FOLLOWING) == date(2026, 12, 29)


def test_modified_conventions_never_cross_month():
    sun_month_end = date(2026, 5, 31)                              # Sunday
    assert CAL.adjust(sun_month_end, B.FOLLOWING) == date(2026, 6, 1)
    assert CAL.adjust(sun_month_end, B.MODIFIED_FOLLOWING) == date(2026, 5, 29)
    sun_month_start = date(2026, 11, 1)                            # Sunday
    assert CAL.adjust(sun_month_start, B.PRECEDING) == date(2026, 10, 30)
    assert CAL.adjust(sun_month_start, B.MODIFIED_PRECEDING) == date(2026, 11, 2)


def test_degenerate_calendars_rejected():
    with pytest.raises(PricingError):
        Calendar(weekend=range(7))
    with pytest.raises(PricingError):
        B.parse("SIDEWAYS")


def test_add_months_eom_and_no_drift():
    assert add_months(date(2025, 1, 31), 1) == date(2025, 2, 28)
    assert add_months(date(2024, 1, 31), 1) == date(2024, 2, 29)
    assert add_months(date(2025, 2, 28), 12, eom=True) == date(2026, 2, 28)
    assert add_months(date(2025, 2, 28), 1, eom=True) == date(2025, 3, 31)   # EOM snaps up
    assert add_months(date(2025, 2, 28), 1, eom=False) == date(2025, 3, 28)
    assert add_months(date(2025, 8, 31), -6) == date(2025, 2, 28)
    assert add_months(date(2025, 8, 31), -12) == date(2024, 8, 31)           # no drift from Feb


def test_regular_schedule_shape():
    ps = generate_schedule(date(2025, 1, 15), date(2030, 1, 15), 2, B.FOLLOWING, CAL)
    assert len(ps) == 10
    assert ps[0].start == date(2025, 1, 15) and ps[-1].end == date(2030, 1, 15)
    assert all(a.end == b.start for a, b in zip(ps, ps[1:]))
    assert all(p.ref_start == p.start for p in ps)                  # no stub


def test_short_first_stub_keeps_regular_reference_period():
    ps = generate_schedule(date(2026, 10, 20), date(2032, 1, 15), 2, B.FOLLOWING, CAL)
    first = ps[0]
    assert first.start == date(2026, 10, 20) and first.end == date(2027, 1, 15)
    assert (first.ref_start, first.ref_end) == (date(2026, 7, 15), date(2027, 1, 15))
    assert ps[1].start == date(2027, 1, 15)


def test_eom_schedule_rolls_to_month_end():
    ps = generate_schedule(date(2024, 2, 29), date(2026, 2, 28), 4, B.UNADJUSTED, CAL, eom=True)
    ends = [p.end for p in ps]
    assert ends[0] == date(2024, 5, 31) and ends[1] == date(2024, 8, 31)
    assert ends[2] == date(2024, 11, 30) and ends[3] == date(2025, 2, 28)
    assert len(ps) == 8 and ps[0].start == date(2024, 2, 29)


def test_without_eom_flag_day_is_kept_where_possible():
    ps = generate_schedule(date(2025, 8, 31), date(2027, 8, 31), 2, B.UNADJUSTED, CAL, eom=False)
    assert [p.end for p in ps] == [date(2026, 2, 28), date(2026, 8, 31), date(2027, 2, 28), date(2027, 8, 31)]


def test_pay_date_adjustment_and_unadjusted_accrual():
    cal = Calendar([date(2027, 1, 15)])
    ps = generate_schedule(date(2026, 10, 20), date(2032, 1, 15), 2, B.FOLLOWING, cal)
    assert ps[0].end == date(2027, 1, 15) and ps[0].pay == date(2027, 1, 18)   # holiday Fri -> Mon


def test_zero_coupon_single_period():
    ps = generate_schedule(date(2026, 6, 15), date(2027, 6, 15), 0, B.FOLLOWING, CAL)
    assert len(ps) == 1 and ps[0].start == date(2026, 6, 15)


@pytest.mark.parametrize("args", [
    (date(2025, 1, 1), date(2025, 1, 1), 2),     # maturity == issue
    (date(2025, 1, 1), date(2024, 1, 1), 2),     # maturity < issue
    (date(2025, 1, 1), date(2030, 1, 1), 5),     # 5 does not divide 12
])
def test_invalid_schedule_inputs(args):
    with pytest.raises(PricingError):
        generate_schedule(*args[:2], args[2], B.FOLLOWING, CAL)


def test_schedule_invariants_random():
    rng = random.Random(3)
    for _ in range(300):
        issue = date(2015, 1, 1) + timedelta(days=rng.randint(0, 3000))
        maturity = issue + timedelta(days=rng.randint(30, 9000))
        freq = rng.choice([1, 2, 3, 4, 6, 12])
        eom = rng.random() < 0.5
        ps = generate_schedule(issue, maturity, freq, rng.choice(list(B)), CAL, eom)
        assert ps[0].start == issue and ps[-1].end == maturity
        assert all(a.end == b.start for a, b in zip(ps, ps[1:]))
        assert all(p.start < p.end for p in ps)
        assert all(p.ref_start <= p.start for p in ps)
        assert all(p.ref_start == p.start for p in ps[1:])           # only the first may be a stub

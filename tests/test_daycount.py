import random
from datetime import date, timedelta

import pytest

from bondpricer import DayCount, PricingError, day_count_days, year_fraction


def test_thirty_360_us_month_end_rules():
    assert day_count_days(DayCount.THIRTY_360_US, date(2025, 1, 31), date(2025, 3, 31)) == 60
    # last day of Feb -> treated as 30; end 31st then becomes 30
    assert day_count_days(DayCount.THIRTY_360_US, date(2025, 2, 28), date(2025, 3, 31)) == 30
    # both ends are last day of Feb -> a whole year is exactly 360 days
    assert day_count_days(DayCount.THIRTY_360_US, date(2025, 2, 28), date(2026, 2, 28)) == 360
    # leap-year Feb 29 is last day of Feb as well
    assert day_count_days(DayCount.THIRTY_360_US, date(2024, 2, 29), date(2025, 2, 28)) == 360


def test_thirty_e_360_differs_from_us_on_feb():
    # 30E/360 only caps day at 30: Feb 28 stays 28
    assert day_count_days(DayCount.THIRTY_E_360, date(2025, 2, 28), date(2025, 3, 31)) == 32
    assert day_count_days(DayCount.THIRTY_E_360, date(2025, 1, 31), date(2025, 3, 31)) == 60


def test_act_360_and_365f():
    assert year_fraction(DayCount.ACT_360, date(2025, 1, 1), date(2025, 7, 1)) == pytest.approx(181 / 360)
    assert year_fraction(DayCount.ACT_365F, date(2025, 1, 1), date(2026, 1, 1)) == 1.0
    assert year_fraction(DayCount.ACT_365F, date(2024, 1, 1), date(2025, 1, 1)) == pytest.approx(366 / 365)


def test_act_act_isda_leap_year_split():
    got = year_fraction(DayCount.ACT_ACT_ISDA, date(2023, 7, 1), date(2024, 7, 1))
    assert got == pytest.approx(184 / 365 + 182 / 366, abs=1e-15)
    # calendar years are exactly 1.0 in both leap and non-leap years
    assert year_fraction(DayCount.ACT_ACT_ISDA, date(2024, 1, 1), date(2025, 1, 1)) == 1.0
    assert year_fraction(DayCount.ACT_ACT_ISDA, date(2025, 1, 1), date(2026, 1, 1)) == 1.0
    # multi-year span
    assert year_fraction(DayCount.ACT_ACT_ISDA, date(2023, 7, 1), date(2026, 7, 1)) == pytest.approx(3.0, abs=1e-12)


def test_act_act_icma_is_period_relative():
    rs, re_ = date(2026, 8, 15), date(2027, 2, 15)
    full = year_fraction(DayCount.ACT_ACT_ICMA, rs, re_, rs, re_, 2)
    assert full == pytest.approx(0.5, abs=1e-15)
    part = year_fraction(DayCount.ACT_ACT_ICMA, rs, date(2026, 12, 7), rs, re_, 2)
    assert part == pytest.approx(114 / (184 * 2))
    with pytest.raises(PricingError):
        year_fraction(DayCount.ACT_ACT_ICMA, rs, re_)


def test_reversed_dates_rejected():
    with pytest.raises(PricingError):
        year_fraction(DayCount.ACT_360, date(2025, 2, 1), date(2025, 1, 1))


def test_parse_aliases_and_unknown():
    assert DayCount.parse("30/360 US") is DayCount.THIRTY_360_US
    assert DayCount.parse("act/act isda") is DayCount.ACT_ACT_ISDA
    assert DayCount.parse(DayCount.ACT_360) is DayCount.ACT_360
    with pytest.raises(PricingError):
        DayCount.parse("ACT/999")


@pytest.mark.parametrize("dc", [DayCount.ACT_360, DayCount.ACT_365F, DayCount.ACT_ACT_ISDA])
def test_additivity_invariant(dc):
    rng = random.Random(5)
    base = date(2015, 1, 1)
    for _ in range(300):
        a = base + timedelta(days=rng.randint(0, 4000))
        b = a + timedelta(days=rng.randint(0, 2000))
        c = b + timedelta(days=rng.randint(0, 2000))
        assert year_fraction(dc, a, c) == pytest.approx(year_fraction(dc, a, b) + year_fraction(dc, b, c), abs=1e-12)


def test_zero_length_is_zero():
    d = date(2026, 5, 5)
    for dc in (DayCount.ACT_360, DayCount.ACT_365F, DayCount.THIRTY_360_US, DayCount.THIRTY_E_360, DayCount.ACT_ACT_ISDA):
        assert year_fraction(dc, d, d) == 0.0


@pytest.mark.parametrize("freq,months", [(1, 12), (2, 6), (3, 4), (4, 3), (6, 2), (12, 1)])
def test_icma_regular_period_is_exactly_one_over_frequency(freq, months):
    from bondpricer.schedule import add_months
    start = date(2026, 3, 31)
    end = add_months(start, months, eom=True)
    assert year_fraction(DayCount.ACT_ACT_ICMA, start, end, start, end, freq) == pytest.approx(1.0 / freq, abs=1e-15)

from datetime import date

import pytest

from bondpricer import BusinessDayConvention, Calendar, DayCount, TermSheet, compile_bond

SETTLE = date(2026, 12, 7)


@pytest.fixture(scope="session")
def cal():
    return Calendar([date(2026, 12, 25), date(2027, 1, 26)])


@pytest.fixture(scope="session")
def settle():
    return SETTLE


def make_bond(coupon=0.06, freq=2, dc=DayCount.THIRTY_360_US, issue=date(2025, 1, 15),
              maturity=date(2030, 1, 15), bdc=BusinessDayConvention.FOLLOWING, eom=False, **kw):
    return TermSheet("T", issue, maturity, coupon, freq, dc, bdc, eom, **kw)


@pytest.fixture(scope="session")
def synthetic_compiled(cal):
    from bondpricer.bench import synthetic_term_sheets
    sheets = synthetic_term_sheets(300, SETTLE, seed=11)
    return [compile_bond(ts, SETTLE, cal) for ts in sheets]

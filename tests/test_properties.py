"""Hypothesis property-based tests proving mathematical and financial invariants."""

from datetime import date, timedelta

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from bondengine.batch import price_batch
from bondengine.models import Bond, Compounding, DayCountConvention, Frequency, MarketData
from bondengine.pricing import price_bond
from bondengine.risk import calculate_risk, finite_difference_risk
from bondengine.schedule import generate_schedule
from bondengine.yield_solver import solve_yield

_DAY_COUNTS = st.sampled_from(
    [
        DayCountConvention.THIRTY_360_US,
        DayCountConvention.THIRTY_E_360,
        DayCountConvention.ACT_360,
        DayCountConvention.ACT_365F,
        DayCountConvention.ACT_ACT_ISDA,
        DayCountConvention.ACT_ACT_ICMA,
    ]
)
_FREQUENCIES = st.sampled_from(
    [
        Frequency.ZERO,
        Frequency.ANNUAL,
        Frequency.SEMI_ANNUAL,
        Frequency.QUARTERLY,
    ]
)
_COMPOUNDING = st.sampled_from(
    [
        Compounding.PERIODIC,
        Compounding.ANNUAL,
        Compounding.CONTINUOUS,
    ]
)


@st.composite
def valid_bond_and_market(draw: st.DrawFn) -> tuple[Bond, MarketData]:
    issue = draw(st.dates(min_value=date(2015, 1, 1), max_value=date(2025, 12, 28)))
    tenor_days = draw(st.integers(min_value=60, max_value=365 * 20))
    maturity = issue + timedelta(days=tenor_days)
    freq = draw(_FREQUENCIES)
    coupon = 0.0 if freq == Frequency.ZERO else draw(st.floats(min_value=0.0, max_value=0.15))
    face = draw(st.floats(min_value=50.0, max_value=10_000.0))
    dc = draw(_DAY_COUNTS)
    comp = draw(_COMPOUNDING)
    settle_offset = draw(st.integers(min_value=0, max_value=tenor_days - 2))
    settle = issue + timedelta(days=settle_offset)
    ytm = draw(st.floats(min_value=-0.02, max_value=0.25))

    bond = Bond(
        issue_date=issue,
        maturity_date=maturity,
        coupon_rate=round(coupon, 6),
        frequency=freq,
        face_value=round(face, 2),
        day_count=dc,
    )
    md = MarketData(settlement_date=settle, yield_rate=round(ytm, 6), compounding=comp)
    return bond, md


@settings(max_examples=50, suppress_health_check=[HealthCheck.too_slow])
@given(data=valid_bond_and_market())
def test_property_pricing_yield_risk_batch_invariants(data: tuple[Bond, MarketData]) -> None:
    bond, md = data

    # 1. Undiscounted cash-flow conservation
    cfs = generate_schedule(bond)
    total_cf = sum(cf.total_amount for cf in cfs)
    expected_sum = sum(cf.coupon_amount for cf in cfs) + sum(cf.principal_amount for cf in cfs)
    assert total_cf == pytest.approx(expected_sum, abs=1e-10)

    # 2. Clean + Accrued == Dirty
    pr1 = price_bond(bond, md)
    pr2 = price_bond(bond, md)
    assert pr1 == pr2  # determinism
    assert pr1.clean_price + pr1.accrued_interest == pytest.approx(pr1.dirty_price, abs=1e-12)

    # 3. Monotonicity in yield (strictly decreasing)
    assert md.yield_rate is not None
    pr_higher_y = price_bond(bond, md.model_copy(update={"yield_rate": md.yield_rate + 0.01}))
    assert pr1.dirty_price > pr_higher_y.dirty_price

    # 4. Price -> Yield -> Price round-trip <= 1e-10
    solved = solve_yield(
        bond,
        MarketData(
            settlement_date=md.settlement_date,
            dirty_price=pr1.dirty_price,
            compounding=md.compounding,
        ),
    )
    assert solved.converged
    assert solved.yield_rate == pytest.approx(md.yield_rate, abs=1e-9)
    re_priced = price_bond(bond, md.model_copy(update={"yield_rate": solved.yield_rate}))
    assert re_priced.dirty_price == pytest.approx(pr1.dirty_price, abs=1e-10)

    # 5. Convexity > 0 and analytical vs finite-difference modified duration
    rk = calculate_risk(bond, md)
    fd = finite_difference_risk(bond, md, bump_bps=0.05)
    assert rk.convexity > 0.0
    assert rk.modified_duration == pytest.approx(fd["modified_duration"], rel=1e-5, abs=1e-6)

    # 6. Batch == Scalar within 1e-12 relative/absolute
    batch = price_batch([bond], [md])
    assert batch.dirty_prices[0] == pytest.approx(pr1.dirty_price, rel=1e-12, abs=1e-12)
    assert batch.clean_prices[0] == pytest.approx(pr1.clean_price, rel=1e-12, abs=1e-12)
    assert batch.accrued_interests[0] == pytest.approx(pr1.accrued_interest, rel=1e-12, abs=1e-12)
    assert batch.modified_durations[0] == pytest.approx(rk.modified_duration, rel=1e-11, abs=1e-11)

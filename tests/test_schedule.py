"""Tests for cash-flow schedule generation across stubs, EOM, holidays, and amortization."""

from datetime import date

import pytest

from bondengine.calendar import BusinessCalendar
from bondengine.models import (
    AmortizationEvent,
    Bond,
    BusinessDayConvention,
    DayCountConvention,
    Frequency,
    StubRule,
)
from bondengine.schedule import build_schedule, generate_schedule


def test_regular_semi_annual_schedule_and_total_cash_flows() -> None:
    cfs = build_schedule(
        issue_date=date(2024, 1, 15),
        maturity_date=date(2026, 1, 15),
        coupon_rate=0.06,
        frequency=Frequency.SEMI_ANNUAL,
        face_value=100.0,
        day_count=DayCountConvention.ACT_ACT_ICMA,
    )
    assert len(cfs) == 4
    assert [cf.payment_date for cf in cfs] == [
        date(2024, 7, 15),
        date(2025, 1, 15),
        date(2025, 7, 15),
        date(2026, 1, 15),
    ]
    assert sum(cf.coupon_amount for cf in cfs) == pytest.approx(12.0, abs=1e-12)
    assert sum(cf.principal_amount for cf in cfs) == pytest.approx(100.0, abs=1e-12)


def test_zero_coupon_and_short_long_stubs() -> None:
    zcb = build_schedule(
        issue_date=date(2024, 1, 15),
        maturity_date=date(2029, 1, 15),
        coupon_rate=0.0,
        frequency=Frequency.ZERO,
        face_value=1000.0,
    )
    assert len(zcb) == 1
    assert zcb[0].coupon_amount == 0.0
    assert zcb[0].principal_amount == 1000.0

    # Short first coupon: 2024-03-01 to 2025-07-15 semi-annual
    sf = build_schedule(
        issue_date=date(2024, 3, 1),
        maturity_date=date(2025, 7, 15),
        coupon_rate=0.08,
        frequency=2,
        stub_rule=StubRule.SHORT_FIRST,
    )
    assert [cf.payment_date for cf in sf] == [
        date(2024, 7, 15),
        date(2025, 1, 15),
        date(2025, 7, 15),
    ]
    assert sf[0].coupon_amount < sf[1].coupon_amount

    # Long first coupon merges short stub with first regular period
    lf = build_schedule(
        issue_date=date(2024, 3, 1),
        maturity_date=date(2025, 7, 15),
        coupon_rate=0.08,
        frequency=2,
        stub_rule=StubRule.LONG_FIRST,
    )
    assert [cf.payment_date for cf in lf] == [date(2025, 1, 15), date(2025, 7, 15)]
    assert lf[0].coupon_amount > lf[1].coupon_amount

    # Short last & long last
    sl = build_schedule(
        issue_date=date(2024, 1, 15),
        maturity_date=date(2025, 10, 1),
        coupon_rate=0.08,
        frequency=2,
        stub_rule=StubRule.SHORT_LAST,
    )
    assert [cf.payment_date for cf in sl] == [
        date(2024, 7, 15),
        date(2025, 1, 15),
        date(2025, 7, 15),
        date(2025, 10, 1),
    ]
    ll = build_schedule(
        issue_date=date(2024, 1, 15),
        maturity_date=date(2025, 10, 1),
        coupon_rate=0.08,
        frequency=2,
        stub_rule=StubRule.LONG_LAST,
    )
    assert [cf.payment_date for cf in ll] == [
        date(2024, 7, 15),
        date(2025, 1, 15),
        date(2025, 10, 1),
    ]


def test_eom_leap_day_and_holiday_adjustment() -> None:
    cal = BusinessCalendar.weekend_only(extra_holidays={date(2026, 8, 31)})
    cfs = build_schedule(
        issue_date=date(2024, 2, 29),
        maturity_date=date(2028, 2, 29),
        coupon_rate=0.05,
        frequency=2,
        calendar=cal,
        business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
        end_of_month=True,
    )
    assert len(cfs) == 8
    # 2026-08-31 is custom holiday -> Modified Following moves back to Friday 2026-08-28
    assert cfs[4].payment_date == date(2026, 8, 28)
    # 2028-02-29 is Tuesday -> preserved
    assert cfs[-1].payment_date == date(2028, 2, 29)


def test_equal_and_custom_amortization() -> None:
    eq_cfs = build_schedule(
        issue_date=date(2024, 1, 15),
        maturity_date=date(2026, 1, 15),
        coupon_rate=0.10,
        frequency=2,
        face_value=100.0,
        day_count=DayCountConvention.THIRTY_360_US,
        equal_amortization=True,
    )
    assert [cf.principal_amount for cf in eq_cfs] == pytest.approx([25.0, 25.0, 25.0, 25.0])
    assert [cf.outstanding_principal for cf in eq_cfs] == pytest.approx([100.0, 75.0, 50.0, 25.0])
    assert [cf.coupon_amount for cf in eq_cfs] == pytest.approx([5.0, 3.75, 2.5, 1.25])

    custom_bond = Bond(
        issue_date=date(2024, 1, 15),
        maturity_date=date(2026, 1, 15),
        coupon_rate=0.08,
        frequency=1,
        face_value=100.0,
        day_count=DayCountConvention.THIRTY_360_US,
        amortization_schedule=(
            AmortizationEvent(payment_date=date(2025, 1, 15), principal_amount=40.0),
        ),
    )
    custom_cfs = generate_schedule(custom_bond)
    assert [cf.principal_amount for cf in custom_cfs] == pytest.approx([40.0, 60.0])
    assert [cf.coupon_amount for cf in custom_cfs] == pytest.approx([8.0, 4.8])

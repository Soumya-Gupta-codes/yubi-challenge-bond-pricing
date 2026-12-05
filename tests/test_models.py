"""Tests for typed domain models and strict input validation."""

from datetime import date

import pytest
from pydantic import ValidationError

from bondengine.models import (
    AmortizationEvent,
    Bond,
    BusinessDayConvention,
    Compounding,
    DayCountConvention,
    Frequency,
    MarketData,
    ZeroCurvePoint,
)


def test_frequency_aliases_and_validation() -> None:
    assert Frequency.from_any(0) == Frequency.ZERO
    assert Frequency.from_any("semi-annual") == Frequency.SEMI_ANNUAL
    assert Frequency.from_any("Quarterly") == Frequency.QUARTERLY
    assert Frequency.from_any("M") == Frequency.MONTHLY
    assert Frequency.from_any("A") == Frequency.ANNUAL

    with pytest.raises(ValueError):
        Frequency.from_any(3)
    with pytest.raises(ValueError):
        Frequency.from_any(True)
    with pytest.raises(ValueError):
        Frequency.from_any("weekly")


def test_bond_validation_rejects_invalid_inputs() -> None:
    # Maturity before or equal to issue
    with pytest.raises(ValidationError):
        Bond(
            issue_date=date(2025, 1, 1),
            maturity_date=date(2024, 1, 1),
            coupon_rate=0.05,
        )
    with pytest.raises(ValidationError):
        Bond(
            issue_date=date(2025, 1, 1),
            maturity_date=date(2025, 1, 1),
            coupon_rate=0.05,
        )

    # Negative coupon
    with pytest.raises(ValidationError):
        Bond(
            issue_date=date(2024, 1, 1),
            maturity_date=date(2029, 1, 1),
            coupon_rate=-0.01,
        )

    # Zero-coupon bond with non-zero coupon rate
    with pytest.raises(ValidationError):
        Bond(
            issue_date=date(2024, 1, 1),
            maturity_date=date(2029, 1, 1),
            coupon_rate=0.05,
            frequency=Frequency.ZERO,
        )

    # Non-positive face value
    with pytest.raises(ValidationError):
        Bond(
            issue_date=date(2024, 1, 1),
            maturity_date=date(2029, 1, 1),
            coupon_rate=0.05,
            face_value=0.0,
        )

    # Non-finite coupon
    with pytest.raises(ValidationError):
        Bond(
            issue_date=date(2024, 1, 1),
            maturity_date=date(2029, 1, 1),
            coupon_rate=float("nan"),
        )

    # Amortization exceeding face value
    with pytest.raises(ValidationError):
        Bond(
            issue_date=date(2024, 1, 1),
            maturity_date=date(2026, 1, 1),
            coupon_rate=0.05,
            face_value=100.0,
            amortization_schedule=(
                AmortizationEvent(payment_date=date(2025, 1, 1), principal_amount=60.0),
                AmortizationEvent(payment_date=date(2026, 1, 1), principal_amount=60.0),
            ),
        )


def test_bond_defaults_and_market_data_validation() -> None:
    bond = Bond(
        issue_date=date(2024, 1, 15),
        maturity_date=date(2029, 1, 15),
        coupon_rate=0.06,
        frequency="semi",
        day_count=DayCountConvention.THIRTY_360_US,
        business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
    )
    assert bond.effective_redemption == 100.0
    assert bond.frequency == Frequency.SEMI_ANNUAL

    md = MarketData(
        settlement_date=date(2025, 1, 15),
        yield_rate=0.055,
        compounding=Compounding.PERIODIC,
        zero_curve=(
            ZeroCurvePoint(tenor_years=0.5, rate=0.05),
            ZeroCurvePoint(tenor_years=2.0, rate=0.055),
        ),
    )
    assert len(md.zero_curve or ()) == 2

    # Non-increasing zero curve tenors rejected
    with pytest.raises(ValidationError):
        MarketData(
            settlement_date=date(2025, 1, 15),
            zero_curve=(
                ZeroCurvePoint(tenor_years=2.0, rate=0.05),
                ZeroCurvePoint(tenor_years=1.0, rate=0.05),
            ),
        )

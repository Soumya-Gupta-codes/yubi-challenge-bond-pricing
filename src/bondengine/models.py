"""Typed domain models, enums, and validation exceptions for the bond pricing engine."""

from __future__ import annotations

import math
from datetime import date
from enum import IntEnum, StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class BondEngineError(Exception):
    """Base exception for all bond engine domain errors."""


class InvalidInputError(BondEngineError, ValueError):
    """Raised when bond terms, market data, or model inputs fail validation."""


class CalendarError(BondEngineError):
    """Raised when a requested calendar or date adjustment is invalid."""


class ScheduleError(BondEngineError):
    """Raised when a cash-flow schedule cannot be constructed."""


class ConvergenceError(BondEngineError):
    """Raised when the yield-to-maturity solver fails to converge."""


class DayCountConvention(StrEnum):
    """Supported fixed-income day-count conventions."""

    THIRTY_360_US = "30/360"
    THIRTY_U_360 = "30U/360"
    THIRTY_E_360 = "30E/360"
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_ACT_ISDA = "ACT/ACT_ISDA"
    ACT_ACT_ICMA = "ACT/ACT_ICMA"


class Frequency(IntEnum):
    """Coupon payment frequency per year."""

    ZERO = 0
    ANNUAL = 1
    SEMI_ANNUAL = 2
    QUARTERLY = 4
    MONTHLY = 12

    @classmethod
    def from_any(cls, value: int | str | Frequency) -> Frequency:
        """Parse integer or string frequency aliases into a Frequency enum."""
        if isinstance(value, Frequency):
            return value
        if isinstance(value, bool):
            raise ValueError(f"Invalid coupon frequency: {value!r}")
        if isinstance(value, int):
            try:
                return cls(value)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid frequency {value}; expected one of 0, 1, 2, 4, 12"
                ) from exc
        if isinstance(value, str):
            norm = value.strip().upper().replace("-", "_").replace(" ", "_")
            aliases: dict[str, Frequency] = {
                "0": cls.ZERO,
                "ZERO": cls.ZERO,
                "NONE": cls.ZERO,
                "Z": cls.ZERO,
                "1": cls.ANNUAL,
                "ANNUAL": cls.ANNUAL,
                "ANNUALLY": cls.ANNUAL,
                "A": cls.ANNUAL,
                "2": cls.SEMI_ANNUAL,
                "SEMI": cls.SEMI_ANNUAL,
                "SEMIANNUAL": cls.SEMI_ANNUAL,
                "SEMI_ANNUAL": cls.SEMI_ANNUAL,
                "S": cls.SEMI_ANNUAL,
                "4": cls.QUARTERLY,
                "QUARTER": cls.QUARTERLY,
                "QUARTERLY": cls.QUARTERLY,
                "Q": cls.QUARTERLY,
                "12": cls.MONTHLY,
                "MONTH": cls.MONTHLY,
                "MONTHLY": cls.MONTHLY,
                "M": cls.MONTHLY,
            }
            if norm in aliases:
                return aliases[norm]
        raise ValueError(f"Invalid coupon frequency: {value!r}")


class BusinessDayConvention(StrEnum):
    """Business-day date adjustment conventions."""

    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"


class Compounding(StrEnum):
    """Yield compounding conventions."""

    PERIODIC = "PERIODIC"
    ANNUAL = "ANNUAL"
    CONTINUOUS = "CONTINUOUS"


class StubRule(StrEnum):
    """Coupon stub generation rule when schedule length is not a multiple of period."""

    SHORT_FIRST = "SHORT_FIRST"
    LONG_FIRST = "LONG_FIRST"
    SHORT_LAST = "SHORT_LAST"
    LONG_LAST = "LONG_LAST"


class AmortizationEvent(BaseModel):
    """A scheduled principal repayment event on or before maturity."""

    model_config = ConfigDict(frozen=True)

    payment_date: date
    principal_amount: float = Field(..., gt=0.0)

    @field_validator("principal_amount")
    @classmethod
    def _validate_finite(cls, v: float) -> float:
        if not math.isfinite(v):
            raise ValueError("principal_amount must be finite")
        return float(v)


class Bond(BaseModel):
    """Immutable bond term-sheet specification with strict input validation."""

    model_config = ConfigDict(frozen=True)

    issue_date: date
    maturity_date: date
    coupon_rate: float = Field(..., ge=0.0, description="Annual coupon rate as decimal (0.05 = 5%)")
    frequency: Frequency = Frequency.SEMI_ANNUAL
    face_value: float = Field(default=100.0, gt=0.0)
    redemption_value: float | None = Field(default=None, ge=0.0)
    day_count: DayCountConvention = DayCountConvention.ACT_ACT_ICMA
    business_day_convention: BusinessDayConvention = BusinessDayConvention.UNADJUSTED
    calendar_name: str = Field(default="NONE")
    end_of_month: bool = False
    stub_rule: StubRule = StubRule.SHORT_FIRST
    first_coupon_date: date | None = None
    last_coupon_date: date | None = None
    amortization_schedule: tuple[AmortizationEvent, ...] = ()
    equal_amortization: bool = False
    bond_id: str | None = None

    @field_validator("frequency", mode="before")
    @classmethod
    def _parse_frequency(cls, v: int | str | Frequency) -> Frequency:
        return Frequency.from_any(v)

    @field_validator("coupon_rate", "face_value", "redemption_value")
    @classmethod
    def _validate_finite_floats(cls, v: float | None) -> float | None:
        if v is not None and not math.isfinite(v):
            raise ValueError("Numeric bond fields must be finite")
        return v

    @model_validator(mode="after")
    def _validate_bond_terms(self) -> Bond:
        if self.maturity_date <= self.issue_date:
            raise ValueError("maturity_date must be strictly after issue_date")

        if self.frequency == Frequency.ZERO and self.coupon_rate != 0.0:
            raise ValueError("Zero-coupon bond (frequency=0) must have coupon_rate == 0.0")

        if self.first_coupon_date is not None and not (
            self.issue_date < self.first_coupon_date <= self.maturity_date
        ):
            raise ValueError("first_coupon_date must be in (issue_date, maturity_date]")

        if self.last_coupon_date is not None and not (
            self.issue_date <= self.last_coupon_date < self.maturity_date
        ):
            raise ValueError("last_coupon_date must be in [issue_date, maturity_date)")

        if (
            self.first_coupon_date is not None
            and self.last_coupon_date is not None
            and self.first_coupon_date > self.last_coupon_date
        ):
            raise ValueError("first_coupon_date cannot be after last_coupon_date")

        if self.equal_amortization and self.amortization_schedule:
            raise ValueError("Cannot specify both equal_amortization and amortization_schedule")

        if self.amortization_schedule:
            total_amort = sum(item.principal_amount for item in self.amortization_schedule)
            for item in self.amortization_schedule:
                if not (self.issue_date < item.payment_date <= self.maturity_date):
                    raise ValueError(
                        "Amortization payment_date must be in (issue_date, maturity_date]"
                    )
            if total_amort > self.face_value + 1e-9:
                raise ValueError(
                    f"Total scheduled amortization ({total_amort}) exceeds face_value ({self.face_value})"
                )

        if self.redemption_value is None:
            object.__setattr__(self, "redemption_value", float(self.face_value))

        return self

    @property
    def effective_redemption(self) -> float:
        """Final principal redemption amount if no custom amortization overrides it."""
        return float(
            self.redemption_value if self.redemption_value is not None else self.face_value
        )


class ZeroCurvePoint(BaseModel):
    """Single tenor/zero-rate point on a spot zero curve."""

    model_config = ConfigDict(frozen=True)

    tenor_years: float = Field(..., gt=0.0)
    rate: float

    @field_validator("tenor_years", "rate")
    @classmethod
    def _validate_finite(cls, v: float) -> float:
        if not math.isfinite(v):
            raise ValueError("Zero curve values must be finite")
        return float(v)


class MarketData(BaseModel):
    """Market inputs for pricing, yield solving, or risk calculation."""

    model_config = ConfigDict(frozen=True)

    settlement_date: date
    yield_rate: float | None = None
    dirty_price: float | None = Field(default=None, gt=0.0)
    clean_price: float | None = Field(default=None, gt=0.0)
    zero_curve: tuple[ZeroCurvePoint, ...] | None = None
    compounding: Compounding = Compounding.PERIODIC
    compounding_frequency: int | None = Field(default=None, ge=1)

    @field_validator("yield_rate", "dirty_price", "clean_price")
    @classmethod
    def _validate_finite(cls, v: float | None) -> float | None:
        if v is not None and not math.isfinite(v):
            raise ValueError("MarketData numeric values must be finite")
        return v

    @field_validator("zero_curve")
    @classmethod
    def _validate_curve(
        cls, v: tuple[ZeroCurvePoint, ...] | None
    ) -> tuple[ZeroCurvePoint, ...] | None:
        if v is None:
            return None
        if len(v) == 0:
            raise ValueError("zero_curve cannot be empty when provided")
        tenors = [pt.tenor_years for pt in v]
        if any(t2 <= t1 for t1, t2 in zip(tenors, tenors[1:], strict=False)):
            raise ValueError("zero_curve tenors must be strictly increasing")
        return v


class CashFlow(BaseModel):
    """Single scheduled bond cash flow."""

    model_config = ConfigDict(frozen=True)

    payment_date: date
    accrual_start: date
    accrual_end: date
    ref_start: date | None = None
    ref_end: date | None = None
    coupon_amount: float
    principal_amount: float
    total_amount: float
    outstanding_principal: float
    accrual_factor: float


class PricingResult(BaseModel):
    """Full price and accrued breakdown."""

    model_config = ConfigDict(frozen=True)

    dirty_price: float
    clean_price: float
    accrued_interest: float
    yield_rate: float | None = None
    compounding: Compounding
    compounding_frequency: int
    settlement_date: date
    remaining_cash_flows: int


class RiskResult(BaseModel):
    """Analytical duration, convexity, and DV01 metrics."""

    model_config = ConfigDict(frozen=True)

    dirty_price: float
    macaulay_duration: float
    modified_duration: float
    convexity: float
    dv01: float
    yield_rate: float
    compounding: Compounding
    compounding_frequency: int


class YieldSolveResult(BaseModel):
    """Output of the yield-to-maturity root finder."""

    model_config = ConfigDict(frozen=True)

    yield_rate: float
    dirty_price: float
    clean_price: float
    accrued_interest: float
    iterations: int
    converged: bool
    method: Literal["newton_raphson", "brent", "bisection", "analytic_zero"]
    residual: float


class ElasticityObservation(BaseModel):
    """Single (price, quantity) observation for demand curve calibration."""

    model_config = ConfigDict(frozen=True)

    price: float = Field(..., gt=0.0)
    quantity: float = Field(..., gt=0.0)


class ElasticityResult(BaseModel):
    """Calibrated price elasticity of demand model diagnostics."""

    model_config = ConfigDict(frozen=True)

    model_type: Literal["constant_elasticity", "semi_log"]
    elasticity: float
    elasticity_std_error: float
    intercept: float
    intercept_std_error: float
    scale_a: float
    r_squared: float
    observations: int
    revenue_maximizing_price: float | None = None
    revenue_maximizing_note: str


class BatchPricingResult(BaseModel):
    """Container for vectorized batch pricing outputs."""

    model_config = ConfigDict(frozen=True)

    count: int
    dirty_prices: list[float]
    clean_prices: list[float]
    accrued_interests: list[float]
    macaulay_durations: list[float]
    modified_durations: list[float]
    convexities: list[float]
    dv01s: list[float]

"""Bond pricing engine supporting yield-based and zero-curve discounting."""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import date

from bondengine.calendar import BusinessCalendar
from bondengine.daycount import year_fraction
from bondengine.models import (
    Bond,
    CashFlow,
    Compounding,
    DayCountConvention,
    Frequency,
    InvalidInputError,
    MarketData,
    PricingResult,
    ZeroCurvePoint,
)
from bondengine.schedule import generate_schedule


def resolve_compounding_frequency(bond: Bond, market_data: MarketData) -> int:
    """Resolve effective annual compounding frequency for yield calculations."""
    if market_data.compounding == Compounding.ANNUAL:
        return 1
    if market_data.compounding == Compounding.CONTINUOUS:
        return 1
    if market_data.compounding_frequency is not None:
        return market_data.compounding_frequency
    if bond.frequency != Frequency.ZERO:
        return int(bond.frequency)
    return 2


def accrued_interest(
    bond: Bond,
    settlement_date: date,
    schedule: Sequence[CashFlow] | None = None,
    calendar: BusinessCalendar | None = None,
) -> float:
    """Compute accrued interest on `settlement_date` (0.0 on coupon dates and zero-coupons)."""
    if bond.frequency == Frequency.ZERO:
        return 0.0
    if settlement_date <= bond.issue_date or settlement_date >= bond.maturity_date:
        return 0.0

    cfs = schedule if schedule is not None else generate_schedule(bond, calendar=calendar)
    for cf in cfs:
        if cf.accrual_start <= settlement_date < cf.accrual_end:
            if settlement_date == cf.accrual_start:
                return 0.0
            alpha = year_fraction(
                cf.accrual_start,
                settlement_date,
                bond.day_count,
                ref_start=cf.ref_start,
                ref_end=cf.ref_end,
                frequency=int(bond.frequency),
            )
            return cf.outstanding_principal * bond.coupon_rate * alpha
    return 0.0


def future_cash_flows_and_times(
    bond: Bond,
    settlement_date: date,
    schedule: Sequence[CashFlow] | None = None,
    calendar: BusinessCalendar | None = None,
) -> tuple[list[CashFlow], list[float]]:
    """Return remaining cash flows (`payment_date > settlement_date`) and sequential times in years."""
    cfs = list(schedule) if schedule is not None else generate_schedule(bond, calendar=calendar)
    future = [cf for cf in cfs if cf.payment_date > settlement_date]
    if not future:
        return [], []

    times: list[float] = []
    if bond.frequency == Frequency.ZERO:
        dc = (
            DayCountConvention.ACT_ACT_ISDA
            if bond.day_count == DayCountConvention.ACT_ACT_ICMA
            else bond.day_count
        )
        times.append(year_fraction(settlement_date, future[0].payment_date, dc))
        return future, times

    freq = int(bond.frequency)
    first = future[0]
    t_cum = year_fraction(
        settlement_date,
        first.payment_date,
        bond.day_count,
        ref_start=first.ref_start,
        ref_end=first.ref_end,
        frequency=freq,
    )
    times.append(t_cum)

    for prev_cf, cur_cf in zip(future, future[1:], strict=False):
        dt_frac = year_fraction(
            prev_cf.payment_date,
            cur_cf.payment_date,
            bond.day_count,
            ref_start=cur_cf.ref_start,
            ref_end=cur_cf.ref_end,
            frequency=freq,
        )
        t_cum += dt_frac
        times.append(t_cum)

    return future, times


def discount_factor(
    rate: float,
    time_years: float,
    compounding: Compounding,
    compounding_frequency: int,
) -> float:
    """Compute the discount factor DF(t) for a given rate, time, and compounding convention."""
    if not math.isfinite(rate) or not math.isfinite(time_years):
        raise InvalidInputError("Rate and time_years must be finite")
    if time_years == 0.0:
        return 1.0

    if compounding == Compounding.CONTINUOUS:
        return math.exp(-rate * time_years)
    if compounding == Compounding.ANNUAL:
        base = 1.0 + rate
        if base <= 0.0:
            raise InvalidInputError(f"Annual yield {rate} violates domain (must be > -1.0)")
        return base ** (-time_years)
    if compounding == Compounding.PERIODIC:
        base = 1.0 + rate / compounding_frequency
        if base <= 0.0:
            raise InvalidInputError(
                f"Periodic yield {rate} violates domain (must be > -{compounding_frequency}.0)"
            )
        return base ** (-compounding_frequency * time_years)

    raise InvalidInputError(
        f"Unsupported compounding convention: {compounding}"
    )  # pragma: no cover


def interpolate_zero_rate(
    tenor_years: float,
    zero_curve: Sequence[ZeroCurvePoint],
) -> float:
    """Piecewise-linear zero-rate interpolation with flat extrapolation at endpoints."""
    if not zero_curve:
        raise InvalidInputError("zero_curve cannot be empty")
    if tenor_years <= zero_curve[0].tenor_years:
        return zero_curve[0].rate
    if tenor_years >= zero_curve[-1].tenor_years:
        return zero_curve[-1].rate

    for left, right in zip(zero_curve, zero_curve[1:], strict=False):
        if left.tenor_years <= tenor_years <= right.tenor_years:
            span = right.tenor_years - left.tenor_years
            weight = (tenor_years - left.tenor_years) / span
            return left.rate + weight * (right.rate - left.rate)
    return zero_curve[-1].rate  # pragma: no cover


def price_from_yield_raw(
    cash_flow_amounts: Sequence[float],
    times_years: Sequence[float],
    yield_rate: float,
    compounding: Compounding,
    compounding_frequency: int,
) -> float:
    """Compute dirty present value from cash-flow amounts and times in years."""
    pvs = [
        amt * discount_factor(yield_rate, t, compounding, compounding_frequency)
        for amt, t in zip(cash_flow_amounts, times_years, strict=True)
    ]
    return math.fsum(pvs)


def price_bond(
    bond: Bond,
    market_data: MarketData,
    schedule: Sequence[CashFlow] | None = None,
    calendar: BusinessCalendar | None = None,
) -> PricingResult:
    """Price a bond from either `market_data.yield_rate` or `market_data.zero_curve`."""
    if market_data.settlement_date > bond.maturity_date:
        raise InvalidInputError(
            f"settlement_date ({market_data.settlement_date}) cannot be after maturity_date ({bond.maturity_date})"
        )

    cfs = list(schedule) if schedule is not None else generate_schedule(bond, calendar=calendar)
    future_cfs, times = future_cash_flows_and_times(
        bond, market_data.settlement_date, schedule=cfs, calendar=calendar
    )
    accrued = accrued_interest(bond, market_data.settlement_date, schedule=cfs, calendar=calendar)
    comp_freq = resolve_compounding_frequency(bond, market_data)

    if not future_cfs:
        return PricingResult(
            dirty_price=0.0,
            clean_price=0.0,
            accrued_interest=0.0,
            yield_rate=market_data.yield_rate,
            compounding=market_data.compounding,
            compounding_frequency=comp_freq,
            settlement_date=market_data.settlement_date,
            remaining_cash_flows=0,
        )

    amounts = [cf.total_amount for cf in future_cfs]

    if market_data.yield_rate is not None:
        dirty = price_from_yield_raw(
            amounts,
            times,
            market_data.yield_rate,
            market_data.compounding,
            comp_freq,
        )
        used_yield: float | None = market_data.yield_rate
    elif market_data.zero_curve is not None:
        pvs = [
            amt
            * discount_factor(
                interpolate_zero_rate(t, market_data.zero_curve),
                t,
                market_data.compounding,
                comp_freq,
            )
            for amt, t in zip(amounts, times, strict=True)
        ]
        dirty = math.fsum(pvs)
        used_yield = None
    else:
        raise InvalidInputError("MarketData must provide either yield_rate or zero_curve to price")

    return PricingResult(
        dirty_price=dirty,
        clean_price=dirty - accrued,
        accrued_interest=accrued,
        yield_rate=used_yield,
        compounding=market_data.compounding,
        compounding_frequency=comp_freq,
        settlement_date=market_data.settlement_date,
        remaining_cash_flows=len(future_cfs),
    )

"""Analytical fixed-income risk metrics (duration, convexity, DV01) and finite-difference checks."""

from __future__ import annotations

import math
from collections.abc import Sequence

from bondengine.calendar import BusinessCalendar
from bondengine.models import Bond, CashFlow, Compounding, InvalidInputError, MarketData, RiskResult
from bondengine.pricing import (
    discount_factor,
    future_cash_flows_and_times,
    price_from_yield_raw,
    resolve_compounding_frequency,
)
from bondengine.schedule import generate_schedule
from bondengine.yield_solver import solve_yield


def calculate_risk(
    bond: Bond,
    market_data: MarketData,
    schedule: Sequence[CashFlow] | None = None,
    calendar: BusinessCalendar | None = None,
) -> RiskResult:
    """Compute analytical Macaulay duration, modified duration, convexity, and DV01."""
    if market_data.settlement_date > bond.maturity_date:
        raise InvalidInputError("settlement_date cannot be after maturity_date")

    cfs = list(schedule) if schedule is not None else generate_schedule(bond, calendar=calendar)
    future_cfs, times = future_cash_flows_and_times(
        bond, market_data.settlement_date, schedule=cfs, calendar=calendar
    )
    comp = market_data.compounding
    comp_freq = resolve_compounding_frequency(bond, market_data)

    if market_data.yield_rate is not None:
        y = market_data.yield_rate
    elif market_data.dirty_price is not None or market_data.clean_price is not None:
        y = solve_yield(bond, market_data, schedule=cfs, calendar=calendar).yield_rate
    else:
        raise InvalidInputError(
            "MarketData must supply yield_rate or dirty_price/clean_price for risk metrics"
        )

    if not future_cfs:
        return RiskResult(
            dirty_price=0.0,
            macaulay_duration=0.0,
            modified_duration=0.0,
            convexity=0.0,
            dv01=0.0,
            yield_rate=y,
            compounding=comp,
            compounding_frequency=comp_freq,
        )

    pvs: list[float] = []
    weighted_t: list[float] = []
    conv_terms: list[float] = []

    for cf, t in zip(future_cfs, times, strict=True):
        df = discount_factor(y, t, comp, comp_freq)
        pv = cf.total_amount * df
        pvs.append(pv)
        weighted_t.append(t * pv)
        if comp == Compounding.CONTINUOUS:
            conv_terms.append((t * t) * pv)
        elif comp == Compounding.ANNUAL:
            conv_terms.append(t * (t + 1.0) * pv)
        else:
            conv_terms.append(t * (t + 1.0 / comp_freq) * pv)

    dirty = math.fsum(pvs)
    if dirty <= 0.0:
        raise InvalidInputError("Bond dirty price must be positive to compute duration")

    mac_dur = math.fsum(weighted_t) / dirty
    if comp == Compounding.CONTINUOUS:
        mod_dur = mac_dur
        convexity = math.fsum(conv_terms) / dirty
    elif comp == Compounding.ANNUAL:
        base = 1.0 + y
        mod_dur = mac_dur / base
        convexity = math.fsum(conv_terms) / (dirty * base * base)
    else:
        base = 1.0 + y / comp_freq
        mod_dur = mac_dur / base
        convexity = math.fsum(conv_terms) / (dirty * base * base)

    dv01 = dirty * mod_dur * 1e-4

    return RiskResult(
        dirty_price=dirty,
        macaulay_duration=mac_dur,
        modified_duration=mod_dur,
        convexity=convexity,
        dv01=dv01,
        yield_rate=y,
        compounding=comp,
        compounding_frequency=comp_freq,
    )


def finite_difference_risk(
    bond: Bond,
    market_data: MarketData,
    bump_bps: float = 0.1,
    schedule: Sequence[CashFlow] | None = None,
    calendar: BusinessCalendar | None = None,
) -> dict[str, float]:
    """Verify duration, convexity, and DV01 via central finite-difference yield bumps."""
    if market_data.yield_rate is None:
        raise InvalidInputError("MarketData.yield_rate is required for finite-difference bumps")
    dy = bump_bps * 1e-4
    if dy <= 0.0:
        raise InvalidInputError("bump_bps must be positive")

    cfs = list(schedule) if schedule is not None else generate_schedule(bond, calendar=calendar)
    future_cfs, times = future_cash_flows_and_times(
        bond, market_data.settlement_date, schedule=cfs, calendar=calendar
    )
    amounts = [cf.total_amount for cf in future_cfs]
    comp = market_data.compounding
    comp_freq = resolve_compounding_frequency(bond, market_data)
    y = market_data.yield_rate

    p0 = price_from_yield_raw(amounts, times, y, comp, comp_freq)
    p_up = price_from_yield_raw(amounts, times, y + dy, comp, comp_freq)
    p_dn = price_from_yield_raw(amounts, times, y - dy, comp, comp_freq)

    dp_dy = (p_up - p_dn) / (2.0 * dy)
    d2p_dy2 = (p_up - 2.0 * p0 + p_dn) / (dy * dy)

    mod_dur = -dp_dy / p0
    convexity = d2p_dy2 / p0
    dv01 = -dp_dy * 1e-4

    return {
        "dirty_price": p0,
        "modified_duration": mod_dur,
        "convexity": convexity,
        "dv01": dv01,
    }

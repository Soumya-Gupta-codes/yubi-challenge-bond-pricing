"""Yield-to-maturity solver using safeguarded Newton-Raphson with Brent/bisection fallback."""

from __future__ import annotations

import math
from collections.abc import Sequence

from bondengine.calendar import BusinessCalendar
from bondengine.models import (
    Bond,
    CashFlow,
    Compounding,
    ConvergenceError,
    InvalidInputError,
    MarketData,
    YieldSolveResult,
)
from bondengine.pricing import (
    accrued_interest,
    discount_factor,
    future_cash_flows_and_times,
    resolve_compounding_frequency,
)
from bondengine.schedule import generate_schedule


def _price_and_derivative(
    amounts: Sequence[float],
    times: Sequence[float],
    yield_rate: float,
    compounding: Compounding,
    comp_freq: int,
) -> tuple[float, float]:
    """Return `(dirty_price, dP/dy)` at `yield_rate`."""
    pvs: list[float] = []
    dpvs: list[float] = []

    if compounding == Compounding.CONTINUOUS:
        for amt, t in zip(amounts, times, strict=True):
            df = discount_factor(yield_rate, t, compounding, comp_freq)
            pv = amt * df
            pvs.append(pv)
            dpvs.append(-t * pv)
    elif compounding == Compounding.ANNUAL:
        inv_1py = 1.0 / (1.0 + yield_rate)
        for amt, t in zip(amounts, times, strict=True):
            df = discount_factor(yield_rate, t, compounding, comp_freq)
            pv = amt * df
            pvs.append(pv)
            dpvs.append(-t * pv * inv_1py)
    else:
        inv_base = 1.0 / (1.0 + yield_rate / comp_freq)
        for amt, t in zip(amounts, times, strict=True):
            df = discount_factor(yield_rate, t, compounding, comp_freq)
            pv = amt * df
            pvs.append(pv)
            dpvs.append(-t * pv * inv_base)

    return math.fsum(pvs), math.fsum(dpvs)


def _domain_floor(compounding: Compounding, comp_freq: int) -> float:
    if compounding == Compounding.PERIODIC:
        return -float(comp_freq) + 1e-8
    if compounding == Compounding.ANNUAL:
        return -1.0 + 1e-8
    return -50.0


def solve_yield(
    bond: Bond,
    market_data: MarketData,
    schedule: Sequence[CashFlow] | None = None,
    calendar: BusinessCalendar | None = None,
    tol: float = 1e-12,
    max_iter: int = 100,
) -> YieldSolveResult:
    """Solve yield to maturity from `dirty_price` or `clean_price`."""
    if market_data.settlement_date > bond.maturity_date:
        raise InvalidInputError("settlement_date cannot be after maturity_date")

    if market_data.dirty_price is None and market_data.clean_price is None:
        raise InvalidInputError("MarketData must provide dirty_price or clean_price to solve yield")

    cfs = list(schedule) if schedule is not None else generate_schedule(bond, calendar=calendar)
    accrued = accrued_interest(bond, market_data.settlement_date, schedule=cfs, calendar=calendar)

    if market_data.dirty_price is not None:
        target_dirty = market_data.dirty_price
    else:
        assert market_data.clean_price is not None
        target_dirty = market_data.clean_price + accrued

    if not math.isfinite(target_dirty) or target_dirty <= 0.0:
        raise InvalidInputError(
            f"Target dirty price must be positive and finite, got {target_dirty}"
        )

    future_cfs, times = future_cash_flows_and_times(
        bond, market_data.settlement_date, schedule=cfs, calendar=calendar
    )
    if not future_cfs:
        raise ConvergenceError(
            "Cannot solve yield: no future cash flows remain after settlement_date"
        )

    amounts = [cf.total_amount for cf in future_cfs]
    comp = market_data.compounding
    comp_freq = resolve_compounding_frequency(bond, market_data)

    # Closed-form exact solution when only a single cash flow remains
    if len(amounts) == 1:
        t0 = times[0]
        if t0 <= 0.0:
            raise ConvergenceError("Remaining cash flow must have positive time to payment")
        ratio = amounts[0] / target_dirty
        if comp == Compounding.CONTINUOUS:
            y_exact = math.log(ratio) / t0
        elif comp == Compounding.ANNUAL:
            y_exact = ratio ** (1.0 / t0) - 1.0
        else:
            y_exact = comp_freq * (ratio ** (1.0 / (comp_freq * t0)) - 1.0)
        p_check, _ = _price_and_derivative(amounts, times, y_exact, comp, comp_freq)
        return YieldSolveResult(
            yield_rate=y_exact,
            dirty_price=p_check,
            clean_price=p_check - accrued,
            accrued_interest=accrued,
            iterations=0,
            converged=True,
            method="analytic_zero",
            residual=p_check - target_dirty,
        )

    # Multi-cash-flow root finding: f(y) = P(y) - target_dirty (strictly decreasing in y)
    y_floor = _domain_floor(comp, comp_freq)
    low = max(y_floor, min(-0.05, bond.coupon_rate - 0.15))
    high = max(0.25, bond.coupon_rate + 0.25)

    def eval_f(y: float) -> tuple[float, float]:
        p, dp = _price_and_derivative(amounts, times, y, comp, comp_freq)
        return p - target_dirty, dp

    f_low, _ = eval_f(low)
    for _ in range(60):
        if f_low >= 0.0:
            break
        if comp == Compounding.CONTINUOUS:
            low = max(y_floor, low * 2.0 - 0.5)
        else:
            pole = -float(comp_freq) if comp == Compounding.PERIODIC else -1.0
            low = 0.5 * (low + pole)
        if low <= y_floor + 1e-12:
            f_low, _ = eval_f(low)
            break
        f_low, _ = eval_f(low)

    if f_low < 0.0:
        raise ConvergenceError(
            f"Target dirty price {target_dirty:.6f} exceeds maximum achievable price near yield floor"
        )

    f_high, _ = eval_f(high)
    for _ in range(60):
        if f_high <= 0.0:
            break
        high = high * 2.0 + 0.25
        if high > 1e6:
            break
        f_high, _ = eval_f(high)

    if f_high > 0.0:
        raise ConvergenceError(
            f"Target dirty price {target_dirty:.6f} is too low to bracket yield within solver bounds"
        )

    if abs(f_low) <= tol:
        return YieldSolveResult(
            yield_rate=low,
            dirty_price=target_dirty + f_low,
            clean_price=target_dirty + f_low - accrued,
            accrued_interest=accrued,
            iterations=0,
            converged=True,
            method="bisection",
            residual=f_low,
        )
    if abs(f_high) <= tol:
        return YieldSolveResult(
            yield_rate=high,
            dirty_price=target_dirty + f_high,
            clean_price=target_dirty + f_high - accrued,
            accrued_interest=accrued,
            iterations=0,
            converged=True,
            method="bisection",
            residual=f_high,
        )

    # Initial guess inside (low, high)
    y = min(max(bond.coupon_rate, low + 1e-4 * (high - low)), high - 1e-4 * (high - low))
    prev_step = abs(high - low)
    step = prev_step
    used_fallback = False

    for it in range(1, max_iter + 1):
        val, deriv = eval_f(y)
        if abs(val) <= tol or abs(high - low) <= tol:
            p_final = target_dirty + val
            return YieldSolveResult(
                yield_rate=y,
                dirty_price=p_final,
                clean_price=p_final - accrued,
                accrued_interest=accrued,
                iterations=it,
                converged=True,
                method="brent" if used_fallback else "newton_raphson",
                residual=val,
            )

        if val > 0.0:
            low = y
            f_low = val
        else:
            high = y
            f_high = val

        # Safeguarded Newton step: stay strictly inside (low, high) and converge faster than bisection
        newton_ok = False
        if abs(deriv) > 1e-18:
            cand = y - val / deriv
            if low < cand < high:
                new_step = abs(cand - y)
                if new_step < 0.75 * prev_step:
                    prev_step = step
                    step = new_step
                    y = cand
                    newton_ok = True

        if not newton_ok:
            used_fallback = True
            prev_step = step
            # Secant / false-position blend with bisection safety guard
            if abs(f_high - f_low) > 1e-18:
                sec = low - f_low * (high - low) / (f_high - f_low)
                mid = 0.5 * (low + high)
                # Only accept secant if it is near the interior; else bisect
                margin = 0.1 * (high - low)
                y_next = sec if (low + margin < sec < high - margin) else mid
            else:
                y_next = 0.5 * (low + high)
            step = abs(y_next - y)
            y = y_next

    # Final check after loop
    val, _ = eval_f(y)
    if abs(val) <= max(tol * 10.0, 1e-10):
        p_final = target_dirty + val
        return YieldSolveResult(
            yield_rate=y,
            dirty_price=p_final,
            clean_price=p_final - accrued,
            accrued_interest=accrued,
            iterations=max_iter,
            converged=True,
            method="brent" if used_fallback else "newton_raphson",
            residual=val,
        )

    raise ConvergenceError(
        f"Yield solver did not converge within {max_iter} iterations (residual={val:.3e})"
    )

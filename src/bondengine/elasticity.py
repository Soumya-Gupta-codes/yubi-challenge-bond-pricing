"""Price elasticity of demand calibration, analytical metrics, and yield-shift impact."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from bondengine.calendar import BusinessCalendar
from bondengine.models import (
    Bond,
    ElasticityObservation,
    ElasticityResult,
    InvalidInputError,
    MarketData,
)
from bondengine.pricing import price_bond


@dataclass(frozen=True)
class CalibratedDemandModel:
    """Calibrated demand curve supporting prediction, elasticity, and yield-shift analysis."""

    result: ElasticityResult

    def predict_quantity(self, price: float) -> float:
        """Predict demand quantity at `price`."""
        if price <= 0.0 or not math.isfinite(price):
            raise InvalidInputError(f"Price must be finite and positive, got {price}")
        if self.result.model_type == "constant_elasticity":
            return self.result.scale_a * (price ** (-self.result.elasticity))
        # Semi-log: Q(P) = A * exp(-beta * P) where beta = elasticity_slope
        beta = math.exp(self.result.intercept)  # unused placeholder guard
        _ = beta
        # For semi_log we store beta in `elasticity` (at P=1) and scale_a = exp(intercept)
        return self.result.scale_a * math.exp(-self.result.elasticity * price)

    def point_elasticity(self, price: float) -> float:
        """Return point price elasticity of demand (-d ln Q / d ln P) at `price`."""
        if price <= 0.0 or not math.isfinite(price):
            raise InvalidInputError(f"Price must be finite and positive, got {price}")
        if self.result.model_type == "constant_elasticity":
            return self.result.elasticity
        return self.result.elasticity * price


def calibrate_constant_elasticity(
    observations: Sequence[ElasticityObservation],
    min_price: float | None = None,
    max_price: float | None = None,
) -> CalibratedDemandModel:
    """Calibrate Q(P) = A * P^(-epsilon) via log-log OLS with standard errors.

    Assumptions:
    - Observations are independent (price, quantity) pairs with P > 0, Q > 0.
    - Multiplicative log-normal disturbance: ln(Q_i) = ln(A) - epsilon * ln(P_i) + u_i.
    - Under pure constant elasticity, revenue R(P) = A * P^(1 - epsilon) is monotonic in P
      unless epsilon == 1; therefore, when [min_price, max_price] bounds are provided,
      revenue_maximizing_price returns the maximizing boundary (or midpoint if unit-elastic).
    """
    if len(observations) < 3:
        raise InvalidInputError(
            "At least 3 (price, quantity) observations are required for OLS with standard errors"
        )

    prices = np.array([obs.price for obs in observations], dtype=np.float64)
    quantities = np.array([obs.quantity for obs in observations], dtype=np.float64)

    x = np.log(prices)
    y = np.log(quantities)

    x_mean = float(np.mean(x))
    y_mean = float(np.mean(y))
    dx = x - x_mean
    dy = y - y_mean

    s_xx = float(np.dot(dx, dx))
    if s_xx <= 1e-18:
        raise InvalidInputError("Price observations must vary to identify elasticity")

    s_xy = float(np.dot(dx, dy))
    s_yy = float(np.dot(dy, dy))

    slope = s_xy / s_xx  # -epsilon
    intercept = y_mean - slope * x_mean
    epsilon = -slope
    scale_a = math.exp(intercept)

    residuals = y - (intercept + slope * x)
    ssr = float(np.dot(residuals, residuals))
    n = len(observations)
    sigma2 = ssr / (n - 2)

    se_epsilon = math.sqrt(sigma2 / s_xx)
    se_intercept = math.sqrt(sigma2 * (1.0 / n + (x_mean * x_mean) / s_xx))
    r_squared = 1.0 - (ssr / s_yy) if s_yy > 1e-18 else 1.0

    rev_max_price: float | None = None
    if min_price is not None and max_price is not None:
        if min_price <= 0.0 or max_price < min_price:
            raise InvalidInputError("Price bounds must satisfy 0 < min_price <= max_price")
        if abs(epsilon - 1.0) <= 1e-9:
            rev_max_price = 0.5 * (min_price + max_price)
            rev_note = (
                "Unit elastic (epsilon ~= 1): revenue is invariant across [min_price, max_price]."
            )
        elif epsilon < 1.0:
            rev_max_price = float(max_price)
            rev_note = (
                "Inelastic demand (epsilon < 1): revenue R(P)=A*P^(1-eps) increases with price; "
                "maximized at upper bound."
            )
        else:
            rev_max_price = float(min_price)
            rev_note = (
                "Elastic demand (epsilon > 1): revenue R(P)=A*P^(1-eps) decreases with price; "
                "maximized at lower bound."
            )
    else:
        rev_note = (
            "Constant-elasticity revenue R(P)=A*P^(1-eps) has no unconstrained finite interior "
            "maximum unless epsilon == 1; supply [min_price, max_price] or use semi_log model."
        )

    res = ElasticityResult(
        model_type="constant_elasticity",
        elasticity=epsilon,
        elasticity_std_error=se_epsilon,
        intercept=intercept,
        intercept_std_error=se_intercept,
        scale_a=scale_a,
        r_squared=r_squared,
        observations=n,
        revenue_maximizing_price=rev_max_price,
        revenue_maximizing_note=rev_note,
    )
    return CalibratedDemandModel(result=res)


def calibrate_semi_log_demand(
    observations: Sequence[ElasticityObservation],
) -> CalibratedDemandModel:
    """Calibrate Q(P) = A * exp(-beta * P) via semi-log OLS: ln(Q) = ln(A) - beta * P.

    Point elasticity is epsilon(P) = beta * P, yielding an interior revenue-maximizing
    price P* = 1 / beta (where epsilon(P*) == 1) whenever beta > 0.
    """
    if len(observations) < 3:
        raise InvalidInputError(
            "At least 3 (price, quantity) observations are required for OLS with standard errors"
        )

    prices = np.array([obs.price for obs in observations], dtype=np.float64)
    quantities = np.array([obs.quantity for obs in observations], dtype=np.float64)

    x = prices
    y = np.log(quantities)

    x_mean = float(np.mean(x))
    y_mean = float(np.mean(y))
    dx = x - x_mean
    dy = y - y_mean

    s_xx = float(np.dot(dx, dx))
    if s_xx <= 1e-18:
        raise InvalidInputError("Price observations must vary to calibrate semi-log demand")

    s_xy = float(np.dot(dx, dy))
    s_yy = float(np.dot(dy, dy))

    slope = s_xy / s_xx  # -beta
    intercept = y_mean - slope * x_mean
    beta = -slope
    scale_a = math.exp(intercept)

    residuals = y - (intercept + slope * x)
    ssr = float(np.dot(residuals, residuals))
    n = len(observations)
    sigma2 = ssr / (n - 2)

    se_beta = math.sqrt(sigma2 / s_xx)
    se_intercept = math.sqrt(sigma2 * (1.0 / n + (x_mean * x_mean) / s_xx))
    r_squared = 1.0 - (ssr / s_yy) if s_yy > 1e-18 else 1.0

    if beta > 0.0:
        rev_max_price: float | None = 1.0 / beta
        rev_note = "Semi-log interior optimum P* = 1 / beta where point elasticity equals 1.0."
    else:
        rev_max_price = None
        rev_note = "Estimated price slope beta <= 0; no finite interior revenue maximum."

    res = ElasticityResult(
        model_type="semi_log",
        elasticity=beta,
        elasticity_std_error=se_beta,
        intercept=intercept,
        intercept_std_error=se_intercept,
        scale_a=scale_a,
        r_squared=r_squared,
        observations=n,
        revenue_maximizing_price=rev_max_price,
        revenue_maximizing_note=rev_note,
    )
    return CalibratedDemandModel(result=res)


def arc_elasticity(p1: float, q1: float, p2: float, q2: float) -> float:
    """Compute midpoint arc price elasticity of demand between (p1, q1) and (p2, q2)."""
    if p1 <= 0.0 or p2 <= 0.0 or q1 <= 0.0 or q2 <= 0.0:
        raise InvalidInputError("Prices and quantities must be strictly positive")
    if p1 == p2:
        raise InvalidInputError("p1 and p2 must differ to compute arc elasticity")
    pct_q = (q2 - q1) / (0.5 * (q1 + q2))
    pct_p = (p2 - p1) / (0.5 * (p1 + p2))
    return -(pct_q / pct_p)


def logistic_demand_from_yield(
    yield_rate: float,
    q_max: float = 1000.0,
    steepness_k: float = 50.0,
    midpoint_yield: float = 0.06,
) -> float:
    """Logistic investor demand model as a function of yield: Q(y) = Q_max / (1 + exp(-k*(y - y0)))."""
    if q_max <= 0.0 or steepness_k <= 0.0:
        raise InvalidInputError("q_max and steepness_k must be positive")
    exponent = -steepness_k * (yield_rate - midpoint_yield)
    if exponent > 700.0:
        return 0.0
    if exponent < -700.0:
        return float(q_max)
    return float(q_max / (1.0 + math.exp(exponent)))


def demand_impact_of_yield_shift(
    bond: Bond,
    market_data: MarketData,
    model: CalibratedDemandModel,
    yield_shift_bps: float,
    calendar: BusinessCalendar | None = None,
) -> dict[str, float]:
    """Quantify price, demand quantity, and issuance proceeds impact of a parallel yield shift."""
    if market_data.yield_rate is None:
        raise InvalidInputError(
            "MarketData.yield_rate is required to compute yield-shift demand impact"
        )

    base_pricing = price_bond(bond, market_data, calendar=calendar)
    shifted_md = market_data.model_copy(
        update={"yield_rate": market_data.yield_rate + yield_shift_bps * 1e-4}
    )
    shifted_pricing = price_bond(bond, shifted_md, calendar=calendar)

    p0 = base_pricing.dirty_price
    p1 = shifted_pricing.dirty_price
    q0 = model.predict_quantity(p0)
    q1 = model.predict_quantity(p1)

    proceeds0 = p0 * q0
    proceeds1 = p1 * q1

    return {
        "base_yield": market_data.yield_rate,
        "shifted_yield": float(shifted_md.yield_rate or 0.0),
        "yield_shift_bps": float(yield_shift_bps),
        "base_dirty_price": p0,
        "shifted_dirty_price": p1,
        "price_change_pct": ((p1 - p0) / p0) * 100.0,
        "base_quantity": q0,
        "shifted_quantity": q1,
        "quantity_change": q1 - q0,
        "quantity_change_pct": ((q1 - q0) / q0) * 100.0,
        "base_proceeds": proceeds0,
        "shifted_proceeds": proceeds1,
        "proceeds_change_pct": ((proceeds1 - proceeds0) / proceeds0) * 100.0,
        "point_elasticity_at_base": model.point_elasticity(p0),
    }

"""FastAPI REST layer and single-page UI server for the bond pricing engine."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field, model_validator

from bondengine import __version__
from bondengine.batch import price_batch
from bondengine.elasticity import (
    arc_elasticity,
    calibrate_constant_elasticity,
    calibrate_semi_log_demand,
    demand_impact_of_yield_shift,
)
from bondengine.models import (
    BatchPricingResult,
    Bond,
    BondEngineError,
    CashFlow,
    ConvergenceError,
    ElasticityObservation,
    ElasticityResult,
    InvalidInputError,
    MarketData,
    PricingResult,
    RiskResult,
    YieldSolveResult,
)
from bondengine.pricing import price_bond
from bondengine.risk import calculate_risk
from bondengine.schedule import generate_schedule
from bondengine.yield_solver import solve_yield

_STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="Yubi High-Precision Bond Pricing Engine",
    version=__version__,
    description=(
        "Deterministic fixed-income pricing, yield-to-maturity root-finding, "
        "duration/convexity/DV01 risk analytics, price elasticity calibration, "
        "and vectorized NumPy batch valuation."
    ),
)


class BondMarketRequest(BaseModel):
    """Combined bond term sheet and market data request payload."""

    bond: Bond
    market_data: MarketData


class ScheduleRequest(BaseModel):
    """Request payload for cash-flow schedule generation."""

    bond: Bond


class ScheduleResponse(BaseModel):
    """Response payload for generated cash-flow schedule."""

    count: int
    total_coupons: float
    total_principal: float
    cash_flows: list[CashFlow]


class ArcPair(BaseModel):
    """Two price-quantity points for midpoint arc elasticity."""

    p1: float = Field(..., gt=0.0)
    q1: float = Field(..., gt=0.0)
    p2: float = Field(..., gt=0.0)
    q2: float = Field(..., gt=0.0)


class ElasticityRequest(BaseModel):
    """Request payload for demand curve calibration and yield-shift demand impact."""

    observations: list[ElasticityObservation] = Field(..., min_length=3)
    model_type: Literal["constant_elasticity", "semi_log"] = "constant_elasticity"
    min_price: float | None = Field(default=None, gt=0.0)
    max_price: float | None = Field(default=None, gt=0.0)
    arc_pair: ArcPair | None = None
    bond: Bond | None = None
    market_data: MarketData | None = None
    yield_shift_bps: float | None = None


class ElasticityResponse(BaseModel):
    """Response payload with calibrated elasticity metrics and optional impact simulation."""

    calibration: ElasticityResult
    arc_elasticity: float | None = None
    yield_shift_impact: dict[str, float] | None = None


class BatchPriceItem(BaseModel):
    """Single bond + market data entry in a batch request."""

    bond: Bond
    market_data: MarketData


class BatchPriceRequest(BaseModel):
    """Batch request supporting either `items` or parallel `bonds` + `market_data_list`."""

    items: list[BatchPriceItem] | None = None
    bonds: list[Bond] | None = None
    market_data_list: list[MarketData] | None = None

    @model_validator(mode="after")
    def _validate_shape(self) -> BatchPriceRequest:
        if self.items is not None:
            return self
        if self.bonds is not None and self.market_data_list is not None:
            if len(self.bonds) != len(self.market_data_list):
                raise ValueError("bonds and market_data_list must have equal length")
            return self
        raise ValueError("Provide either `items` or both `bonds` and `market_data_list`")


def _raise_http_for_domain_error(exc: BondEngineError) -> None:
    if isinstance(exc, ConvergenceError):
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if isinstance(exc, InvalidInputError):
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def serve_ui() -> HTMLResponse:
    """Serve the single-page interactive bond pricing workbench."""
    index_path = _STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="UI asset not found")
    return HTMLResponse(content=index_path.read_text(encoding="utf-8"))


@app.get("/health")
def health() -> dict[str, Any]:
    """Health check endpoint."""
    return {"status": "ok", "version": __version__}


@app.post("/price", response_model=PricingResult)
def api_price(req: BondMarketRequest) -> PricingResult:
    """Calculate dirty price, clean price, and accrued interest from yield or zero curve."""
    try:
        return price_bond(req.bond, req.market_data)
    except BondEngineError as exc:
        _raise_http_for_domain_error(exc)
        raise  # pragma: no cover


@app.post("/yield", response_model=YieldSolveResult)
def api_yield(req: BondMarketRequest) -> YieldSolveResult:
    """Solve yield to maturity from target clean or dirty price."""
    try:
        return solve_yield(req.bond, req.market_data)
    except BondEngineError as exc:
        _raise_http_for_domain_error(exc)
        raise  # pragma: no cover


@app.post("/risk", response_model=RiskResult)
def api_risk(req: BondMarketRequest) -> RiskResult:
    """Compute Macaulay duration, modified duration, convexity, and DV01."""
    try:
        return calculate_risk(req.bond, req.market_data)
    except BondEngineError as exc:
        _raise_http_for_domain_error(exc)
        raise  # pragma: no cover


@app.post("/schedule", response_model=ScheduleResponse)
def api_schedule(req: ScheduleRequest) -> ScheduleResponse:
    """Generate the full deterministic cash-flow schedule for a bond."""
    try:
        cfs = generate_schedule(req.bond)
        return ScheduleResponse(
            count=len(cfs),
            total_coupons=sum(cf.coupon_amount for cf in cfs),
            total_principal=sum(cf.principal_amount for cf in cfs),
            cash_flows=cfs,
        )
    except BondEngineError as exc:
        _raise_http_for_domain_error(exc)
        raise  # pragma: no cover


@app.post("/elasticity", response_model=ElasticityResponse)
def api_elasticity(req: ElasticityRequest) -> ElasticityResponse:
    """Calibrate price elasticity of demand and optionally evaluate yield-shift impact."""
    try:
        if req.model_type == "constant_elasticity":
            model = calibrate_constant_elasticity(
                req.observations, min_price=req.min_price, max_price=req.max_price
            )
        else:
            model = calibrate_semi_log_demand(req.observations)

        arc_val: float | None = None
        if req.arc_pair is not None:
            arc_val = arc_elasticity(
                req.arc_pair.p1, req.arc_pair.q1, req.arc_pair.p2, req.arc_pair.q2
            )

        impact: dict[str, float] | None = None
        if req.bond is not None and req.market_data is not None and req.yield_shift_bps is not None:
            impact = demand_impact_of_yield_shift(
                req.bond, req.market_data, model, req.yield_shift_bps
            )

        return ElasticityResponse(
            calibration=model.result,
            arc_elasticity=arc_val,
            yield_shift_impact=impact,
        )
    except BondEngineError as exc:
        _raise_http_for_domain_error(exc)
        raise  # pragma: no cover


@app.post("/batch-price", response_model=BatchPricingResult)
def api_batch_price(req: BatchPriceRequest) -> BatchPricingResult:
    """Price and compute risk metrics for a batch of bonds."""
    try:
        if req.items is not None:
            bonds = [item.bond for item in req.items]
            mds = [item.market_data for item in req.items]
        else:
            bonds = req.bonds or []
            mds = req.market_data_list or []
        return price_batch(bonds, mds)
    except BondEngineError as exc:
        _raise_http_for_domain_error(exc)
        raise  # pragma: no cover

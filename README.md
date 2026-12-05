# Yubi High-Precision Bond Pricing Engine

A deterministic, high-throughput fixed-income pricing, yield-to-maturity, analytical risk, price elasticity of demand, and vectorized batch valuation engine built for **Yubi Engineering Campus Challenge — Problem 1**.

---

## Architecture

```mermaid
flowchart LR
    CLI["CLI (bondengine demo / price)"] --> CORE
    API["FastAPI REST + Web UI (/)"] --> CORE
    BATCH["Vectorized NumPy Batch (batch.py)"] --> CORE

    subgraph CORE["Deterministic Fixed-Income Core (float64)"]
        M["models.py (Pydantic v2 Validation)"]
        DC["daycount.py (30/360, 30E/360, ACT/*, ICMA)"]
        CAL["calendar.py (India/NSE, Weekends, BDC, EOM)"]
        SCH["schedule.py (Stubs, Amortization, Zero-Coupon)"]
        PR["pricing.py (Dirty/Clean/Accrued, Zero Curve)"]
        YS["yield_solver.py (Safeguarded Newton + Brent)"]
        RK["risk.py (MacDur, ModDur, Convexity, DV01)"]
        EL["elasticity.py (Log-Log / Semi-Log / Logistic OLS)"]
        M --> DC --> CAL --> SCH --> PR --> YS --> RK
        PR --> EL
    end
```

## Execution Flow

1. **Term-Sheet & Market Validation (`models.py`)**: Strict Pydantic v2 models reject invalid maturities (`maturity <= issue`), negative coupons, non-finite numbers, invalid frequencies, non-monotonic zero curves, and excessive amortization.
2. **Calendar & Schedule Generation (`calendar.py`, `daycount.py`, `schedule.py`)**: Constructs unadjusted coupon dates anchored to maturity/issue to prevent day-of-month drift, applies end-of-month (EOM) snapping, adjusts business days (`Following`, `Modified Following`, `Preceding`, `Unadjusted`) against configurable holiday calendars (including `INDIA_NSE`), handles odd short/long stubs and equal/custom amortization, and computes ISDA/ICMA day-count year fractions.
3. **Valuation, Root-Finding & Risk (`pricing.py`, `yield_solver.py`, `risk.py`)**: Accumulates sequential period times for discounting (`PERIODIC`, `ANNUAL`, `CONTINUOUS`) or linearly interpolated zero curves, solves YTM via bracketed Newton-Raphson with secant/bisection fallback (and closed-form solution for single remaining cash flows), and computes exact analytical duration, convexity, and DV01 verified against central finite differences.
4. **Demand Elasticity (`elasticity.py`)**: Calibrates constant-elasticity ($Q = A \cdot P^{-\varepsilon}$) and semi-log ($Q = A e^{-\beta P}$) demand models via OLS with standard errors, midpoint arc elasticity, logistic demand-vs-yield, revenue-maximizing price, and yield-shift proceeds impact.
5. **Vectorized Batch Engine (`batch.py`)**: Compresses active future cash flows into 1D NumPy arrays inside bounded 25,000-bond chunks, matching scalar outputs within `<= 1e-12` relative/absolute tolerance while pricing 1M bonds in ~37.8s in pure Python/NumPy.

---

## Precision Choice: Controlled IEEE-754 `float64`

We use IEEE-754 `float64` with Shewchuk compensated summation (`math.fsum`) in the scalar path rather than `decimal.Decimal` because:
1. **Vectorized Scalar/Batch Parity**: NumPy operates natively in `float64`, allowing exact/1-ULP parity (`<= 1e-12` relative/absolute) between scalar and 1M-bond batch evaluations.
2. **Throughput**: `float64` executes in hardware FPUs without Python object overhead, enabling sub-200 µs scalar latency and 26k–32k bonds/sec batch throughput.
3. **Documented Tolerances**: YTM round-trip tolerance is `<= 1e-10`; QuantLib parity across 6 day-count conventions is `<= 1e-8`; scalar-vs-batch parity is `<= 1e-12` relative/absolute.

---

## Quick Start & Commands

### Local Virtual Environment
```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows:     .venv\Scripts\activate
pip install -r requirements-dev.txt
pip install --no-deps --no-build-isolation -e .
```

### One-Command Demo (`make run`)
Runs end-to-end valuation, zero-curve pricing, YTM round-trip, finite-difference risk verification, elasticity calibration, and a 10,000-bond batch timing on `data/`:
```bash
make run
# Or directly:
python -m bondengine demo
python -m bondengine price --bond data/sample_bonds.json --market data/sample_market_data.json
```

### Interactive Web UI & REST API
```bash
make serve
# Opens FastAPI + single-page workbench at http://localhost:8000/
# OpenAPI Swagger docs at http://localhost:8000/docs
```

### Tests, Coverage & Linting
```bash
make test    # pytest with branch coverage + QuantLib parity + Hypothesis invariants
make lint    # ruff check + black --check
make bench   # runs 1k..1M benchmark suite and updates benchmarks/results.md
```

### Docker (Python 3.11 Pinned Container)
```bash
docker build -t yubi-bondengine:latest .
docker run --rm yubi-bondengine:latest
# To launch the web UI + API server inside Docker:
docker run --rm -p 8000:8000 yubi-bondengine:latest uvicorn bondengine.api:app --host 0.0.0.0 --port 8000
```

---

## API Examples

```bash
curl -X POST http://localhost:8000/price \
  -H "Content-Type: application/json" \
  -d '{
    "bond": {
      "issue_date": "2024-01-15",
      "maturity_date": "2034-01-15",
      "coupon_rate": 0.0718,
      "frequency": 2,
      "face_value": 100.0,
      "day_count": "30E/360",
      "calendar_name": "INDIA_NSE",
      "business_day_convention": "MODIFIED_FOLLOWING"
    },
    "market_data": {
      "settlement_date": "2025-04-15",
      "yield_rate": 0.0685,
      "compounding": "PERIODIC"
    }
  }'
```

Endpoints exposed: `GET /`, `GET /health`, `POST /price`, `POST /yield`, `POST /risk`, `POST /schedule`, `POST /elasticity`, `POST /batch-price`.

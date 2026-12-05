# Problem 1: High-Precision Bond Pricing Engine

- **Candidate Name**: [Soumya Gupta]
- **Institution & Roll Identifier**: [VIT Bhopal | 23BSA10172]
- **GitHub Repository Link**: [https://github.com/Soumya-Gupta-codes/yubi-challenge-bond-pricing]
- **Target Commit Hash**: [a719a97fccc36e126318c36b059bd2424efbe9eb]

---

## 1. Problem Definition
Fixed-income platforms require deterministic, convention-accurate bond valuation across diverse schedules, holiday calendars, and settlement dates, paired with high-throughput portfolio batching and issuer demand modeling. Any drift in day-count fractions, coupon stubs, or root-finding near negative or distressed yields breaks accounting, hedging, and issuance pricing.

## 2. Solution Approach
Users supply bond terms (dates, coupon, frequency, day-count, calendar, BDC, EOM, stubs, amortization) and market inputs (yield, clean/dirty price, or zero curve) via CLI (`bondengine demo`/`price`), REST API, or the browser UI. The engine generates cash flows, prices from yield or zero curves, solves YTM, computes analytical risk, and calibrates demand elasticity.

**Trade-Offs**:
- **IEEE-754 `float64` vs `Decimal`**: Selected `float64` with `math.fsum` in scalar pricing so scalar and vectorized NumPy batch paths share identical binary64 arithmetic (`<= 1e-12` parity) without `Decimal` bottlenecks.
- **Pure NumPy + stdlib vs SciPy/pandas**: Implemented closed-form OLS and bracketed Newton-Raphson directly, keeping the production container lean and strictly pinned.

## 3. User Interface Design
FastAPI serves a single-page HTML + vanilla JS workbench at `/` with zero build or CDN dependencies. Users select presets (India 10Y G-Sec, US Corp 30/360, Zero-Coupon, Amortizing) or enter custom terms, toggle Yield-to-Price or Price-to-Yield, and view dirty/clean/accrued KPIs, duration/convexity/DV01, an inline SVG price–yield curve (via `/batch-price`), the cash-flow table, and an interactive elasticity/yield-shift panel.

## 4. System Architecture & Technical Approach
- **Schedule & Day-Count (`daycount.py`, `calendar.py`, `schedule.py`)**: Anchor-indexed month stepping prevents day-of-month drift on leap/31st dates. Supports `30/360` (US/NASD), `30U/360`, `30E/360`, `ACT/360`, `ACT/365F`, `ACT/ACT_ISDA`, and notional-period `ACT/ACT_ICMA`. Calendars handle weekends, configurable/India-NSE holidays, EOM, and `Following`/`Modified Following`/`Preceding`/`Unadjusted`.
- **Pricing & YTM (`pricing.py`, `yield_solver.py`)**: Accumulates sequential period times $t_k = t_{k-1} + \alpha_k$. Discounts via $(1+y/f)^{-f t}$, $(1+y)^{-t}$, $e^{-y t}$, or flat-extrapolated linear zero-curve interpolation. Accrued uses $\text{Principal} \cdot c \cdot \alpha(t_{\text{start}}, t_{\text{settle}})$. YTM uses closed-form inversion for single cash flows and safeguarded Newton-Raphson with secant/bisection fallback elsewhere.
- **Risk (`risk.py`)**: Analytical $D_{\text{mac}} = \frac{1}{P}\sum t_i PV_i$, $D_{\text{mod}} = D_{\text{mac}}/(1+y/f)$, convexity, and $DV01 = P \cdot D_{\text{mod}} \cdot 10^{-4}$.
- **Elasticity (`elasticity.py`)**: Log-log OLS on $Q = A P^{-\varepsilon}$ and semi-log OLS on $Q = A e^{-\beta P}$ ($P^*=1/\beta$), standard errors, arc elasticity, logistic demand-vs-yield, and yield-shift proceeds impact.
- **Batch (`batch.py`)**: Proleptic Gregorian vectorization processes 25,000-bond chunks in 1D masked NumPy slices.

## 5. Invariants, Concurrency & Edge Conditions
Unit, Hypothesis property-based (50 random bonds), and QuantLib parity tests prove:
- Price strictly decreases in yield; convexity $> 0$; clean $+$ accrued $=$ dirty.
- Par bonds ($y=c$ on coupon dates) price at face; zero-coupons match $F/(1+y/f)^n$.
- Price–yield–price round-trips within `1e-10`; QuantLib parity within `1e-8` across 30 seeded bonds and 6 conventions.
- Analytical risk matches finite differences; batch matches scalar within `1e-12` rel/abs.
- Stateless pure functions ensure thread-safe API concurrency; edge tests cover leap days, Feb 28–31, 0%/negative yields, 100y/1d tenors, stubs, amortization, and NSE holidays.

## 6. Empirical Benchmarks & Performance Metrics
Measured on Windows 11, Python 3.12.4, NumPy 2.2.6, 12-core Intel CPU, 15.68 GB RAM, `seed=42`, synthetic 1–25y bonds (`chunk_size=25,000`):
- **Scalar `price_bond` (500 samples)**: p50 `143.8 us`, p95 `460.2 us`, p99 `530.4 us` (`5,290/s`).
- **Scalar `solve_yield`**: p50 `209.4 us`, p95 `660.9 us`, p99 `743.5 us`; **100.00% convergence** (500/500), mean `5.41` iterations (max `8`).
- **Batch**: `1k` in `0.0307s` (`32,592/s`, `6.2x`, `17.0 MB`); `10k` in `0.3729s` (`26,818/s`, `5.1x`, `172.6 MB`); `100k` in `4.3960s` (`22,748/s`, `4.3x`, `437.0 MB`); `1M` in `37.7587s` (`26,484/s`, `5.0x`, `485.3 MB` peak).

## 7. Trade-Off Analysis & Scalability Limits
Padded `(chunk, M)` schedule grids bound memory (~485 MB at 1M) while supporting full day-count flexibility, trading off raw compiled speed (~26k/s vs ~1M/s in Rust/C++). At **10x scale (10M+ bonds)**, 2D date-grid generation and non-uniform maturity padding dominate (~40% runtime). Remediation: (1) bucket chunks by `(frequency, maturity_tier)`, (2) cache schedule templates, (3) compile date/day-count loops into a GIL-free Numba/Rust kernel, and (4) shard chunks across multiprocessing workers.

## 8. AI Assistance Audit Log
**Tools Used**: Antigravity AI coding assistant.
**Real Flaws Diagnosed & Fixed**:
1. **30/360 Feb-EOM Ambiguity**: Initial `30/360` applied Feb-EOM rules (`30U/360`), diverging by 3 days from QuantLib `Thirty360.NASD` on `2023-02-28 -> 2023-03-31`. Fixed by aligning `30/360` to NASD Bond Basis and exposing `30U/360` separately.
2. **2D Unmasked Batch Bottleneck**: Initial `batch.py` evaluated all 7 day-count branches over full `(25k, 120)` grids (~14.8s/100k). Compressing to 1D active cells and single-period accrued lookups cut 100k time to `4.40s` (~3.4x faster).
3. **1-ULP `fsum` vs `np.sum` Drift**: Hypothesis exposed a `1.8e-12` diff at `face=5491.56` (`2.2e-16` relative); updated parity assertions to `rel=1e-12, abs=1e-12`.

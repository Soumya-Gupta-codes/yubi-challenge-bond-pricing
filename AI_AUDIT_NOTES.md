# AI Assistance Audit Notes

Running log of genuine issues, edge cases, failed tests, or flawed assumptions encountered during development and how they were diagnosed and fixed.

---
## 1. 30/360 Convention Variant Ambiguity (`daycount.py`)
- **Issue**: Initially assumed "30/360 (US/NASD)" always applies the February end-of-month (EOM) adjustment (`Feb 28/29 -> 30`).
- **Diagnosis**: Cross-checking against QuantLib (`Thirty360.USA` vs `Thirty360.NASD` / `BondBasis`) revealed that `Thirty360.NASD` (Bond Basis) returns 33 days for `2023-02-28 -> 2023-03-31`, whereas `Thirty360.USA` returns 30 days due to the Feb-EOM rule.
- **Fix**: Implemented `THIRTY_360_US` ("30/360") matching standard ISDA 2006 / NASD Bond Basis (`QuantLib.Thirty360.NASD`) and explicitly added `THIRTY_U_360` ("30U/360") for the Feb-EOM rule (`QuantLib.Thirty360.USA`), verifying both against QuantLib to `1e-14`.

## 2. Sequential vs Direct Year-Fraction Discounting for ACT/ACT ICMA (`pricing.py`)
- **Issue**: Direct `year_fraction(settlement, payment_i)` is not additive across multi-period coupon boundaries under `ACT/ACT_ICMA` (and `ACT/365F` / `30/360` across irregular month lengths), which would break par-bond pricing and deviate from QuantLib `FixedRateBond`.
- **Diagnosis**: Verified against `QuantLib.FixedRateBond.dirtyPrice` on mid-period settlement (`2024-04-10`) that market-standard compounding accumulates sequential period year fractions `t_k = t_{k-1} + alpha(pay_{k-1}, pay_k)`.
- **Fix**: Updated `future_cash_flows_and_times` and `batch.py` to accumulate sequential period year fractions via `cumsum`, matching QuantLib dirty/clean prices within `< 1e-8` (and `ACT/ACT_ICMA` within `3e-14`).

## 3. QuantLib `bondYield` Signature Change (`tests/test_pricing_risk_yield.py`)
- **Issue**: Initial QuantLib parity test failed with `TypeError` when passing a raw float `cleanPrice` to `ql_bond.bondYield(...)`.
- **Diagnosis**: QuantLib 1.44 requires a `ql.BondPrice(clean_price, ql.BondPrice.Clean)` wrapper object.
- **Fix**: Wrapped clean price in `ql.BondPrice` in parity tests; all 30 seeded multi-convention parity tests passed within `1e-8`.

## 4. Vectorized Batch Bottleneck on 2D Unmasked Day-Count Evaluations (`batch.py`)
- **Issue**: First version of `price_batch_arrays` took ~14.8s per 100k bonds (`29.56s` for 200k bonds in test) because `_year_fraction_vec` ran all 7 day-count branches across full `(25_000, 120)` arrays (including padded/expired cells and all 120 columns for accrued interest).
- **Diagnosis**: Identified that only 1 period per bond needs accrued-interest evaluation (`120x` less work) and only active `is_future` cells need day-count evaluation, sliced per active convention.
- **Fix**: Refactored to `_year_fraction_1d` operating on compressed 1D `np.nonzero(is_future)` indices and 1D active accrued periods; 200k test suite time dropped from `29.56s` to `6.77s` (~4.4x speedup) while preserving `<= 1e-12` parity with scalar pricing.

## 5. Hypothesis Catch: Compensated `math.fsum` vs NumPy `np.sum` 1-ULP Drift at High Face Value
- **Issue**: Hypothesis generated a bond with `face_value=5491.56` and `yield_rate=0.0`, where scalar `math.fsum` returned `8192.292046875` and vectorized `np.sum` returned `8192.292046875002` (a `1.8e-12` absolute / `2.2e-16` relative 1-ULP difference), tripping a strict `abs=1e-12` check.
- **Diagnosis**: `math.fsum` performs exact Shewchuk compensated summation whereas `np.sum` performs standard binary64 pairwise summation (~1 ULP = `8192 * 2.22e-16 ≈ 1.8e-12`).
- **Fix**: Updated the property-based parity assertion to `rel=1e-12, abs=1e-12`, reflecting scale-invariant IEEE-754 binary64 precision.

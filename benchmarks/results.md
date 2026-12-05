# Bond Pricing Engine Benchmark Results

## Environment & Dataset Assumptions
- **Python**: `3.12.4` (AMD64)
- **OS**: `Windows 11`
- **CPU**: `Intel64 Family 6 Model 154 Stepping 3, GenuineIntel` (12 logical cores)
- **System RAM**: `15.68 GB`
- **NumPy**: `2.2.6`
- **Seed**: `42`
- **Dataset**: Synthetic fixed-rate bonds (1–25y maturity, Annual/Semi-Annual/Quarterly, 6 day-count conventions, coupon 2%–9%, yield 1.5%–11%, face=100, chunk_size=25,000).

## 1. Scalar Path Latency & Throughput

| Path | Samples | p50 (us) | p95 (us) | p99 (us) | Throughput (bonds/sec) |
|---|---:|---:|---:|---:|---:|
| Scalar `price_bond` | 500 | 143.8 | 460.2 | 530.4 | 5,290 |
| Scalar `solve_yield` | 500 | 209.4 | 660.9 | 743.5 | 3,778 |

## 2. Yield Solver Convergence & Iteration Statistics

| Metric | Value |
|---|---:|
| Convergence Rate (round-trip < 1e-10) | 100.00% (500/500) |
| Mean Iterations | 5.41 |
| Median (p50) Iterations | 5.0 |
| p95 / Max Iterations | 7.0 / 8 |

## 3. Vectorized Batch Throughput, Speedup & Memory

| Batch Size | Elapsed (s) | Throughput (bonds/sec) | Speedup vs Scalar | Peak Traced Memory |
|---:|---:|---:|---:|---:|
| 1,000 | 0.0307 | 32,592 | 6.2x | 17.03 MB |
| 10,000 | 0.3729 | 26,818 | 5.1x | 172.63 MB |
| 100,000 | 4.3960 | 22,748 | 4.3x | 436.99 MB |
| 1,000,000 | 37.7587 | 26,484 | 5.0x | 485.27 MB |

## 4. Bottlenecks at 10x Scale (10M+ Bonds) & Remediation
- **Python-level ordinal/calendar unpacking & 2D padded matrix construction**: At 10M bonds with heterogeneous long maturities (up to 100+ periods), generating `(chunk, M)` date grids in NumPy creates ~40% of total runtime and temporary L3 cache pressure.
- **Remediation**:
  1. **Adaptive chunking & frequency bucketing**: Partition batches by `(frequency, maturity_bucket)` so 2y annual bonds don't pay the column padding width of 30y quarterly bonds.
  2. **Schedule-template caching**: Cache unadjusted coupon-date templates keyed by `(issue_date, maturity_date, frequency, day_count, eom)` for institutional portfolios with repeated structures.
  3. **Compiled kernel (Numba/Cython/Rust PyO3)**: Move the per-bond date-stepping and day-count accumulation loop into a GIL-free C/Rust/Numba kernel with SIMD vectorization.
  4. **Process-level parallelism**: Shard independent 25k-bond chunks across `os.cpu_count()` workers for near-linear multi-core scaling.

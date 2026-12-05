"""Command-line interface (`price`, `demo`, `serve`) for the bond pricing engine."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import date
from pathlib import Path
from typing import Any

from bondengine.batch import generate_synthetic_batch_inputs, price_batch_arrays
from bondengine.elasticity import (
    arc_elasticity,
    calibrate_constant_elasticity,
    demand_impact_of_yield_shift,
)
from bondengine.models import Bond, Compounding, ElasticityObservation, MarketData, ZeroCurvePoint
from bondengine.pricing import price_bond
from bondengine.risk import calculate_risk, finite_difference_risk
from bondengine.yield_solver import solve_yield


def _load_bonds(path: Path) -> list[Bond]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        return [Bond.model_validate(raw)]
    if isinstance(raw, list):
        return [Bond.model_validate(item) for item in raw]
    raise ValueError(f"Expected JSON object or list in {path}")


def _load_elasticity_csv(path: Path) -> list[ElasticityObservation]:
    obs: list[ElasticityObservation] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            obs.append(
                ElasticityObservation(
                    price=float(row["price"]),
                    quantity=float(row["quantity"]),
                )
            )
    return obs


def cmd_price(args: argparse.Namespace) -> int:
    """Price one or more bonds from JSON file and print breakdown + risk."""
    bonds = _load_bonds(Path(args.bond))
    market_raw: dict[str, Any] = {}
    if args.market:
        market_raw = json.loads(Path(args.market).read_text(encoding="utf-8"))

    settle = date.fromisoformat(
        args.settlement or market_raw.get("settlement_date") or date.today().isoformat()
    )
    comp = Compounding(args.compounding or market_raw.get("compounding", "PERIODIC"))
    yields_map: dict[str, float] = market_raw.get("yields", {})

    results: list[dict[str, Any]] = []
    for idx, bond in enumerate(bonds):
        bid = bond.bond_id or f"BOND-{idx + 1}"
        ytm = args.yield_rate if args.yield_rate is not None else yields_map.get(bid, 0.06)
        md = MarketData(settlement_date=settle, yield_rate=ytm, compounding=comp)
        pr = price_bond(bond, md)
        rk = calculate_risk(bond, md)
        results.append(
            {
                "bond_id": bid,
                "settlement_date": settle.isoformat(),
                "yield_pct": round(ytm * 100.0, 4),
                "dirty_price": round(pr.dirty_price, 6),
                "clean_price": round(pr.clean_price, 6),
                "accrued_interest": round(pr.accrued_interest, 6),
                "macaulay_duration": round(rk.macaulay_duration, 6),
                "modified_duration": round(rk.modified_duration, 6),
                "convexity": round(rk.convexity, 6),
                "dv01": round(rk.dv01, 6),
            }
        )

    if args.json:
        print(json.dumps(results, indent=2))
    else:
        header = (
            f"{'Bond ID':<18} {'Yield%':>8} {'Dirty':>11} {'Clean':>11} "
            f"{'Accrued':>9} {'ModDur':>8} {'Conv':>9} {'DV01':>9}"
        )
        print(header)
        print("-" * len(header))
        for r in results:
            print(
                f"{r['bond_id']:<18} {r['yield_pct']:>8.4f} {r['dirty_price']:>11.4f} "
                f"{r['clean_price']:>11.4f} {r['accrued_interest']:>9.4f} "
                f"{r['modified_duration']:>8.4f} {r['convexity']:>9.4f} {r['dv01']:>9.5f}"
            )
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    """Run full end-to-end demo: pricing, YTM round-trip, curve, risk, elasticity, mini-bench."""
    data_dir = Path(args.data_dir)
    bonds_path = data_dir / "sample_bonds.json"
    market_path = data_dir / "sample_market_data.json"
    elast_path = data_dir / "sample_elasticity.csv"

    bonds = _load_bonds(bonds_path)
    market_raw = json.loads(market_path.read_text(encoding="utf-8"))
    settle = date.fromisoformat(market_raw["settlement_date"])
    yields_map: dict[str, float] = market_raw["yields"]
    curve = tuple(ZeroCurvePoint.model_validate(pt) for pt in market_raw["zero_curve"])

    print("=== YUBI BOND PRICING ENGINE — END-TO-END DEMO ===")
    print(f"Settlement Date: {settle.isoformat()} | Bonds Loaded: {len(bonds)}\n")

    print("[1] Valuation, Yield Round-Trip & Risk Analytics")
    hdr = (
        f"{'Bond ID':<18} {'YTM%':>7} {'Dirty':>10} {'Clean':>10} {'Accr':>8} "
        f"{'CurveDirty':>11} {'RoundTripErr':>13} {'ModDur':>8} {'FD-Err':>10}"
    )
    print(hdr)
    print("-" * len(hdr))
    for bond in bonds:
        bid = bond.bond_id or "BOND"
        ytm = yields_map[bid]
        md = MarketData(settlement_date=settle, yield_rate=ytm, compounding=Compounding.PERIODIC)
        pr = price_bond(bond, md)
        pr_curve = price_bond(
            bond,
            MarketData(settlement_date=settle, zero_curve=curve, compounding=Compounding.PERIODIC),
        )
        ytm_sol = solve_yield(
            bond,
            MarketData(
                settlement_date=settle, clean_price=pr.clean_price, compounding=Compounding.PERIODIC
            ),
        )
        rk = calculate_risk(bond, md)
        fd = finite_difference_risk(bond, md, bump_bps=0.05)
        rt_err = abs(ytm_sol.yield_rate - ytm)
        fd_err = abs(rk.modified_duration - fd["modified_duration"])
        print(
            f"{bid:<18} {ytm * 100:>7.3f} {pr.dirty_price:>10.4f} {pr.clean_price:>10.4f} "
            f"{pr.accrued_interest:>8.4f} {pr_curve.dirty_price:>11.4f} "
            f"{rt_err:>13.2e} {rk.modified_duration:>8.4f} {fd_err:>10.2e}"
        )

    print("\n[2] Price Elasticity of Demand Calibration & Yield-Shift Impact")
    obs = _load_elasticity_csv(elast_path)
    model = calibrate_constant_elasticity(obs, min_price=92.5, max_price=106.0)
    cal = model.result
    arc = arc_elasticity(obs[0].price, obs[0].quantity, obs[-1].price, obs[-1].quantity)
    impact = demand_impact_of_yield_shift(
        bonds[0],
        MarketData(
            settlement_date=settle, yield_rate=yields_map[bonds[0].bond_id or "IN-GSEC-2034"]
        ),
        model,
        yield_shift_bps=25.0,
    )
    print(
        f"Calibrated Constant Elasticity: eps = {cal.elasticity:.4f} +/- {cal.elasticity_std_error:.4f} "
        f"(R^2 = {cal.r_squared:.5f}, A = {cal.scale_a:.2f}, Arc = {arc:.4f})"
    )
    print(
        f"Revenue-Max Price (bounded): {cal.revenue_maximizing_price:.2f} | "
        f"+25 bps Yield Shift on {bonds[0].bond_id}: "
        f"Price {impact['price_change_pct']:+.3f}%, Demand {impact['quantity_change_pct']:+.3f}%"
    )

    print("\n[3] Vectorized Batch Mini-Benchmark (10,000 bonds, seed=42)")
    batch_inputs = generate_synthetic_batch_inputs(10_000, seed=42, settlement=settle)
    t0 = time.perf_counter()
    batch_res = price_batch_arrays(batch_inputs)
    dt = time.perf_counter() - t0
    print(
        f"Priced {len(batch_res['dirty_prices']):,} bonds in {dt:.4f}s "
        f"({10_000 / dt:,.0f} bonds/sec) | Mean Dirty Price: {batch_res['dirty_prices'].mean():.4f}"
    )
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    """Launch the FastAPI/Uvicorn server and interactive UI."""
    import uvicorn

    uvicorn.run("bondengine.api:app", host=args.host, port=args.port, reload=False)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bondengine",
        description="Yubi High-Precision Bond Pricing Engine CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_price = sub.add_parser("price", help="Price bonds from a JSON file")
    p_price.add_argument("--bond", required=True, help="Path to bond JSON file")
    p_price.add_argument("--market", required=False, help="Optional path to market data JSON")
    p_price.add_argument("--settlement", required=False, help="Settlement date (YYYY-MM-DD)")
    p_price.add_argument(
        "--yield", dest="yield_rate", type=float, default=None, help="Yield (decimal)"
    )
    p_price.add_argument(
        "--compounding",
        choices=["PERIODIC", "ANNUAL", "CONTINUOUS"],
        default=None,
        help="Yield compounding convention",
    )
    p_price.add_argument("--json", action="store_true", help="Emit JSON output")
    p_price.set_defaults(func=cmd_price)

    p_demo = sub.add_parser(
        "demo", help="Run end-to-end valuation, risk, elasticity, and batch demo"
    )
    p_demo.add_argument("--data-dir", default="data", help="Directory containing sample data files")
    p_demo.set_defaults(func=cmd_demo)

    p_serve = sub.add_parser("serve", help="Start FastAPI server and web UI")
    p_serve.add_argument("--host", default="0.0.0.0")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.set_defaults(func=cmd_serve)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())

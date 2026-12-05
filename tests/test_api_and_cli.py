"""API TestClient and CLI end-to-end tests."""

from pathlib import Path

from fastapi.testclient import TestClient

from bondengine.api import app
from bondengine.cli import main

client = TestClient(app)


def test_ui_and_health_endpoints() -> None:
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    ui = client.get("/")
    assert ui.status_code == 200
    assert "text/html" in ui.headers["content-type"]
    assert "Yubi High-Precision Bond Pricing Engine" in ui.text


def test_api_price_yield_risk_schedule_elasticity_batch() -> None:
    bond = {
        "issue_date": "2024-01-15",
        "maturity_date": "2030-01-15",
        "coupon_rate": 0.06,
        "frequency": 2,
        "face_value": 100.0,
        "day_count": "ACT/ACT_ICMA",
    }
    md_yield = {"settlement_date": "2025-04-10", "yield_rate": 0.055, "compounding": "PERIODIC"}

    p_res = client.post("/price", json={"bond": bond, "market_data": md_yield})
    assert p_res.status_code == 200
    p_data = p_res.json()
    assert p_data["dirty_price"] > p_data["clean_price"]

    y_res = client.post(
        "/yield",
        json={
            "bond": bond,
            "market_data": {
                "settlement_date": "2025-04-10",
                "clean_price": p_data["clean_price"],
                "compounding": "PERIODIC",
            },
        },
    )
    assert y_res.status_code == 200
    assert abs(y_res.json()["yield_rate"] - 0.055) < 1e-10

    r_res = client.post("/risk", json={"bond": bond, "market_data": md_yield})
    assert r_res.status_code == 200
    assert r_res.json()["convexity"] > 0.0
    assert r_res.json()["dv01"] > 0.0

    s_res = client.post("/schedule", json={"bond": bond})
    assert s_res.status_code == 200
    assert s_res.json()["count"] == 12

    e_res = client.post(
        "/elasticity",
        json={
            "observations": [
                {"price": 95.0, "quantity": 1200.0},
                {"price": 100.0, "quantity": 1080.0},
                {"price": 105.0, "quantity": 975.0},
                {"price": 110.0, "quantity": 885.0},
            ],
            "model_type": "constant_elasticity",
            "min_price": 95.0,
            "max_price": 110.0,
            "arc_pair": {"p1": 95.0, "q1": 1200.0, "p2": 110.0, "q2": 885.0},
            "bond": bond,
            "market_data": md_yield,
            "yield_shift_bps": 25.0,
        },
    )
    assert e_res.status_code == 200
    e_data = e_res.json()
    assert e_data["calibration"]["elasticity"] > 1.5
    assert e_data["arc_elasticity"] > 1.5
    assert e_data["yield_shift_impact"]["quantity_change_pct"] > 0.0

    b_res = client.post(
        "/batch-price",
        json={
            "bonds": [bond, bond],
            "market_data_list": [
                md_yield,
                {"settlement_date": "2025-04-10", "yield_rate": 0.065, "compounding": "PERIODIC"},
            ],
        },
    )
    assert b_res.status_code == 200
    b_data = b_res.json()
    assert b_data["count"] == 2
    assert b_data["dirty_prices"][0] > b_data["dirty_prices"][1]


def test_api_error_handling() -> None:
    bad_bond = {
        "issue_date": "2025-01-15",
        "maturity_date": "2024-01-15",
        "coupon_rate": 0.05,
    }
    res = client.post("/schedule", json={"bond": bad_bond})
    assert res.status_code == 422

    bond = {
        "issue_date": "2024-01-15",
        "maturity_date": "2026-01-15",
        "coupon_rate": 0.05,
        "frequency": 2,
    }
    res_no_yield = client.post(
        "/price",
        json={"bond": bond, "market_data": {"settlement_date": "2025-01-15"}},
    )
    assert res_no_yield.status_code == 400


def test_cli_price_and_demo(capsys: object) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    data_dir = repo_root / "data"
    rc_price = main(
        [
            "price",
            "--bond",
            str(data_dir / "sample_bonds.json"),
            "--market",
            str(data_dir / "sample_market_data.json"),
        ]
    )
    assert rc_price == 0

    rc_demo = main(["demo", "--data-dir", str(data_dir)])
    assert rc_demo == 0
    captured = capsys.readouterr()  # type: ignore[attr-defined]
    assert "IN-GSEC-2034" in captured.out
    assert "Calibrated Constant Elasticity" in captured.out

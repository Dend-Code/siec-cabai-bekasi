"""Suite pengujian otomatis pytest untuk memverifikasi ETL, analitik, DSS, dan API SIEC."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.analytics import evaluate_walk_forward, forecast_future, run_stationarity_tests
from src.api import app
from src.dss import evaluate_market_status, evaluate_tpid_triggers, generate_trader_recommendation
from src.etl import aggregate_weekly, compute_descriptive_stats, load_raw_pihps

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_CSV = ROOT_DIR / "data" / "raw" / "harga_cabai_merah_keriting_bekasi_2023_2026.csv"


def test_etl_loads_995_daily_and_199_weekly():
    df_daily = load_raw_pihps(RAW_CSV)
    assert len(df_daily) == 995
    assert df_daily["harga_rp_kg"].isna().sum() == 0

    df_weekly = aggregate_weekly(df_daily)
    assert len(df_weekly) == 199
    assert {"week_start", "harga_rp_kg", "log_harga", "ma4_rp", "wow_pct", "dummy_hujan"}.issubset(
        df_weekly.columns
    )

    stats = compute_descriptive_stats(df_daily, df_weekly)
    assert round(stats["autocorr_lag1"], 2) == 0.88


def test_stationarity_and_walk_forward_honesty():
    df_weekly = aggregate_weekly(load_raw_pihps(RAW_CSV))
    adf = run_stationarity_tests(df_weekly["log_harga"])
    assert adf["diff1_stationary"] is True

    eval_rows = evaluate_walk_forward(df_weekly, horizons=(1, 4), n_test_origins=20)
    models = {r["model"] for r in eval_rows}
    assert "Baseline Naive (yt = yt-1)" in models
    assert "ARIMA(1,1,1)" in models
    for row in eval_rows:
        assert row["mape"] > 0


def test_forecast_and_dss_rules():
    df_weekly = aggregate_weekly(load_raw_pihps(RAW_CSV))
    fc = forecast_future(df_weekly, steps=8, model_choice="ARIMA(1,1,1)")
    assert len(fc) == 8
    assert (fc["ci_lower_95"] <= fc["harga_prediksi"]).all()
    assert (fc["harga_prediksi"] <= fc["ci_upper_95"]).all()

    status = evaluate_market_status(df_weekly)
    assert status["status_siaga"] in {"NORMAL", "WASPADA", "BAHAYA"}

    eval_rows = evaluate_walk_forward(df_weekly, horizons=(1,), n_test_origins=15)
    trader = generate_trader_recommendation(status, fc, eval_rows)
    assert "BUKAN keputusan otomatis" in trader["catatan_dss"]

    tpid = evaluate_tpid_triggers(status, fc)
    assert len(tpid["triggers"]) == 4


def test_fastapi_endpoints():
    client = TestClient(app)
    assert client.get("/health").status_code == 200
    assert client.get("/api/v1/market-pulse").status_code == 200
    res_fc = client.get("/api/v1/forecast?steps=8")
    assert res_fc.status_code == 200
    assert len(res_fc.json()["forecast"]) == 8
    assert client.get("/api/v1/recommendations").status_code == 200

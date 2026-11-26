"""Backend REST API FastAPI untuk SIEC Kota Bekasi."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Query

from src.analytics import (
    evaluate_walk_forward,
    forecast_future,
    run_granger_and_ccf,
    run_stationarity_tests,
)
from src.dss import (
    evaluate_market_status,
    evaluate_tpid_triggers,
    generate_trader_recommendation,
)
from src.etl import aggregate_weekly, compute_descriptive_stats, load_raw_pihps

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_CSV = ROOT_DIR / "data" / "raw" / "harga_cabai_merah_keriting_bekasi_2023_2026.csv"
REF_JSON = ROOT_DIR / "data" / "raw" / "referensi_pasar_dan_hap.json"

app = FastAPI(
    title="SIEC REST API — Kota Bekasi",
    description="Backend layanan intelijen ekonomi cabai merah keriting berbasis ARIMA/SARIMAX & Baseline Naive.",
    version="0.1.0",
)


def _load_bundle() -> dict[str, Any]:
    df_daily = load_raw_pihps(RAW_CSV)
    df_weekly = aggregate_weekly(df_daily)
    with open(REF_JSON, "r", encoding="utf-8") as f:
        ref = json.load(f)
    return {"daily": df_daily, "weekly": df_weekly, "ref": ref}


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "SIEC API", "version": "0.1.0"}


@app.get("/api/v1/market-pulse")
def get_market_pulse() -> dict[str, Any]:
    bundle = _load_bundle()
    status = evaluate_market_status(bundle["weekly"])
    stats = compute_descriptive_stats(bundle["daily"], bundle["weekly"])
    return {"status": status, "descriptive_stats": stats}


@app.get("/api/v1/forecast")
def get_forecast(
    steps: int = Query(default=8, ge=1, le=12),
    model_choice: str = Query(default="ARIMA(1,1,1)"),
) -> dict[str, Any]:
    bundle = _load_bundle()
    fc = forecast_future(bundle["weekly"], steps=steps, model_choice=model_choice)
    payload = fc.copy()
    payload["week_target"] = payload["week_target"].dt.strftime("%Y-%m-%d")
    return {"model": model_choice, "steps": steps, "forecast": payload.to_dict(orient="records")}


@app.get("/api/v1/evaluation")
def get_evaluation() -> dict[str, Any]:
    bundle = _load_bundle()
    adf = run_stationarity_tests(bundle["weekly"]["log_harga"])
    eval_rows = evaluate_walk_forward(bundle["weekly"], horizons=(1, 4), n_test_origins=30)
    return {"stationarity_adf": adf, "walk_forward_metrics": eval_rows}


@app.get("/api/v1/factors")
def get_factors() -> dict[str, Any]:
    bundle = _load_bundle()
    granger = run_granger_and_ccf(bundle["weekly"], max_lag=4)
    return {"granger_and_ccf": granger, "referensi_eksternal": bundle["ref"]}


@app.get("/api/v1/recommendations")
def get_recommendations() -> dict[str, Any]:
    bundle = _load_bundle()
    status = evaluate_market_status(bundle["weekly"])
    fc = forecast_future(bundle["weekly"], steps=8, model_choice="ARIMA(1,1,1)")
    eval_rows = evaluate_walk_forward(bundle["weekly"], horizons=(1, 4), n_test_origins=30)
    trader = generate_trader_recommendation(status, fc, eval_rows)
    tpid = evaluate_tpid_triggers(status, fc)
    return {"trader_dss": trader, "tpid_triggers": tpid}

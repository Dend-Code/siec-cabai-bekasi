"""Suite pengujian otomatis pytest untuk memverifikasi ETL, analitik, DSS, dan API SIEC."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from scripts.download_weather_data import download_weather_data, validate_weather_dataframe
from src.analytics import (
    analyze_weather_price_integration,
    evaluate_walk_forward,
    forecast_future,
    run_granger_and_ccf,
    run_stationarity_tests,
)
from src.api import app
from src.database import AuditIntegrasi, CuacaMingguan, LogPeringatan, get_engine, sync_snapshot_to_db
from src.dss import evaluate_market_status, evaluate_tpid_triggers, generate_trader_recommendation
from src.etl import aggregate_weekly, compute_descriptive_stats, compute_week_start, load_raw_pihps
from src.integration import aggregate_weather_weekly, integrate_weekly_datasets, load_raw_weather

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_CSV = ROOT_DIR / "data" / "raw" / "harga_cabai_merah_keriting_bekasi_2023_2026.csv"
WEATHER_CSV = ROOT_DIR / "data" / "raw" / "curah_hujan_bekasi_2023_2026.csv"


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
    res_int = client.get("/api/v1/integration")
    assert res_int.status_code == 200
    if WEATHER_CSV.exists():
        assert res_int.json()["available"] is True


def test_weather_validation_and_skip_if_exists(tmp_path):
    payload = {
        "latitude": -6.25,
        "longitude": 107.0,
        "elevation": 19.0,
        "daily_units": {"time": "iso8601", "precipitation_sum": "mm", "temperature_2m_mean": "°C"},
        "daily": {
            "time": ["2023-01-02", "2023-01-03", "2023-01-04"],
            "precipitation_sum": [4.5, None, 9.1],
            "temperature_2m_mean": [26.7, 25.9, 26.1],
        },
    }
    df_w, audit = validate_weather_dataframe(payload)
    assert len(df_w) == 3
    assert audit["duplicate_dates"] == 0
    assert audit["missing_values"]["precipitation_sum"] == 1

    # Duplikat tanggal harus ditolak
    bad_payload = {
        "daily": {
            "time": ["2023-01-02", "2023-01-02"],
            "precipitation_sum": [1.0, 2.0],
            "temperature_2m_mean": [26.0, 26.5],
        }
    }
    with pytest.raises(ValueError, match="duplikat"):
        validate_weather_dataframe(bad_payload)

    # Tidak mengunduh ulang apabila file target sudah ada
    existing = tmp_path / "weather.csv"
    existing.write_text("tanggal,precipitation_sum,temperature_2m_mean\n2023-01-02,1.0,27.0\n", encoding="utf-8")
    returned = download_weather_data(out_csv=existing, meta_json=tmp_path / "meta.json", force=False)
    assert returned == existing
    assert existing.read_text(encoding="utf-8").startswith("tanggal,")


def test_weather_standardization_and_weekly_aggregation():
    sample = pd.DataFrame(
        {
            "tanggal": pd.to_datetime(["2023-01-02", "2023-01-03", "2023-01-07", "2023-01-08"]),
            "precipitation_sum": [10.0, 5.5, 0.0, 4.0],
            "temperature_2m_mean": [26.0, 28.0, 27.0, 29.0],
        }
    )
    # Minggu-Sabtu: 2023-01-02..07 masuk 2023-01-01; 2023-01-08 (Minggu) masuk 2023-01-08
    week_starts = compute_week_start(sample["tanggal"]).dt.strftime("%Y-%m-%d").tolist()
    assert week_starts == ["2023-01-01", "2023-01-01", "2023-01-01", "2023-01-08"]

    wk = aggregate_weather_weekly(sample)
    assert len(wk) == 2
    assert wk.loc[0, "curah_hujan_mm"] == pytest.approx(15.5)
    assert wk.loc[0, "suhu_rata_c"] == pytest.approx(27.0)
    assert wk.loc[0, "jumlah_hari_cuaca"] == 3
    assert bool(wk.loc[0, "cuaca_lengkap_7_hari"]) is False


def test_integration_left_join_and_row_explosion_guard():
    df_weekly_price = aggregate_weekly(load_raw_pihps(RAW_CSV))
    df_weather_daily, w_audit = load_raw_weather(WEATHER_CSV)
    assert w_audit["row_count"] if "row_count" in w_audit else w_audit["raw_rows"] == 1391
    assert w_audit["duplicate_dates"] == 0

    df_weather_weekly = aggregate_weather_weekly(df_weather_daily)
    merged, report = integrate_weekly_datasets(df_weekly_price, df_weather_weekly)

    assert len(merged) == len(df_weekly_price) == 199
    assert report["row_explosion_detected"] is False
    assert report["duplicate_week_start_after_merge"] == 0
    assert report["matched_weeks"] == 199
    assert report["unmatched_weeks"] == 0
    assert report["weather_coverage_pct"] == 100.0
    assert pd.isna(merged.loc[0, "curah_hujan_mm_lag1"])
    assert merged["curah_hujan_mm_lag4"].isna().sum() == 4

    # Uji penolakan join key duplikat (mencegah row explosion)
    dup_weather = pd.concat([df_weather_weekly, df_weather_weekly.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="tidak unik"):
        integrate_weekly_datasets(df_weekly_price, dup_weather)

    # Uji LEFT JOIN saat ada minggu cuaca yang hilang (unmatched records tetap terlacak)
    partial_weather = df_weather_weekly.iloc[2:].copy()
    merged_partial, rep_partial = integrate_weekly_datasets(df_weekly_price, partial_weather)
    assert len(merged_partial) == 199
    assert rep_partial["unmatched_weeks"] == 2
    assert merged_partial["curah_hujan_mm"].iloc[:2].isna().all()


def test_granger_fix_and_weather_analysis():
    df_weekly = aggregate_weekly(load_raw_pihps(RAW_CSV))
    df_weather_daily, _ = load_raw_weather(WEATHER_CSV)
    df_weather_weekly = aggregate_weather_weekly(df_weather_daily)
    merged, _ = integrate_weekly_datasets(df_weekly, df_weather_weekly)

    granger = run_granger_and_ccf(merged, max_lag=4)
    by_var = {g["variabel"]: g for g in granger}
    assert by_var["dummy_hujan"]["granger_f"] is not None
    assert by_var["curah_hujan_mm"]["granger_f"] is not None
    assert by_var["suhu_rata_c"]["granger_f"] is not None

    analysis = analyze_weather_price_integration(merged)
    assert analysis["look_ahead_audit"]["safe_for_direct_sarimax_exog"] is False
    assert len(analysis["correlations"]) == 12
    assert analysis["rainfall_regime_comparison"]["high_rain_weeks"] + analysis["rainfall_regime_comparison"]["low_rain_weeks"] == 199


def test_database_sync_integration_tables(tmp_path):
    from sqlalchemy.orm import Session

    df_daily = load_raw_pihps(RAW_CSV)
    df_weekly = aggregate_weekly(df_daily)
    df_weather_daily, _ = load_raw_weather(WEATHER_CSV)
    df_weather_weekly = aggregate_weather_weekly(df_weather_daily)
    merged, report = integrate_weekly_datasets(df_weekly, df_weather_weekly)

    eval_rows = evaluate_walk_forward(df_weekly, horizons=(1,), n_test_origins=10)
    fc = forecast_future(df_weekly, steps=4, model_choice="ARIMA(1,1,1)")
    status = evaluate_market_status(df_weekly)
    db_url = f"sqlite:///{tmp_path / 'test_siec.db'}"

    sync_snapshot_to_db(
        df_daily,
        df_weekly,
        eval_rows,
        fc,
        status,
        db_url=db_url,
        df_integrated=merged,
        integration_report=report,
    )
    # Jalankan ulang untuk memastikan LogPeringatan tidak duplikat pada week_start yang sama
    sync_snapshot_to_db(
        df_daily,
        df_weekly,
        eval_rows,
        fc,
        status,
        db_url=db_url,
        df_integrated=merged,
        integration_report=report,
    )

    engine = get_engine(db_url)
    with Session(engine) as session:
        assert session.query(CuacaMingguan).count() == 199
        assert session.query(AuditIntegrasi).count() == 2
        assert session.query(LogPeringatan).count() == 1

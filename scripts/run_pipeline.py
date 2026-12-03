"""CLI pipeline untuk menjalankan ETL, uji ekonometrika, walk-forward evaluation, dan simpan ke DB."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.analytics import (
    analyze_weather_price_integration,
    evaluate_walk_forward,
    forecast_future,
    run_granger_and_ccf,
    run_stationarity_tests,
)
from src.database import sync_snapshot_to_db
from src.dss import (
    evaluate_market_status,
    evaluate_tpid_triggers,
    generate_trader_recommendation,
)
from src.etl import (
    aggregate_weekly,
    compute_descriptive_stats,
    load_raw_pihps,
    save_processed,
)
from src.integration import (
    aggregate_weather_weekly,
    integrate_weekly_datasets,
    load_raw_weather,
    save_integrated_dataset,
)


def main() -> None:
    raw_csv = ROOT_DIR / "data" / "raw" / "harga_cabai_merah_keriting_bekasi_2023_2026.csv"
    weather_csv = ROOT_DIR / "data" / "raw" / "curah_hujan_bekasi_2023_2026.csv"
    out_csv = ROOT_DIR / "data" / "processed" / "dataset_mingguan_siec.csv"
    out_integrated_csv = ROOT_DIR / "data" / "processed" / "dataset_terintegrasi_minggu11.csv"

    print("1. Memuat & membersihkan data PIHPS BI...")
    df_daily = load_raw_pihps(raw_csv)
    df_weekly = aggregate_weekly(df_daily)
    save_processed(df_weekly, out_csv)
    stats = compute_descriptive_stats(df_daily, df_weekly)
    print(f"   Harian: {stats['n_daily']} baris | Mingguan: {stats['n_weekly']} minggu | r(lag-1): {stats['autocorr_lag1']}")

    df_integrated = None
    integration_report = None
    if weather_csv.exists():
        print("1b. Integrasi data cuaca Open-Meteo ERA5 (Minggu ke-11)...")
        df_weather_daily, _ = load_raw_weather(weather_csv)
        df_weather_weekly = aggregate_weather_weekly(df_weather_daily)
        df_integrated, integration_report = integrate_weekly_datasets(df_weekly, df_weather_weekly)
        save_integrated_dataset(df_integrated, out_integrated_csv)
        weather_analysis = analyze_weather_price_integration(df_integrated)
        reg = weather_analysis["rainfall_regime_comparison"]
        print(
            f"   Integrasi LEFT JOIN week_start: {integration_report['rows_before_primary']} -> "
            f"{integration_report['rows_after_merge']} baris | Coverage: {integration_report['weather_coverage_pct']}%"
        )
        print(
            f"   Hujan Tinggi (>= {reg['median_threshold_mm']} mm): mean Rp{reg['high_rain_mean_price_rp']:,.0f} "
            f"vs Rendah: mean Rp{reg['low_rain_mean_price_rp']:,.0f} (Mann-Whitney p={reg['mannwhitney_p']})"
        )

    print("2. Uji stasioneritas ADF & kausalitas Granger...")
    adf = run_stationarity_tests(df_weekly["log_harga"])
    print(f"   ADF level p={adf['level_pvalue']} | ADF diff(1) p={adf['diff1_pvalue']}")
    granger_input = df_integrated if df_integrated is not None else df_weekly
    granger = run_granger_and_ccf(granger_input)
    for g in granger:
        print(f"   {g['variabel']}: lag={g['best_lag']}, r={g['ccf_r']}, Granger p={g['granger_p']}, lolos={g['lolos_uji']}")

    print("3. Evaluasi Walk-Forward Validation (Naive vs ARIMA vs SARIMAX)...")
    eval_rows = evaluate_walk_forward(df_weekly, horizons=(1, 4), n_test_origins=30)
    for r in eval_rows:
        print(f"   h={r['horizon_minggu']} | {r['model']:28s} | MAE={r['mae']:,.0f} | RMSE={r['rmse']:,.0f} | MAPE={r['mape']:.2f}%")

    print("4. Menghasilkan proyeksi 8 minggu ke depan & aturan DSS...")
    fc = forecast_future(df_weekly, steps=8, model_choice="ARIMA(1,1,1)")
    status = evaluate_market_status(df_weekly)
    trader_dss = generate_trader_recommendation(status, fc, eval_rows)
    tpid = evaluate_tpid_triggers(status, fc)
    print(f"   Status Siaga: {status['status_siaga']} | Strategi: {trader_dss['strategi_beli']}")
    print(f"   TPID Pemicu Aktif: {tpid['jumlah_pemicu_aktif']}/4")

    print("5. Menyimpan snapshot ke SQLite database (data/siec.db)...")
    sync_snapshot_to_db(
        df_daily,
        df_weekly,
        eval_rows,
        fc,
        status,
        df_integrated=df_integrated,
        integration_report=integration_report,
    )
    print("Pipeline SIEC selesai dengan sukses.")


if __name__ == "__main__":
    main()

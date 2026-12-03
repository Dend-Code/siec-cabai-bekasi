"""Modul integrasi data multi-sumber Minggu ke-11 untuk SIEC Kota Bekasi.

Mengintegrasikan dataset mingguan harga Cabai Merah Keriting (PIHPS BI)
dengan dataset cuaca historis Open-Meteo (model ERA5) menggunakan kunci
`week_start` (Minggu–Sabtu) dan `LEFT JOIN` bervalidasi one-to-one.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.etl import compute_week_start


REQUIRED_WEATHER_COLUMNS = {"tanggal", "precipitation_sum", "temperature_2m_mean"}
RAINY_DAY_THRESHOLD_MM = 1.0


def load_raw_weather(csv_path: str | Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Memuat dan memvalidasi dataset cuaca harian Open-Meteo ERA5 secara transparan."""
    df = pd.read_csv(csv_path)
    df.columns = [c.strip().lower() for c in df.columns]

    missing_cols = REQUIRED_WEATHER_COLUMNS - set(df.columns)
    if missing_cols:
        raise ValueError(f"Kolom wajib cuaca tidak ditemukan pada CSV: {sorted(missing_cols)}")

    raw_rows = len(df)
    df["tanggal"] = pd.to_datetime(df["tanggal"], format="%Y-%m-%d", errors="coerce")
    invalid_dates = int(df["tanggal"].isna().sum())
    if invalid_dates > 0:
        raise ValueError(f"Ditemukan {invalid_dates} baris tanggal tidak valid pada data cuaca.")

    dup_dates = int(df["tanggal"].duplicated().sum())
    if dup_dates > 0:
        raise ValueError(f"Ditemukan {dup_dates} tanggal duplikat pada data cuaca.")

    df = df.sort_values("tanggal").reset_index(drop=True)
    df["precipitation_sum"] = pd.to_numeric(df["precipitation_sum"], errors="coerce")
    df["temperature_2m_mean"] = pd.to_numeric(df["temperature_2m_mean"], errors="coerce")

    if (df["precipitation_sum"].dropna() < 0).any():
        raise ValueError("Ditemukan nilai curah hujan negatif (< 0 mm) yang tidak valid.")

    missing_summary = {
        "tanggal": int(df["tanggal"].isna().sum()),
        "precipitation_sum": int(df["precipitation_sum"].isna().sum()),
        "temperature_2m_mean": int(df["temperature_2m_mean"].isna().sum()),
    }

    audit = {
        "raw_rows": int(raw_rows),
        "date_min": df["tanggal"].min().strftime("%Y-%m-%d"),
        "date_max": df["tanggal"].max().strftime("%Y-%m-%d"),
        "duplicate_dates": dup_dates,
        "missing_values": missing_summary,
        "imputation_applied": False,
        "imputation_note": "Tidak ada imputasi pada data mentah; seluruh nilai dipertahankan sesuai sumber Open-Meteo ERA5.",
    }
    return df, audit


def aggregate_weather_weekly(df_weather: pd.DataFrame) -> pd.DataFrame:
    """Mengagregasi data cuaca harian ke mingguan (Minggu–Sabtu) sesuai definisi SIEC.

    - curah_hujan_mm: SUM precipitation_sum (mm/minggu)
    - suhu_rata_c: MEAN temperature_2m_mean (°C)
    """
    work = df_weather.copy()
    work["week_start"] = compute_week_start(work["tanggal"])
    work["is_hari_hujan"] = (work["precipitation_sum"] >= RAINY_DAY_THRESHOLD_MM).astype(float)
    work.loc[work["precipitation_sum"].isna(), "is_hari_hujan"] = float("nan")
    work["row_missing_cuaca"] = (
        work["precipitation_sum"].isna() | work["temperature_2m_mean"].isna()
    )

    weekly = (
        work.groupby("week_start", as_index=False)
        .agg(
            curah_hujan_mm=("precipitation_sum", lambda s: s.sum(min_count=1)),
            curah_hujan_max_harian_mm=("precipitation_sum", "max"),
            hari_hujan=("is_hari_hujan", lambda s: s.sum(min_count=1)),
            suhu_rata_c=("temperature_2m_mean", "mean"),
            jumlah_hari_cuaca=("tanggal", "count"),
            jumlah_missing_harian=("row_missing_cuaca", "sum"),
        )
        .sort_values("week_start")
        .reset_index(drop=True)
    )

    weekly["curah_hujan_mm"] = weekly["curah_hujan_mm"].round(2)
    weekly["curah_hujan_max_harian_mm"] = weekly["curah_hujan_max_harian_mm"].round(2)
    weekly["suhu_rata_c"] = weekly["suhu_rata_c"].round(2)
    weekly["cuaca_lengkap_7_hari"] = weekly["jumlah_hari_cuaca"] == 7
    weekly["ada_missing_cuaca"] = weekly["jumlah_missing_harian"] > 0
    return weekly


def _validate_unique_week_key(df: pd.DataFrame, label: str) -> pd.DataFrame:
    out = df.copy()
    out["week_start"] = pd.to_datetime(out["week_start"], errors="raise")
    dup_count = int(out["week_start"].duplicated().sum())
    if dup_count > 0:
        raise ValueError(f"Join key 'week_start' pada {label} tidak unik ({dup_count} duplikat).")
    return out


def integrate_weekly_datasets(
    df_weekly_price: pd.DataFrame,
    df_weekly_weather: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Menggabungkan dataset harga cabai mingguan (utama) dan cuaca mingguan dengan LEFT JOIN."""
    left = _validate_unique_week_key(df_weekly_price, "dataset harga mingguan")
    right = _validate_unique_week_key(df_weekly_weather, "dataset cuaca mingguan")

    rows_before_left = len(left)
    cols_before_left = left.shape[1]
    rows_before_right = len(right)
    cols_before_right = right.shape[1]

    merged = pd.merge(
        left,
        right,
        on="week_start",
        how="left",
        validate="one_to_one",
    ).sort_values("week_start").reset_index(drop=True)

    rows_after = len(merged)
    if rows_after != rows_before_left:
        raise RuntimeError(
            f"Terjadi perubahan jumlah baris pasca-merge: sebelum={rows_before_left}, sesudah={rows_after}."
        )
    if merged["week_start"].duplicated().any():
        raise RuntimeError("Ditemukan duplikasi week_start pasca-merge.")

    matched_mask = merged["curah_hujan_mm"].notna() & merged["suhu_rata_c"].notna()
    matched_weeks = int(matched_mask.sum())
    unmatched_weeks = int((~matched_mask).sum())
    coverage_pct = round((matched_weeks / rows_after) * 100.0, 2) if rows_after > 0 else 0.0

    # Fitur jeda waktu kausal (tanpa backfill masa depan untuk menghindari look-ahead bias)
    merged["curah_hujan_mm_lag1"] = merged["curah_hujan_mm"].shift(1)
    merged["curah_hujan_mm_lag4"] = merged["curah_hujan_mm"].shift(4)
    merged["suhu_rata_c_lag1"] = merged["suhu_rata_c"].shift(1)
    merged["suhu_rata_c_lag4"] = merged["suhu_rata_c"].shift(4)

    # Klasifikasi intensitas curah hujan mingguan berbasis median historis (deskriptif)
    rain_median = float(merged["curah_hujan_mm"].median())
    merged["median_hujan_mingguan_mm"] = round(rain_median, 2)
    merged["kategori_curah_hujan"] = merged["curah_hujan_mm"].apply(
        lambda v: "Tinggi (>= Median)" if pd.notna(v) and v >= rain_median else ("Rendah (< Median)" if pd.notna(v) else "Tidak Tersedia")
    )
    merged["sumber_cuaca"] = "Open-Meteo ERA5 (-6.2383, 106.9756)"

    unmatched_dates = merged.loc[~matched_mask, "week_start"].dt.strftime("%Y-%m-%d").tolist()
    incomplete_weeks = merged.loc[
        merged["jumlah_hari_cuaca"] < 7, ["week_start", "jumlah_hari_cuaca"]
    ]
    incomplete_list = [
        {"week_start": r["week_start"].strftime("%Y-%m-%d"), "jumlah_hari_cuaca": int(r["jumlah_hari_cuaca"])}
        for _, r in incomplete_weeks.iterrows()
    ]

    validation_report = {
        "join_key": "week_start",
        "join_type": "LEFT JOIN (validate='one_to_one')",
        "primary_dataset": "Harga Cabai Merah Keriting Mingguan (PIHPS BI)",
        "secondary_dataset": "Cuaca Historis Kota Bekasi Mingguan (Open-Meteo ERA5)",
        "rows_before_primary": int(rows_before_left),
        "cols_before_primary": int(cols_before_left),
        "rows_before_weather": int(rows_before_right),
        "cols_before_weather": int(cols_before_right),
        "rows_after_merge": int(rows_after),
        "cols_after_merge": int(merged.shape[1]),
        "row_explosion_detected": bool(rows_after != rows_before_left),
        "duplicate_week_start_after_merge": int(merged["week_start"].duplicated().sum()),
        "matched_weeks": matched_weeks,
        "unmatched_weeks": unmatched_weeks,
        "unmatched_week_starts": unmatched_dates,
        "weather_coverage_pct": coverage_pct,
        "incomplete_weather_weeks": incomplete_list,
        "missing_values_after_merge": {
            col: int(merged[col].isna().sum()) for col in merged.columns if merged[col].isna().sum() > 0
        },
        "rain_median_threshold_mm": round(rain_median, 2),
        "sample_rows": [
            {
                "posisi": label,
                "week_start": row["week_start"].strftime("%Y-%m-%d"),
                "harga_rp_kg": float(row["harga_rp_kg"]),
                "wow_pct": None if pd.isna(row["wow_pct"]) else float(row["wow_pct"]),
                "curah_hujan_mm": None if pd.isna(row["curah_hujan_mm"]) else float(row["curah_hujan_mm"]),
                "suhu_rata_c": None if pd.isna(row["suhu_rata_c"]) else float(row["suhu_rata_c"]),
                "jumlah_hari_cuaca": None if pd.isna(row["jumlah_hari_cuaca"]) else int(row["jumlah_hari_cuaca"]),
            }
            for label, row in [
                ("awal", merged.iloc[0]),
                ("tengah", merged.iloc[len(merged) // 2]),
                ("akhir", merged.iloc[-1]),
            ]
        ],
    }

    return merged, validation_report


def save_integrated_dataset(df_integrated: pd.DataFrame, out_path: str | Path) -> Path:
    """Menyimpan dataset terintegrasi Minggu ke-11 tanpa menimpa dataset lama."""
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    df_integrated.to_csv(dest, index=False)
    return dest

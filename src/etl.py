"""Modul ETL (Extract, Transform, Load) untuk data harga cabai SIEC."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


REQUIRED_DAILY_COLUMNS = {"tanggal", "harga_rp_kg"}


def load_raw_pihps(csv_path: str | Path) -> pd.DataFrame:
    """Memuat dan membersihkan dataset harga harian PIHPS BI."""
    df = pd.read_csv(csv_path)
    df.columns = [c.strip().lower() for c in df.columns]

    missing_cols = REQUIRED_DAILY_COLUMNS - set(df.columns)
    if missing_cols:
        raise ValueError(f"Kolom wajib tidak ditemukan pada CSV: {sorted(missing_cols)}")

    df["tanggal"] = pd.to_datetime(df["tanggal"], errors="coerce")
    df = df.dropna(subset=["tanggal"]).sort_values("tanggal").reset_index(drop=True)
    df = df.drop_duplicates(subset=["tanggal"], keep="first").reset_index(drop=True)

    df["harga_rp_kg"] = pd.to_numeric(df["harga_rp_kg"], errors="coerce")
    df["is_imputasi"] = df["harga_rp_kg"].isna()
    df["harga_rp_kg"] = df["harga_rp_kg"].ffill().bfill()

    if (df["harga_rp_kg"] <= 0).any():
        raise ValueError("Ditemukan nilai harga <= 0 yang tidak valid secara ekonomi.")

    if "provinsi" not in df.columns:
        df["provinsi"] = "Jawa Barat"
    if "kota" not in df.columns:
        df["kota"] = "Kota Bekasi"
    if "komoditas" not in df.columns:
        df["komoditas"] = "Cabai Merah Keriting"

    # Pastikan hanya memproses komoditas Cabai Merah Keriting
    mask_cmk = df["komoditas"].astype(str).str.strip().str.lower() == "cabai merah keriting"
    if not mask_cmk.all():
        df = df[mask_cmk].reset_index(drop=True)
    if df.empty:
        raise ValueError("Data Cabai Merah Keriting tidak ditemukan di dalam dataset.")
    df["komoditas"] = "Cabai Merah Keriting"

    return df


def compute_week_start(tanggal_series: pd.Series) -> pd.Series:
    """Menghitung tanggal awal minggu (Minggu–Sabtu) sesuai standar mingguan SIEC."""
    dt = pd.to_datetime(tanggal_series, errors="coerce")
    return dt - pd.to_timedelta((dt.dt.day_of_week + 1) % 7, unit="D")


def aggregate_weekly(
    df_daily: pd.DataFrame,
    exog_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Mengagregasi data harian Cabai Merah Keriting menjadi deret waktu mingguan (Minggu–Sabtu)."""
    work = df_daily.copy()
    work["week_start"] = compute_week_start(work["tanggal"])

    weekly = (
        work.groupby("week_start", as_index=False)
        .agg(
            harga_rp_kg=("harga_rp_kg", "mean"),
            jumlah_hari=("harga_rp_kg", "count"),
            ada_imputasi=("is_imputasi", "any"),
        )
        .sort_values("week_start")
        .reset_index(drop=True)
    )

    weekly["komoditas"] = "Cabai Merah Keriting"
    weekly["kota"] = "Kota Bekasi"
    weekly["harga_rp_kg"] = weekly["harga_rp_kg"].round(2)
    weekly["log_harga"] = np.log(weekly["harga_rp_kg"])
    weekly["ma4_rp"] = weekly["harga_rp_kg"].rolling(window=4, min_periods=1).mean().round(2)
    weekly["wow_pct"] = (weekly["harga_rp_kg"].pct_change() * 100.0).round(2)
    weekly["dummy_hujan"] = weekly["week_start"].dt.month.isin([11, 12, 1, 2, 3]).astype(int)

    if exog_df is not None and not exog_df.empty:
        exog = exog_df.copy()
        exog.columns = [c.strip().lower() for c in exog.columns]
        if "tanggal" in exog.columns and "week_start" not in exog.columns:
            exog["tanggal"] = pd.to_datetime(exog["tanggal"], errors="coerce")
            exog["week_start"] = exog["tanggal"] - pd.to_timedelta(
                (exog["tanggal"].dt.day_of_week + 1) % 7, unit="D"
            )
            num_cols = [
                c for c in exog.select_dtypes(include=[np.number]).columns if c != "week_start"
            ]
            exog = exog.groupby("week_start", as_index=False)[num_cols].mean()
        else:
            exog["week_start"] = pd.to_datetime(exog["week_start"], errors="coerce")

        weekly = weekly.merge(exog, on="week_start", how="left")
        for col in ("stok_cabai_ton", "nino_34"):
            if col in weekly.columns:
                weekly[col] = weekly[col].interpolate(method="linear", limit_direction="both")

    return weekly


def compute_descriptive_stats(
    df_daily: pd.DataFrame,
    df_weekly: pd.DataFrame,
) -> dict[str, Any]:
    """Menghitung statistik deskriptif harian, mingguan, persistensi, dan efek musim."""
    s = df_daily["harga_rp_kg"]
    w = df_weekly["harga_rp_kg"]
    rain_mask = df_weekly["dummy_hujan"] == 1

    rain_mean = float(w[rain_mask].mean()) if rain_mask.any() else 0.0
    dry_mean = float(w[~rain_mask].mean()) if (~rain_mask).any() else 0.0
    rain_premium_pct = ((rain_mean / dry_mean) - 1.0) * 100.0 if dry_mean > 0 else 0.0

    _, mw_pval = stats.mannwhitneyu(w[rain_mask], w[~rain_mask], alternative="two-sided")
    slope_week, _, r_val, _, _ = stats.linregress(np.arange(len(w)), w.values)

    return {
        "n_daily": int(len(df_daily)),
        "n_weekly": int(len(df_weekly)),
        "date_min": df_daily["tanggal"].min().strftime("%Y-%m-%d"),
        "date_max": df_daily["tanggal"].max().strftime("%Y-%m-%d"),
        "daily_mean": round(float(s.mean()), 0),
        "daily_median": round(float(s.median()), 0),
        "daily_std": round(float(s.std()), 0),
        "daily_min": round(float(s.min()), 0),
        "daily_max": round(float(s.max()), 0),
        "weekly_mean": round(float(w.mean()), 0),
        "weekly_std": round(float(w.std()), 0),
        "autocorr_lag1": round(float(w.autocorr(lag=1)), 4),
        "autocorr_lag26": round(float(w.autocorr(lag=26)), 4),
        "rain_mean": round(rain_mean, 0),
        "dry_mean": round(dry_mean, 0),
        "rain_premium_pct": round(rain_premium_pct, 2),
        "rain_mannwhitney_p": round(float(mw_pval), 6),
        "trend_slope_per_year": round(float(slope_week * 52), 0),
        "trend_r2": round(float(r_val ** 2), 4),
        "pct_days_above_hap": round(float((s > 55000).mean() * 100), 1),
        "pct_days_above_70k": round(float((s >= 70000).mean() * 100), 1),
    }


def save_processed(df_weekly: pd.DataFrame, out_path: str | Path) -> Path:
    """Menyimpan dataset mingguan terolah ke CSV."""
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    df_weekly.to_csv(dest, index=False)
    return dest

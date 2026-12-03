"""Skrip pengambilan data cuaca historis Open-Meteo (model ERA5) untuk Kota Bekasi.

Menyimpan data mentah tanpa mengubah nilai sumber ke:
    data/raw/curah_hujan_bekasi_2023_2026.csv
Serta metadata sumber, koordinat, periode, satuan, dan audit kualitas ke:
    data/raw/curah_hujan_bekasi_2023_2026_metadata.json
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_OUT_CSV = ROOT_DIR / "data" / "raw" / "curah_hujan_bekasi_2023_2026.csv"
DEFAULT_META_JSON = ROOT_DIR / "data" / "raw" / "curah_hujan_bekasi_2023_2026_metadata.json"

OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
# Titik representatif pusat Kota Bekasi (kawasan Alun-Alun & Kantor Pemkot Bekasi, Bekasi Selatan)
# Sumber referensi koordinat: GeoNames / OpenStreetMap Nominatim untuk Kota Bekasi (-6.2383, 106.9756)
BEKASI_LAT = -6.2383
BEKASI_LON = 106.9756
COORDINATE_SOURCE = (
    "Pusat Kota Bekasi (kawasan Pemkot/Alun-Alun Kota Bekasi, Jl. Jend. Ahmad Yani), "
    "referensi geografis OpenStreetMap/GeoNames (-6.2383, 106.9756)."
)
START_DATE = "2023-01-02"
END_DATE = "2026-10-23"
TIMEZONE = "Asia/Jakarta"
WEATHER_MODEL = "era5"
DAILY_VARIABLES = ("precipitation_sum", "temperature_2m_mean")


def fetch_open_meteo_era5(
    latitude: float = BEKASI_LAT,
    longitude: float = BEKASI_LON,
    start_date: str = START_DATE,
    end_date: str = END_DATE,
    timezone_name: str = TIMEZONE,
    model: str = WEATHER_MODEL,
    timeout_sec: int = 30,
) -> dict[str, Any]:
    """Mengambil respons JSON mentah dari Open-Meteo Archive API dengan validasi HTTP & struktur."""
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start_date,
        "end_date": end_date,
        "daily": ",".join(DAILY_VARIABLES),
        "timezone": timezone_name,
        "models": model,
    }
    try:
        resp = requests.get(OPEN_METEO_ARCHIVE_URL, params=params, timeout=timeout_sec)
    except requests.RequestException as exc:
        raise RuntimeError(f"Gagal menghubungi Open-Meteo API: {exc}") from exc

    if resp.status_code != 200:
        raise RuntimeError(
            f"Open-Meteo API mengembalikan HTTP {resp.status_code}: {resp.text[:300]}"
        )

    try:
        payload = resp.json()
    except ValueError as exc:
        raise RuntimeError("Respons Open-Meteo API bukan JSON yang valid.") from exc

    if not isinstance(payload, dict) or payload.get("error"):
        reason = payload.get("reason", "Unknown API error") if isinstance(payload, dict) else "Invalid payload"
        raise RuntimeError(f"Open-Meteo API melaporkan kesalahan: {reason}")

    daily = payload.get("daily")
    if not isinstance(daily, dict):
        raise ValueError("Respons Open-Meteo tidak memiliki blok 'daily'.")

    required_keys = {"time", *DAILY_VARIABLES}
    missing_keys = required_keys - set(daily.keys())
    if missing_keys:
        raise ValueError(f"Kolom harian tidak lengkap pada respons API: {sorted(missing_keys)}")

    n_rows = len(daily["time"])
    for key in DAILY_VARIABLES:
        if len(daily[key]) != n_rows:
            raise ValueError(f"Panjang array '{key}' ({len(daily[key])}) tidak sama dengan 'time' ({n_rows}).")

    return payload


def validate_weather_dataframe(payload: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Memvalidasi tipe data, missing values, dan duplikasi tanpa mengubah nilai sumber."""
    daily = payload["daily"]
    df = pd.DataFrame(
        {
            "tanggal": daily["time"],
            "precipitation_sum": daily["precipitation_sum"],
            "temperature_2m_mean": daily["temperature_2m_mean"],
        }
    )

    parsed_dates = pd.to_datetime(df["tanggal"], format="%Y-%m-%d", errors="coerce")
    invalid_dates = int(parsed_dates.isna().sum())
    if invalid_dates > 0:
        raise ValueError(f"Ditemukan {invalid_dates} baris tanggal tidak valid pada respons cuaca.")

    df["precipitation_sum"] = pd.to_numeric(df["precipitation_sum"], errors="coerce")
    df["temperature_2m_mean"] = pd.to_numeric(df["temperature_2m_mean"], errors="coerce")

    dup_dates = int(df["tanggal"].duplicated().sum())
    if dup_dates > 0:
        raise ValueError(f"Ditemukan {dup_dates} tanggal duplikat pada respons cuaca.")

    missing_counts = {
        "tanggal": int(df["tanggal"].isna().sum()),
        "precipitation_sum": int(df["precipitation_sum"].isna().sum()),
        "temperature_2m_mean": int(df["temperature_2m_mean"].isna().sum()),
    }

    units = payload.get("daily_units", {})
    audit = {
        "row_count": int(len(df)),
        "date_min": str(df["tanggal"].min()) if not df.empty else None,
        "date_max": str(df["tanggal"].max()) if not df.empty else None,
        "duplicate_dates": dup_dates,
        "missing_values": missing_counts,
        "units": {
            "tanggal": units.get("time", "iso8601"),
            "precipitation_sum": units.get("precipitation_sum", "mm"),
            "temperature_2m_mean": units.get("temperature_2m_mean", "°C"),
        },
        "grid_latitude": payload.get("latitude"),
        "grid_longitude": payload.get("longitude"),
        "elevation_m": payload.get("elevation"),
    }
    return df, audit


def download_weather_data(
    out_csv: Path = DEFAULT_OUT_CSV,
    meta_json: Path = DEFAULT_META_JSON,
    force: bool = False,
) -> Path:
    """Mengunduh dan menyimpan data cuaca mentah jika belum tersedia (atau jika force=True)."""
    if out_csv.exists() and not force:
        print(f"[SKIP] File sudah tersedia: {out_csv}. Gunakan --force untuk mengunduh ulang.")
        return out_csv

    payload = fetch_open_meteo_era5()
    df_weather, audit = validate_weather_dataframe(payload)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_weather.to_csv(out_csv, index=False)

    metadata = {
        "source_name": "Open-Meteo Historical Weather API",
        "endpoint": OPEN_METEO_ARCHIVE_URL,
        "model": WEATHER_MODEL,
        "location": "Kota Bekasi, Jawa Barat, Indonesia",
        "requested_coordinates": {"latitude": BEKASI_LAT, "longitude": BEKASI_LON},
        "coordinate_source": COORDINATE_SOURCE,
        "timezone": payload.get("timezone", TIMEZONE),
        "requested_period": {"start_date": START_DATE, "end_date": END_DATE},
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "variables": {
            "precipitation_sum": "Total curah hujan harian (mm)",
            "temperature_2m_mean": "Rata-rata suhu udara 2m harian (°C)",
        },
        "audit": audit,
    }
    with open(meta_json, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print(
        f"[OK] Tersimpan {audit['row_count']} baris ({audit['date_min']} s.d. {audit['date_max']}) ke {out_csv}"
    )
    print(f"     Missing values: {audit['missing_values']} | Duplikat: {audit['duplicate_dates']}")
    return out_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="Unduh data cuaca historis ERA5 Kota Bekasi.")
    parser.add_argument("--force", action="store_true", help="Paksa unduh ulang meski file sudah ada.")
    args = parser.parse_args()
    download_weather_data(force=args.force)


if __name__ == "__main__":
    main()

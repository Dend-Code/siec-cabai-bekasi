"""Modul Decision Support System (DSS) & Early Warning System SIEC."""

from __future__ import annotations

from typing import Any

import pandas as pd


DEFAULT_THRESHOLDS = {
    "hap_bawah_rp": 37000.0,
    "hap_atas_rp": 55000.0,
    "ambang_bahaya_rp": 70000.0,
    "ambang_wow_pct": 20.0,
    "plafon_beli_aman_rp": 62000.0,
    "daya_tahan_susut_hari": 3,
}


def evaluate_market_status(
    df_weekly: pd.DataFrame,
    thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Mengevaluasi status pasar minggu berjalan dan tingkat siaga."""
    cfg = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    latest = df_weekly.iloc[-1]
    prev = df_weekly.iloc[-2] if len(df_weekly) > 1 else latest

    harga = float(latest["harga_rp_kg"])
    ma4 = float(latest["ma4_rp"])
    wow_pct = float(latest["wow_pct"]) if pd.notna(latest["wow_pct"]) else 0.0
    hap_atas = cfg["hap_atas_rp"]
    ambang_bahaya = cfg["ambang_bahaya_rp"]
    ambang_wow = cfg["ambang_wow_pct"]

    selisih_hap_rp = harga - hap_atas
    selisih_hap_pct = (selisih_hap_rp / hap_atas) * 100.0
    di_atas_ma4 = harga > ma4
    rain_season = bool(int(latest.get("dummy_hujan", 0)) == 1)

    pemicu_harga = harga >= ambang_bahaya
    pemicu_wow = wow_pct >= ambang_wow
    pemicu_hap = harga > hap_atas

    if pemicu_harga or pemicu_wow:
        status_siaga = "BAHAYA"
        warna_siaga = "red"
    elif pemicu_hap or di_atas_ma4:
        status_siaga = "WASPADA"
        warna_siaga = "orange"
    else:
        status_siaga = "NORMAL"
        warna_siaga = "green"

    return {
        "week_start": latest["week_start"].strftime("%Y-%m-%d"),
        "harga_terkini": round(harga, 0),
        "harga_minggu_lalu": round(float(prev["harga_rp_kg"]), 0),
        "ma4_rp": round(ma4, 0),
        "wow_pct": round(wow_pct, 2),
        "hap_atas_rp": hap_atas,
        "selisih_hap_rp": round(selisih_hap_rp, 0),
        "selisih_hap_pct": round(selisih_hap_pct, 1),
        "di_atas_ma4": di_atas_ma4,
        "deviasi_ma4_rp": round(harga - ma4, 0),
        "musim_hujan": rain_season,
        "status_siaga": status_siaga,
        "warna_siaga": warna_siaga,
        "pemicu_harga_70k": pemicu_harga,
        "pemicu_wow_20pct": pemicu_wow,
    }


def generate_trader_recommendation(
    market_status: dict[str, Any],
    forecast_df: pd.DataFrame,
    eval_rows: list[dict[str, Any]],
    thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Menyusun rekomendasi pendukung keputusan pedagang (BUKAN keputusan otomatis)."""
    cfg = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    harga = market_status["harga_terkini"]
    plafon = cfg["plafon_beli_aman_rp"]
    susut_hari = int(cfg["daya_tahan_susut_hari"])

    prob_w1 = float(forecast_df["prob_tembus_70k_pct"].iloc[0])
    prob_w4 = float(forecast_df["prob_tembus_70k_pct"].iloc[min(3, len(forecast_df) - 1)])
    pred_w4 = float(forecast_df["harga_prediksi"].iloc[min(3, len(forecast_df) - 1)])

    h1_rows = [r for r in eval_rows if r["horizon_minggu"] == 1 and "ARIMA" in r["model"]]
    beats_naive_h1 = bool(h1_rows and h1_rows[0]["unggul_dari_naive"])

    if market_status["status_siaga"] == "BAHAYA":
        strategi = "BELI BERTAHAP KETAT (JANGAN MENYETOK BESAR)"
        stok_target = f"Maksimal kebutuhan {susut_hari - 1}–{susut_hari} hari jual (risiko susut & koreksi)"
        alasan = (
            f"Harga berada pada level siaga tinggi (Rp{harga:,.0f}/kg, di atas ambang Rp70.000/kg atau lonjakan cepat). "
            f"Secara historis, puncak harga ekstrem berisiko berbalik tajam (seperti koreksi -55,4% pada 2024), "
            f"sementara cabai segar mulai susut/membusuk setelah ±{susut_hari} hari."
        )
        plafon_saran = min(plafon, harga * 0.92)
    elif market_status["status_siaga"] == "WASPADA":
        strategi = "BELI BERTAHAP + BANDINGKAN PASOKAN HULU"
        stok_target = f"Pertahankan stok minimum operasi {susut_hari} hari; hindari spekulasi jangka panjang"
        alasan = (
            f"Harga (Rp{harga:,.0f}/kg) melampaui HAP Bapanas (Rp55.000/kg) dan/atau berada di atas MA4. "
            f"Proyeksi minggu ke-4 mengarah ke Rp{pred_w4:,.0f}/kg dengan probabilitas menembus Rp70.000 sebesar {prob_w4:.1f}%."
        )
        plafon_saran = plafon
    else:
        strategi = "PEMBELIAN NORMAL TERUKUR + SIAPKAN PEMASOK ALTERNATIF"
        stok_target = f"Stok aman operasional {susut_hari} hari; siapkan pemasok cadangan menjelang musim hujan"
        alasan = (
            f"Harga (Rp{harga:,.0f}/kg) berada dalam rentang normal/terkendali di bawah ambang bahaya. "
            f"Tetap pantau deviasi MA4 dan sinyal awal musim hujan."
        )
        plafon_saran = min(plafon, cfg["hap_atas_rp"])

    tingkat_keyakinan = (
        "Sedang–Tinggi (Horizon 1W unggul tipis vs Naive; 4W mengikuti volatilitas siklus)"
        if beats_naive_h1
        else "Sedang–Rendah (Model tidak mengalahkan Naive; gunakan interval ketidakpastian secara hati-hati)"
    )

    return {
        "catatan_dss": "Rekomendasi bersifat Pendukung Keputusan (Decision Support System), BUKAN keputusan otomatis.",
        "strategi_beli": strategi,
        "batas_atas_beli_rp": round(plafon_saran, -2),
        "stok_minimum_saran": stok_target,
        "alasan": alasan,
        "probabilitas_w1_tembus_70k": prob_w1,
        "probabilitas_w4_tembus_70k": prob_w4,
        "tingkat_keyakinan": tingkat_keyakinan,
    }


def evaluate_tpid_triggers(
    market_status: dict[str, Any],
    forecast_df: pd.DataFrame,
) -> dict[str, Any]:
    """Mengevaluasi 4 pemicu intervensi pasar untuk Dinas & TPID Kota Bekasi."""
    prob_w4 = float(forecast_df["prob_tembus_70k_pct"].iloc[min(3, len(forecast_df) - 1)])

    triggers = [
        {
            "pemicu": "1. Harga Eceran >= Rp70.000/kg",
            "nilai_saat_ini": f"Rp{market_status['harga_terkini']:,.0f}/kg",
            "status": "TERPENUHI" if market_status["pemicu_harga_70k"] else "BELUM TERPENUHI",
            "aktif": market_status["pemicu_harga_70k"],
        },
        {
            "pemicu": "2. Lonjakan Mingguan (%WoW) >= 20%",
            "nilai_saat_ini": f"{market_status['wow_pct']:+.2f}%",
            "status": "TERPENUHI" if market_status["pemicu_wow_20pct"] else "BELUM TERPENUHI",
            "aktif": market_status["pemicu_wow_20pct"],
        },
        {
            "pemicu": "3. Deviasi Positif di Atas MA4",
            "nilai_saat_ini": f"Rp{market_status['deviasi_ma4_rp']:+,.0f} vs MA4 (Rp{market_status['ma4_rp']:,.0f})",
            "status": "TERPENUHI" if market_status["di_atas_ma4"] else "BELUM TERPENUHI",
            "aktif": market_status["di_atas_ma4"],
        },
        {
            "pemicu": "4. Fase Musim Hujan (Nov–Mar) / Risiko Proyeksi 4W",
            "nilai_saat_ini": f"{'Musim Hujan' if market_status['musim_hujan'] else 'Non-Hujan'} (Prob W+4 >=70rb: {prob_w4:.1f}%)",
            "status": "WASPADA IKLIM" if (market_status["musim_hujan"] or prob_w4 >= 35.0) else "TERKENDALI",
            "aktif": market_status["musim_hujan"] or prob_w4 >= 35.0,
        },
    ]

    active_count = sum(1 for t in triggers if t["aktif"])
    if market_status["pemicu_harga_70k"] or market_status["pemicu_wow_20pct"]:
        rekomendasi_tpid = (
            "SIAGA INTERVENSI PASAR: Koordinasikan fasilitasi pasokan antarwilayah (KAD) dari sentra surplus "
            "(mis. Jawa Timur) menuju Pasar Induk Cibitung & Pasar Baru Bekasi, serta siapkan operasi pasar bersubsidi."
        )
    elif active_count >= 2:
        rekomendasi_tpid = (
            "SIAGA DINI / PEMANTAUAN INTENSIF: Harga telah melampaui HAP (Rp55.000) atau tren MA4 menanjak. "
            "Lakukan verifikasi stok harian bersama pengelola Pasar Induk Cibitung dan PIKJ."
        )
    else:
        rekomendasi_tpid = (
            "KONDISI NORMAL: Belum diperlukan intervensi operasi pasar; lanjutkan pemantauan rutin mingguan PIHPS."
        )

    return {
        "catatan_dss": "Hasil evaluasi merupakan masukan kebijakan TPID, bukan perintah intervensi otomatis.",
        "jumlah_pemicu_aktif": active_count,
        "triggers": triggers,
        "rekomendasi_kebijakan": rekomendasi_tpid,
    }

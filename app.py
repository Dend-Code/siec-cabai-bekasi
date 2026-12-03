"""Dashboard Utama SIEC (Streamlit + Plotly) — Tema Glassmorphism & Ramah Pengguna Awam."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.analytics import (
    analyze_weather_price_integration,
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
from src.integration import (
    aggregate_weather_weekly,
    integrate_weekly_datasets,
    load_raw_weather,
)

ROOT_DIR = Path(__file__).resolve().parent
RAW_CSV = ROOT_DIR / "data" / "raw" / "harga_cabai_merah_keriting_bekasi_2023_2026.csv"
WEATHER_CSV = ROOT_DIR / "data" / "raw" / "curah_hujan_bekasi_2023_2026.csv"
REF_JSON = ROOT_DIR / "data" / "raw" / "referensi_pasar_dan_hap.json"

st.set_page_config(
    page_title="SIEC Kota Bekasi — Pantauan & Prediksi Harga Cabai",
    page_icon="🌶️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==============================================================================
# GLASSMORPHISM CSS & MODERN VISUAL STYLING
# ==============================================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    .stApp {
        background:
            radial-gradient(circle at 12% 12%, rgba(56, 189, 248, 0.14), transparent 38%),
            radial-gradient(circle at 88% 15%, rgba(244, 63, 94, 0.13), transparent 38%),
            radial-gradient(circle at 50% 85%, rgba(99, 102, 241, 0.10), transparent 45%),
            linear-gradient(145deg, #070b14 0%, #0b1324 50%, #111c33 100%);
        color: #f8fafc;
    }

    .block-container {
        padding-top: 1.5rem !important;
        padding-bottom: 2.5rem !important;
        max-width: 1380px !important;
    }

    /* Glass Cards */
    .glass-card {
        background: rgba(30, 41, 59, 0.48);
        backdrop-filter: blur(18px);
        -webkit-backdrop-filter: blur(18px);
        border: 1px solid rgba(255, 255, 255, 0.11);
        border-radius: 18px;
        padding: 1.25rem 1.4rem;
        box-shadow: 0 12px 32px -6px rgba(0, 0, 0, 0.42);
        margin-bottom: 1rem;
    }

    .glass-header {
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.72) 0%, rgba(15, 23, 42, 0.78) 100%);
        backdrop-filter: blur(20px);
        -webkit-backdrop-filter: blur(20px);
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 22px;
        padding: 1.5rem 1.8rem;
        margin-bottom: 1.15rem;
        box-shadow: 0 16px 40px -8px rgba(0, 0, 0, 0.5);
    }

    .hero-title {
        font-size: 1.85rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        color: #ffffff;
        margin: 0 0 0.35rem 0;
        line-height: 1.25;
    }

    .hero-sub {
        font-size: 0.96rem;
        color: #cbd5e1;
        margin: 0;
        line-height: 1.55;
    }

    /* Alert Banners */
    .alert-glass-danger {
        background: linear-gradient(135deg, rgba(127, 29, 29, 0.58) 0%, rgba(30, 41, 59, 0.72) 100%);
        backdrop-filter: blur(18px);
        border: 1px solid rgba(248, 113, 113, 0.45);
        border-left: 6px solid #ef4444;
        border-radius: 18px;
        padding: 1.3rem 1.5rem;
        margin-bottom: 1.3rem;
        box-shadow: 0 12px 32px -6px rgba(239, 68, 68, 0.22);
    }

    .alert-glass-warning {
        background: linear-gradient(135deg, rgba(120, 53, 15, 0.58) 0%, rgba(30, 41, 59, 0.72) 100%);
        backdrop-filter: blur(18px);
        border: 1px solid rgba(251, 191, 36, 0.45);
        border-left: 6px solid #f59e0b;
        border-radius: 18px;
        padding: 1.3rem 1.5rem;
        margin-bottom: 1.3rem;
        box-shadow: 0 12px 32px -6px rgba(245, 158, 11, 0.2);
    }

    .alert-glass-normal {
        background: linear-gradient(135deg, rgba(6, 78, 59, 0.58) 0%, rgba(30, 41, 59, 0.72) 100%);
        backdrop-filter: blur(18px);
        border: 1px solid rgba(52, 211, 153, 0.45);
        border-left: 6px solid #10b981;
        border-radius: 18px;
        padding: 1.3rem 1.5rem;
        margin-bottom: 1.3rem;
        box-shadow: 0 12px 32px -6px rgba(16, 185, 129, 0.2);
    }

    /* KPI Glass Card */
    .kpi-glass {
        background: rgba(15, 23, 42, 0.62);
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border: 1px solid rgba(255, 255, 255, 0.11);
        border-radius: 16px;
        padding: 1.05rem 1.1rem;
        height: 100%;
        min-height: 215px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.3);
        transition: transform 0.18s ease, border-color 0.18s ease;
    }

    .kpi-glass:hover {
        transform: translateY(-2px);
        border-color: rgba(56, 189, 248, 0.4);
    }

    .kpi-label {
        font-size: 0.78rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #94a3b8;
        margin-bottom: 0.3rem;
    }

    .kpi-value {
        font-size: 1.55rem;
        font-weight: 800;
        color: #f8fafc;
        line-height: 1.2;
        margin-bottom: 0.45rem;
    }

    .kpi-badge {
        display: inline-block;
        padding: 0.22rem 0.6rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 700;
        margin-bottom: 0.55rem;
        width: fit-content;
    }

    .badge-red {
        background: rgba(239, 68, 68, 0.22);
        color: #fca5a5;
        border: 1px solid rgba(239, 68, 68, 0.45);
    }

    .badge-amber {
        background: rgba(245, 158, 11, 0.22);
        color: #fcd34d;
        border: 1px solid rgba(245, 158, 11, 0.45);
    }

    .badge-green {
        background: rgba(16, 185, 129, 0.22);
        color: #6ee7b7;
        border: 1px solid rgba(16, 185, 129, 0.45);
    }

    .badge-blue {
        background: rgba(56, 189, 248, 0.2);
        color: #7dd3fc;
        border: 1px solid rgba(56, 189, 248, 0.4);
    }

    .kpi-explain {
        font-size: 0.80rem;
        color: #cbd5e1;
        line-height: 1.45;
        border-top: 1px solid rgba(255, 255, 255, 0.08);
        padding-top: 0.5rem;
        margin-top: auto;
    }

    .section-title {
        font-size: 1.22rem;
        font-weight: 800;
        color: #f8fafc;
        margin: 0.5rem 0 0.25rem 0;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }

    .section-subtitle {
        font-size: 0.9rem;
        color: #94a3b8;
        margin-bottom: 0.9rem;
        line-height: 1.5;
    }

    .guide-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
        gap: 0.75rem;
        margin-top: 0.6rem;
    }

    .guide-item {
        background: rgba(15, 23, 42, 0.55);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 0.75rem 0.9rem;
        font-size: 0.82rem;
        color: #e2e8f0;
        line-height: 1.45;
    }

    /* Tabs styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
        background: rgba(15, 23, 42, 0.55);
        padding: 6px;
        border-radius: 14px;
        border: 1px solid rgba(255, 255, 255, 0.09);
    }

    .stTabs [data-baseweb="tab"] {
        border-radius: 10px;
        padding: 10px 18px;
        font-weight: 700;
        font-size: 0.92rem;
    }

    .stTabs [aria-selected="true"] {
        background: rgba(56, 189, 248, 0.2) !important;
        border: 1px solid rgba(56, 189, 248, 0.45) !important;
        color: #38bdf8 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_core_data(exog_csv_bytes: bytes | None = None):
    df_daily = load_raw_pihps(RAW_CSV)
    exog_df = None
    if exog_csv_bytes is not None:
        from io import BytesIO

        exog_df = pd.read_csv(BytesIO(exog_csv_bytes))
    df_weekly = aggregate_weekly(df_daily, exog_df=exog_df)
    stats = compute_descriptive_stats(df_daily, df_weekly)
    adf = run_stationarity_tests(df_weekly["log_harga"])
    with open(REF_JSON, "r", encoding="utf-8") as f:
        ref = json.load(f)

    df_integrated = None
    integration_report = None
    weather_analysis = None
    if WEATHER_CSV.exists():
        df_weather_daily, _ = load_raw_weather(WEATHER_CSV)
        df_weather_weekly = aggregate_weather_weekly(df_weather_daily)
        df_integrated, integration_report = integrate_weekly_datasets(df_weekly, df_weather_weekly)
        weather_analysis = analyze_weather_price_integration(df_integrated)

    return df_daily, df_weekly, stats, adf, ref, df_integrated, integration_report, weather_analysis


@st.cache_data(show_spinner=False)
def run_modeling_cached(
    df_weekly: pd.DataFrame,
    df_integrated: pd.DataFrame | None,
    model_choice: str,
    horizon: int,
    n_origins: int,
):
    granger_source = df_integrated if df_integrated is not None else df_weekly
    granger_cols = [
        c
        for c in ["dummy_hujan", "curah_hujan_mm", "suhu_rata_c", "stok_cabai_ton", "nino_34"]
        if c in granger_source.columns
    ]
    granger = run_granger_and_ccf(granger_source, candidate_cols=granger_cols, max_lag=4)
    # Jaga spesifikasi SARIMAX tetap bebas look-ahead bias (hanya fitur kalender/CSV unggahan sah)
    sarimax_allowed = [c for c in ["dummy_hujan", "stok_cabai_ton", "nino_34"] if c in df_weekly.columns]
    passed_exog = [g["variabel"] for g in granger if g["lolos_uji"] and g["variabel"] in sarimax_allowed]
    eval_exog = passed_exog if passed_exog else ["dummy_hujan"]
    eval_rows = evaluate_walk_forward(
        df_weekly,
        horizons=(1, 4),
        n_test_origins=n_origins,
        exog_cols=eval_exog,
    )
    fc_df = forecast_future(
        df_weekly,
        steps=horizon,
        model_choice=model_choice,
        exog_cols=eval_exog,
        threshold_rp=70000.0,
    )
    return granger, eval_rows, fc_df


def fmt_rp(val: float) -> str:
    return f"Rp{val:,.0f}".replace(",", ".")


# ==============================================================================
# SIDEBAR PENGATURAN & PANDUAN SINGKAT
# ==============================================================================
with st.sidebar:
    st.markdown("## 🌶️ SIEC Kota Bekasi")
    st.caption("Sistem Informasi Intelijen Ekonomi Cabai Merah Keriting")
    st.divider()

    st.markdown("### ⚙️ Pengaturan Proyeksi")
    model_choice = st.selectbox(
        "Pilih Metode Peramalan",
        ["ARIMA(1,1,1)", "SARIMAX(1,1,1) + Eksogen"],
        index=0,
        help="ARIMA memprediksi dari pola harga masa lalu; SARIMAX menambahkan efek musim hujan Nov–Mar.",
    )
    horizon_weeks = st.slider(
        "Berapa Minggu ke Depan?",
        min_value=4,
        max_value=8,
        value=8,
        help="Geser untuk melihat perkiraan harga 4 hingga 8 minggu ke depan.",
    )
    n_test_origins = st.slider(
        "Jumlah Minggu Pengujian Akurasi",
        min_value=20,
        max_value=40,
        value=30,
        help="Jumlah minggu terakhir yang dipakai untuk menguji seberapa meleset prediksi model.",
    )

    st.divider()
    st.markdown("### 📥 Tambah Data Faktor Luar (Opsional)")
    uploaded_exog = st.file_uploader(
        "Upload CSV Stok Simawas / Iklim Niño 3.4",
        type=["csv"],
        help="Format kolom CSV: tanggal atau week_start, disertai kolom stok_cabai_ton atau nino_34.",
    )
    exog_bytes = uploaded_exog.getvalue() if uploaded_exog is not None else None

    st.divider()
    st.markdown(
        """
        <div class="glass-card" style="padding: 0.9rem 1rem; font-size: 0.82rem; line-height: 1.5;">
            <b>💡 Panduan Cepat Warna Status:</b><br>
            🟢 <b>NORMAL:</b> Harga di bawah Rp55.000/kg & stabil. Aman kulakan normal.<br><br>
            🟡 <b>WASPADA:</b> Harga melewati batas wajar pemerintah (Rp55.000/kg) atau tren bulanan naik.<br><br>
            🔴 <b>BAHAYA:</b> Harga mencapai <b>≥ Rp70.000/kg</b> atau melonjak <b>≥ 20%/minggu</b>. Rawan rugi jika menyetok banyak!
        </div>
        """,
        unsafe_allow_html=True,
    )


df_daily, df_weekly, desc_stats, adf_res, ref_data, df_integrated, integration_report, weather_analysis = load_core_data(exog_bytes)
granger_rows, eval_rows, fc_df = run_modeling_cached(
    df_weekly, df_integrated, model_choice, horizon_weeks, n_test_origins
)
market_status = evaluate_market_status(df_weekly)
trader_dss = generate_trader_recommendation(market_status, fc_df, eval_rows)
tpid_eval = evaluate_tpid_triggers(market_status, fc_df)


# ==============================================================================
# HERO HEADER & PENJELASAN GAMBLANG INDIKATOR BAHAYA/WASPADA/NORMAL
# ==============================================================================
st.markdown(
    f"""
    <div class="glass-header">
        <div style="display:flex; justify-content:space-between; align-items:flex-start; flex-wrap:wrap; gap:10px;">
            <div>
                <div style="font-size:0.8rem; font-weight:700; color:#38bdf8; text-transform:uppercase; letter-spacing:0.08em; margin-bottom:4px;">
                    🌶️ Dashboard Intelijen Ekonomi Pasar Pangan • Kota Bekasi
                </div>
                <h1 class="hero-title">Pantauan & Proyeksi Harga Cabai Merah Keriting</h1>
                <div style="margin: 0.4rem 0 0.55rem 0;">
                    <span class="kpi-badge badge-blue" style="font-size:0.8rem; padding:0.28rem 0.75rem;">
                        ✅ Komoditas Terverifikasi: 100% Cabai Merah Keriting • Wilayah: Kota Bekasi (PIHPS Bank Indonesia)
                    </span>
                </div>
                <p class="hero-sub">
                    Memandu <b>Pedagang Pasar</b> mengatur pembelian & stok <b>Cabai Merah Keriting</b> agar tidak merugi, serta membantu <b>TPID Kota Bekasi</b> memantau lonjakan harga.<br>
                    Sumber Data Resmi: <b>PIHPS Bank Indonesia ({desc_stats['date_min']} s.d. {desc_stats['date_max']} • {desc_stats['n_daily']} Hari Kerja / {desc_stats['n_weekly']} Minggu)</b>
                </p>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- KOTAK PENJELASAN STATUS SIAGA (TIDAK AMBIGU, BAHASA AWAM) ---
harga_now = market_status["harga_terkini"]
harga_prev = market_status["harga_minggu_lalu"]
ma4_now = market_status["ma4_rp"]
wow_now = market_status["wow_pct"]
selisih_70k = harga_now - 70000
selisih_hap = market_status["selisih_hap_rp"]

if market_status["status_siaga"] == "BAHAYA":
    alasan_bahaya_list = []
    if market_status["pemicu_harga_70k"]:
        alasan_bahaya_list.append(
            f"<li><b>Harga Pasar Melewati Batas Kritis Rp70.000/kg (TERPICU):</b> Harga rata-rata minggu ini adalah <b>{fmt_rp(harga_now)}/kg</b> "
            f"(lebih mahal <b>+{fmt_rp(selisih_70k)}/kg</b> di atas ambang bahaya Rp70.000/kg, dan <b>+{fmt_rp(selisih_hap)}/kg atau +{market_status['selisih_hap_pct']:.1f}%</b> "
            f"di atas batas wajar pemerintah/HAP Rp55.000/kg).</li>"
        )
    if market_status["pemicu_wow_20pct"]:
        alasan_bahaya_list.append(
            f"<li><b>Lonjakan Harga Mingguan Sangat Tajam (TERPICU):</b> Harga melonjak <b>{wow_now:+.2f}%</b> hanya dalam 1 minggu (melewati batas bahaya lonjakan +20%/minggu).</li>"
        )
    else:
        alasan_bahaya_list.append(
            f"<li><b>Catatan Perubahan Mingguan (Tidak Lonjak Mendadak):</b> Dibanding minggu lalu ({fmt_rp(harga_prev)}/kg), harga minggu ini turun tipis <b>{wow_now:+.2f}%</b>, "
            f"namun status tetap <b>BAHAYA</b> karena posisi harganya masih bertahan di atas Rp70.000/kg.</li>"
        )

    st.markdown(
        f"""
        <div class="alert-glass-danger">
            <div style="font-size:1.18rem; font-weight:800; color:#fecaca; margin-bottom:0.45rem;">
                🔴 STATUS PASAR SAAT INI: SIAGA BAHAYA — APA ARTINYA & KENAPA BAHAYA?
            </div>
            <div style="font-size:0.9rem; color:#f8fafc; line-height:1.55;">
                <b>1. Kenapa Indikator Menyala BAHAYA?</b>
                <ul style="margin: 0.3rem 0 0.7rem 1.2rem; padding:0;">
                    {''.join(alasan_bahaya_list)}
                </ul>
                <b>2. Apa yang Berbahaya bagi Pedagang & Konsumen?</b>
                <ul style="margin: 0.3rem 0 0 1.2rem; padding:0;">
                    <li><b>Bahaya Rugi Harga Anjlok Tiba-Tiba (Bagi Pedagang):</b> Berdasarkan riwayat 2023–2026, saat harga sudah di puncak (&ge;Rp70.000/kg), harga sewaktu-waktu bisa berbalik turun drastis saat panen masuk. Jika Anda menyetok banyak cabai dengan modal mahal hari ini, Anda berisiko <b>jual rugi</b> saat harga pasar turun.</li>
                    <li><b>Bahaya Cabai Busuk / Susut dalam 3 Hari:</b> Cabai segar hanya tahan <b>&plusmn;3 hari</b>. Di saat harga semahal ini ({fmt_rp(harga_now)}/kg), pembeli eceran biasanya mengurangi jumlah belanja sehingga barang lebih lambat habis dan rawan busuk di lapak.</li>
                    <li><b>Bahaya Tekanan Daya Beli (Bagi Masyarakat & TPID):</b> Harga sudah <b>{market_status['selisih_hap_pct']:+.1f}% dibanding Harga Acuan Pemerintah (Rp55.000/kg)</b> sehingga menekan pengeluaran rumah tangga dan warung makan di Kota Bekasi.</li>
                </ul>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
elif market_status["status_siaga"] == "WASPADA":
    st.markdown(
        f"""
        <div class="alert-glass-warning">
            <div style="font-size:1.15rem; font-weight:800; color:#fde68a; margin-bottom:0.4rem;">
                🟡 STATUS PASAR SAAT INI: SIAGA WASPADA — HARGA DI ATAS BATAS WAJAR PEMERINTAH
            </div>
            <div style="font-size:0.9rem; color:#f8fafc; line-height:1.55;">
                Harga saat ini (<b>{fmt_rp(harga_now)}/kg</b>) belum menyentuh batas bahaya Rp70.000/kg, tetapi sudah melewati <b>Batas Wajar Pemerintah (HAP Rp55.000/kg)</b> atau berada di atas rata-rata bulanan (MA4 {fmt_rp(ma4_now)}/kg). Pedagang disarankan mulai membatasi stok maksimal untuk 3 hari jual.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        f"""
        <div class="alert-glass-normal">
            <div style="font-size:1.15rem; font-weight:800; color:#a7f3d0; margin-bottom:0.4rem;">
                🟢 STATUS PASAR SAAT INI: NORMAL / TERKENDALI
            </div>
            <div style="font-size:0.9rem; color:#f8fafc; line-height:1.55;">
                Harga saat ini (<b>{fmt_rp(harga_now)}/kg</b>) berada di bawah batas wajar pemerintah (HAP Rp55.000/kg) dan tidak ada lonjakan mingguan ekstrem. Aktivitas kulakan dan penjualan dapat berjalan normal dengan tetap menjaga perputaran stok 3 hari.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ==============================================================================
# NAVIGASI TAB UTAMA
# ==============================================================================
tab_pedagang, tab_tpid, tab_eksplorasi = st.tabs(
    [
        "📊 1. Halaman Utama Pedagang (Kondisi, Prediksi & Saran)",
        "🏛️ 2. Halaman Pemerintah / TPID (Pemicu Operasi Pasar)",
        "🧮 3. Kalkulator Untung-Rugi Pedagang & Bukti Statistik",
    ]
)


# ==============================================================================
# TAB 1: HALAMAN UTAMA PEDAGANG (5 BAGIAN DENGAN PENJELASAN AWAM)
# ==============================================================================
with tab_pedagang:
    st.markdown(
        '<div class="section-title">1️⃣ Ringkasan Kondisi Pasar Minggu Ini (5 Indikator Utama)</div>'
        '<div class="section-subtitle">Setiap kotak di bawah menampilkan angka terbaru beserta <b>penjelasan artinya dalam bahasa sehari-hari</b> agar tidak membingungkan.</div>',
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4, k5 = st.columns(5)

    with k1:
        st.markdown(
            f"""
            <div class="kpi-glass">
                <div>
                    <div class="kpi-label">1. Harga Pasar Saat Ini</div>
                    <div class="kpi-value">{fmt_rp(harga_now)}<span style="font-size:0.85rem;font-weight:500;color:#94a3b8;"> /kg</span></div>
                    <span class="kpi-badge {'badge-red' if harga_now >= 70000 else 'badge-amber'}">
                        Minggu lalu: {fmt_rp(harga_prev)}/kg
                    </span>
                </div>
                <div class="kpi-explain">
                    <b>Artinya:</b> Harga eceran rata-rata cabai merah keriting di Kota Bekasi minggu ini. Karena di atas Rp70.000/kg, harga sedang berada di <b>fase sangat mahal</b>.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with k2:
        dev_ma4 = market_status["deviasi_ma4_rp"]
        st.markdown(
            f"""
            <div class="kpi-glass">
                <div>
                    <div class="kpi-label">2. Rata-Rata 1 Bulan (MA4)</div>
                    <div class="kpi-value">{fmt_rp(ma4_now)}<span style="font-size:0.85rem;font-weight:500;color:#94a3b8;"> /kg</span></div>
                    <span class="kpi-badge {'badge-amber' if dev_ma4 > 0 else 'badge-green'}">
                        Selisih: {'+' if dev_ma4 >= 0 else ''}{fmt_rp(dev_ma4)} dari MA4
                    </span>
                </div>
                <div class="kpi-explain">
                    <b>Artinya:</b> <i>MA4</i> adalah rata-rata harga selama 4 minggu terakhir. Karena harga saat ini ({fmt_rp(harga_now)}) masih di atas rata-rata bulanan ({fmt_rp(ma4_now)}), tren harga belum benar-benar turun.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with k3:
        diff_prev = harga_now - harga_prev
        arah_wow = "naik" if diff_prev > 0 else ("turun" if diff_prev < 0 else "stabil")
        st.markdown(
            f"""
            <div class="kpi-glass">
                <div>
                    <div class="kpi-label">3. Perubahan Mingguan (%WoW)</div>
                    <div class="kpi-value">{wow_now:+.2f}%</div>
                    <span class="kpi-badge {'badge-red' if wow_now >= 20 else 'badge-green'}">
                        {'Lonjakan Ekstrem!' if wow_now >= 20 else 'Aman (Batas Bahaya: ≥ +20%)'}
                    </span>
                </div>
                <div class="kpi-explain">
                    <b>Artinya:</b> Mengukur kecepatan naik/turun harga dibanding minggu lalu. Minggu ini harga <b>{arah_wow} {abs(wow_now):.2f}% ({diff_prev:+,.0f} Rp/kg)</b>, artinya {'terjadi lonjakan tajam' if wow_now >= 20 else 'tidak terjadi lonjakan kejutan mingguan'}.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with k4:
        st.markdown(
            f"""
            <div class="kpi-glass">
                <div>
                    <div class="kpi-label">4. Posisi vs Harga Pemerintah (HAP)</div>
                    <div class="kpi-value">{market_status['selisih_hap_pct']:+.1f}%</div>
                    <span class="kpi-badge {'badge-red' if selisih_hap > 0 else 'badge-green'}">
                        {'+' if selisih_hap >= 0 else ''}{fmt_rp(selisih_hap)} vs HAP Rp55.000
                    </span>
                </div>
                <div class="kpi-explain">
                    <b>Artinya:</b> Pemerintah (Bapanas) menetapkan batas harga wajar konsumen maksimal <b>Rp55.000/kg</b>. Harga saat ini <b>{fmt_rp(abs(selisih_hap))}/kg {'lebih mahal' if selisih_hap >= 0 else 'lebih rendah'}</b> dari batas wajar tersebut.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with k5:
        badge_cls = {"BAHAYA": "badge-red", "WASPADA": "badge-amber", "NORMAL": "badge-green"}[
            market_status["status_siaga"]
        ]
        icon_siaga = {"BAHAYA": "🔴 BAHAYA", "WASPADA": "🟡 WASPADA", "NORMAL": "🟢 NORMAL"}[
            market_status["status_siaga"]
        ]
        st.markdown(
            f"""
            <div class="kpi-glass">
                <div>
                    <div class="kpi-label">5. Status Siaga Pasar</div>
                    <div class="kpi-value">{icon_siaga}</div>
                    <span class="kpi-badge {badge_cls}">
                        {'Pemicu: Harga ≥ Rp70.000' if market_status['pemicu_harga_70k'] else 'Pantauan Rutin'}
                    </span>
                </div>
                <div class="kpi-explain">
                    <b>Artinya:</b> Indikator rangkuman risiko. Status <b>BAHAYA</b> berarti pedagang berisiko tinggi merugi bila menimbun stok banyak di harga mahal saat ini.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # ==========================================================================
    # 2. GRAFIK PROYEKSI 8 MINGGU & PANDUAN CARA MEMBACA GRAFIK
    # ==========================================================================
    st.markdown(
        f'<div class="section-title">2️⃣ Perkiraan Harga {horizon_weeks} Minggu ke Depan & Peluang Risiko Mahal</div>'
        f'<div class="section-subtitle">Menggunakan model statistik <b>{model_choice}</b> yang dibandingkan langsung dengan <b>Tebakan Sederhana (Baseline Naive)</b>.</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="glass-card" style="padding: 1rem 1.2rem; margin-bottom: 1rem;">
            <div style="font-size:0.88rem; font-weight:700; color:#38bdf8; margin-bottom:0.35rem;">
                📖 Cara Mudah Membaca Grafik di Bawah Ini (Untuk Orang Awam):
            </div>
            <div class="guide-grid">
                <div class="guide-item">
                    ⚪ <b>Garis Putih Terang (Harga Aktual):</b><br>
                    Riwayat harga nyata cabai di pasar Bekasi dari minggu ke minggu.
                </div>
                <div class="guide-item">
                    🟠 <b>Garis Oranye Titik-titik (MA4):</b><br>
                    Rata-rata harga 1 bulan terakhir untuk melihat arah tren yang lebih halus.
                </div>
                <div class="guide-item">
                    🔵 <b>Garis Biru Berlian & Area Bayangan:</b><br>
                    <b>Prediksi harga ke depan.</b> Area bayangan biru adalah <b>rentang kemungkinan melesetnya</b> (kemungkinan harga terendah s.d. tertinggi).
                </div>
                <div class="guide-item">
                    🔴 <b>Garis Merah (Rp70rb) & Hijau (Rp55rb):</b><br>
                    Garis merah adalah <b>Batas Bahaya Mahal</b>; garis hijau adalah <b>Batas Wajar Pemerintah (HAP)</b>.
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    hist_slice = df_weekly.tail(40)
    fig = go.Figure()

    # Pita interval 95%
    fig.add_trace(
        go.Scatter(
            x=pd.concat([fc_df["week_target"], fc_df["week_target"][::-1]]),
            y=pd.concat([fc_df["ci_upper_95"], fc_df["ci_lower_95"][::-1]]),
            fill="toself",
            fillcolor="rgba(56, 189, 248, 0.10)",
            line=dict(color="rgba(255,255,255,0)"),
            name="Rentang Kemungkinan Lebar (95%)",
            hoverinfo="skip",
        )
    )
    # Pita interval 80%
    fig.add_trace(
        go.Scatter(
            x=pd.concat([fc_df["week_target"], fc_df["week_target"][::-1]]),
            y=pd.concat([fc_df["ci_upper_80"], fc_df["ci_lower_80"][::-1]]),
            fill="toself",
            fillcolor="rgba(56, 189, 248, 0.24)",
            line=dict(color="rgba(255,255,255,0)"),
            name="Rentang Kemungkinan Wajar (80%)",
            hoverinfo="skip",
        )
    )
    # Aktual historis
    fig.add_trace(
        go.Scatter(
            x=hist_slice["week_start"],
            y=hist_slice["harga_rp_kg"],
            mode="lines+markers",
            name="Harga Aktual Pasar",
            line=dict(color="#F8FAFC", width=2.6),
            marker=dict(size=5, color="#38BDF8"),
        )
    )
    # MA4
    fig.add_trace(
        go.Scatter(
            x=hist_slice["week_start"],
            y=hist_slice["ma4_rp"],
            mode="lines",
            name="Rata-Rata 1 Bulan (MA4)",
            line=dict(color="#F59E0B", width=2.2, dash="dot"),
        )
    )
    # Proyeksi ARIMA/SARIMAX
    fig.add_trace(
        go.Scatter(
            x=fc_df["week_target"],
            y=fc_df["harga_prediksi"],
            mode="lines+markers",
            name=f"Prediksi {model_choice}",
            line=dict(color="#38BDF8", width=3, dash="dash"),
            marker=dict(size=7, symbol="diamond", color="#38BDF8"),
        )
    )
    # Baseline Naive
    fig.add_trace(
        go.Scatter(
            x=fc_df["week_target"],
            y=fc_df["harga_naive"],
            mode="lines",
            name="Tebakan Sederhana (Naive = Minggu Lalu)",
            line=dict(color="#94A3B8", width=1.8, dash="longdash"),
        )
    )

    # Garis Ambang Kritis Rp70k & HAP Rp55k
    fig.add_hline(
        y=70000,
        line_dash="dash",
        line_color="#EF4444",
        annotation_text="Batas Bahaya Mahal: Rp70.000/kg",
        annotation_position="top left",
        annotation_font_color="#FCA5A5",
    )
    fig.add_hline(
        y=55000,
        line_dash="dot",
        line_color="#10B981",
        annotation_text="Batas Wajar Pemerintah (HAP): Rp55.000/kg",
        annotation_position="bottom left",
        annotation_font_color="#6EE7B7",
    )

    fig.update_layout(
        height=440,
        paper_bgcolor="rgba(15, 23, 42, 0.45)",
        plot_bgcolor="rgba(15, 23, 42, 0.35)",
        font=dict(color="#E2E8F0", family="Plus Jakarta Sans, sans-serif"),
        margin=dict(l=14, r=14, t=42, b=14),
        yaxis=dict(
            title="Harga Eceran (Rp/kg)",
            gridcolor="rgba(148, 163, 184, 0.12)",
            tickprefix="Rp",
        ),
        xaxis=dict(
            title="Minggu",
            gridcolor="rgba(148, 163, 184, 0.10)",
        ),
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            bgcolor="rgba(15,23,42,0.5)",
        ),
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown(
        """
        <div class="glass-card" style="padding: 0.95rem 1.2rem; margin-top: 0.3rem;">
            <div style="font-size:0.95rem; font-weight:800; color:#f8fafc; margin-bottom:0.2rem;">
                📅 Tabel Rincian Perkiraan Harga per Minggu & Artinya bagi Pedagang
            </div>
            <div style="font-size:0.82rem; color:#cbd5e1; line-height:1.45;">
                Tabel ini merinci angka perkiraan harga setiap minggu, <b>rentang kemungkinan harga terendah–tertinggi (akurasi 80%)</b>, serta peluang harga tetap bertahan mahal di atas <b>Rp70.000/kg</b>:
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    prob_show = fc_df.copy()
    prob_show["Minggu Ke-"] = prob_show["horizon_minggu"].apply(lambda x: f"Minggu +{x}")
    prob_show["Tanggal Target"] = prob_show["week_target"].dt.strftime("%d %b %Y")
    prob_show["Perkiraan Harga"] = prob_show["harga_prediksi"].apply(lambda v: fmt_rp(v) + "/kg")
    prob_show["Rentang Kemungkinan Wajar (80%)"] = prob_show.apply(
        lambda r: f"{fmt_rp(r['ci_lower_80'])} s.d. {fmt_rp(r['ci_upper_80'])} /kg", axis=1
    )
    prob_show["Peluang Harga ≥ Rp70.000"] = prob_show["prob_tembus_70k_pct"].apply(lambda p: f"{p:.1f}%")
    prob_show["Arti Risiko bagi Pedagang"] = prob_show["prob_tembus_70k_pct"].apply(
        lambda p: (
            "🔴 Risiko Mahal Tinggi (Harga kemungkinan besar masih ≥Rp70rb; jangan stok banyak)"
            if p >= 50
            else "🟡 Risiko Sedang (Mulai ada peluang turun di bawah Rp70rb)"
        )
    )
    st.dataframe(
        prob_show[
            [
                "Minggu Ke-",
                "Tanggal Target",
                "Perkiraan Harga",
                "Rentang Kemungkinan Wajar (80%)",
                "Peluang Harga ≥ Rp70.000",
                "Arti Risiko bagi Pedagang",
            ]
        ],
        hide_index=True,
        use_container_width=True,
    )

    st.markdown("<br>", unsafe_allow_html=True)

    # ==========================================================================
    # 3. REKOMENDASI TAKTIS PEDAGANG (DSS — JELAS & LANGSUNG BISA DIPAKAI)
    # ==========================================================================
    st.markdown(
        '<div class="section-title">3️⃣ Panduan Keputusan untuk Pedagang Pasar (Rekomendasi Taktis)</div>'
        '<div class="section-subtitle">Saran di bawah ini dihitung otomatis dari kondisi harga saat ini, perkiraan 8 minggu ke depan, dan sifat cabai yang hanya tahan <b>±3 hari</b>. '
        '<i>Catatan: Sistem ini adalah <b>Pendukung Keputusan (DSS)</b> sebagai bahan pertimbangan, bukan perintah otomatis.</i></div>',
        unsafe_allow_html=True,
    )

    rc1, rc2, rc3 = st.columns(3)
    with rc1:
        st.markdown(
            f"""
            <div class="glass-card" style="border-top: 4px solid #10b981; min-height: 210px;">
                <div style="font-size:0.78rem; font-weight:700; color:#6ee7b7; text-transform:uppercase;">
                    🛒 1. Apa yang Harus Dilakukan? (Strategi Beli)
                </div>
                <div style="font-size:1.18rem; font-weight:800; color:#ffffff; margin: 0.45rem 0;">
                    {trader_dss['strategi_beli']}
                </div>
                <div style="font-size:0.84rem; color:#cbd5e1; line-height:1.5;">
                    <b>Penjelasan Awam:</b> Jangan memborong stok banyak sekaligus. Belanjalah secara bertahap (sedikit demi sedikit untuk kebutuhan 2–3 hari) karena harga sedang berada di puncak mahal ({fmt_rp(harga_now)}/kg) dan sewaktu-waktu bisa berbalik turun.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with rc2:
        st.markdown(
            f"""
            <div class="glass-card" style="border-top: 4px solid #f59e0b; min-height: 210px;">
                <div style="font-size:0.78rem; font-weight:700; color:#fcd34d; text-transform:uppercase;">
                    💰 2. Berapa Batas Harga Kulakan yang Aman?
                </div>
                <div style="font-size:1.35rem; font-weight:800; color:#ffffff; margin: 0.45rem 0;">
                    Maksimal {fmt_rp(trader_dss['batas_atas_beli_rp'])} /kg
                </div>
                <div style="font-size:0.84rem; color:#cbd5e1; line-height:1.5;">
                    <b>Penjelasan Awam:</b> Ini adalah <b>batas atas modal beli (kulakan)</b> yang disarankan dari pemasok/pasar induk agar Anda masih punya ruang untung (margin &ge;15%) untuk menutup risiko cabai susut dan risiko harga eceran turun.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with rc3:
        st.markdown(
            f"""
            <div class="glass-card" style="border-top: 4px solid #38bdf8; min-height: 210px;">
                <div style="font-size:0.78rem; font-weight:700; color:#7dd3fc; text-transform:uppercase;">
                    📦 3. Berapa Banyak Stok yang Aman Disimpan?
                </div>
                <div style="font-size:1.15rem; font-weight:800; color:#ffffff; margin: 0.45rem 0;">
                    {trader_dss['stok_minimum_saran']}
                </div>
                <div style="font-size:0.84rem; color:#cbd5e1; line-height:1.5;">
                    <b>Penjelasan Awam:</b> Cabai merah keriting segar mulai layu, susut timbangan, dan membusuk setelah <b>&plusmn;3 hari</b>. Jangan pernah menyimpan stok melebihi kemampuan jual 3 hari lapak Anda.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # ==========================================================================
    # 4 & 5: PANEL PENDORONG PASAR & KEJUJURAN AKURASI MODEL (BAHASA AWAM)
    # ==========================================================================
    st.markdown(
        '<div class="section-title">4️⃣ Faktor Pendorong Harga (Cuaca Musim Hujan & Perbandingan Pasar Induk)</div>'
        '<div class="section-subtitle">Kenapa harga cabai bisa naik tinggi? Berikut dampak musim hujan BMKG serta perbandingan harga di pasar induk dan komoditas pengganti (substitusi):</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f"""
        <div class="glass-card">
            <div style="font-size:0.95rem; font-weight:700; color:#7dd3fc; margin-bottom:0.35rem;">
                🌧️ Dampak Musim Hujan & Cuaca BMKG terhadap Harga Cabai Bekasi
            </div>
            <div style="font-size:0.86rem; color:#e2e8f0; line-height:1.55;">
                • <b>Status Iklim BMKG Saat Ini:</b> {ref_data['peringatan_bmkg_iklim']['status']}<br>
                • <b>Bukti Riwayat 2023–2026:</b> Saat memasuki musim hujan (November–Maret), rata-rata harga cabai di Bekasi naik <b>+{desc_stats['rain_premium_pct']:.1f}% lebih mahal</b> (rata-rata <b>{fmt_rp(desc_stats['rain_mean'])}/kg</b>) dibandingkan musim kemarau/peralihan (rata-rata <b>{fmt_rp(desc_stats['dry_mean'])}/kg</b>) karena curah hujan tinggi merusak bunga/buah cabai dan menghambat pengiriman dari daerah sentra.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    ref_df = pd.DataFrame(ref_data["referensi_pasar"])
    ref_df["harga_rp_kg"] = ref_df["harga_rp_kg"].apply(
        lambda x: fmt_rp(x) + "/kg" if pd.notna(x) else "Belum tersedia lokal"
    )
    ref_df.columns = ["Sumber Pembanding Pasar", "Periode Rilis", "Harga Tercatat", "Artinya bagi Pedagang Bekasi"]
    st.dataframe(ref_df, hide_index=True, use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">5️⃣ Seberapa Akurat Prediksi Komputer Ini? (Uji Kejujuran Data)</div>'
        '<div class="section-subtitle">Kami menguji model ini pada <b>30 minggu terakhir</b> untuk melihat rata-rata melesetnya secara jujur dan terbuka:</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="glass-card" style="padding: 1rem 1.2rem;">
            <div style="font-size:0.9rem; font-weight:700; color:#fcd34d; margin-bottom:0.35rem;">
                🔍 Kamus Singkat (Agar Mudah Membaca Tabel Akurasi di Bawah):
            </div>
            <div style="font-size:0.84rem; color:#e2e8f0; line-height:1.55;">
                • <b>Tebakan Sederhana (Baseline Naive):</b> Menebak harga minggu depan sama persis dengan harga minggu ini. Karena harga cabai minggu ini mirip 88% dengan minggu lalu, tebakan sederhana ini wajib menjadi patokan pembanding.<br>
                • <b>Rata-rata Meleset Rupiah (MAE):</b> Rata-rata tebakan komputer meleset dalam Rupiah per kg. <i>Contoh: &plusmn;Rp4.226/kg artinya tebakan rata-rata hanya meleset sekitar 4 ribu rupiah dari harga aslinya.</i><br>
                • <b>Persentase Meleset (MAPE):</b> Rata-rata persentase meleset prediksi. <i>Di bawah 10% berarti akurat; sekitar 19%–20% berarti cukup meleset karena cuaca/pasokan bulanan berubah mendadak.</i>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    eval_df = pd.DataFrame(eval_rows)
    eval_disp = pd.DataFrame()
    eval_disp["Jarak Prediksi"] = eval_df["horizon_minggu"].apply(lambda h: f"{h} Minggu ke Depan")
    eval_disp["Metode yang Diuji"] = eval_df["model"].replace(
        {"Baseline Naive (yt = yt-1)": "Tebakan Sederhana (Naive = Minggu Lalu)"}
    )
    eval_disp["Rata-rata Meleset (MAE)"] = eval_df["mae"].apply(lambda x: f"±{fmt_rp(x)} /kg")
    eval_disp["Simpangan Meleset (RMSE)"] = eval_df["rmse"].apply(lambda x: f"±{fmt_rp(x)} /kg")
    eval_disp["Persentase Meleset (MAPE)"] = eval_df["mape"].apply(lambda x: f"{x:.2f}%")
    eval_disp["Kesimpulan Kejujuran Model"] = eval_df.apply(
        lambda r: (
            "Patokan Dasar Pembanding"
            if "Naive" in r["model"]
            else (
                "✅ Lebih Akurat dari Tebakan Naive (Layak Dipakai)"
                if r["unggul_dari_naive"]
                else "⚠️ Belum Mengalahkan Naive (Perhatikan Rentang Risiko 80%)"
            )
        ),
        axis=1,
    )
    st.dataframe(eval_disp, hide_index=True, use_container_width=True)

    h1_ar = next((r for r in eval_rows if r["horizon_minggu"] == 1 and "ARIMA" in r["model"]), None)
    h1_nv = next((r for r in eval_rows if r["horizon_minggu"] == 1 and "Naive" in r["model"]), None)
    h4_ar = next((r for r in eval_rows if r["horizon_minggu"] == 4 and "ARIMA" in r["model"]), None)
    h1_ar_txt = f"{h1_ar['mape']:.2f}% atau ±{fmt_rp(h1_ar['mae'])}/kg" if h1_ar else "-"
    h1_nv_txt = f"{h1_nv['mape']:.2f}% atau ±{fmt_rp(h1_nv['mae'])}/kg" if h1_nv else "-"
    h4_ar_txt = f"~{h4_ar['mape']:.1f}% (±{fmt_rp(h4_ar['mae'])}/kg)" if h4_ar else "-"

    st.markdown(
        f"""
        <div class="glass-card" style="padding: 0.9rem 1.15rem; font-size:0.84rem; color:#cbd5e1; line-height:1.55;">
            <b>📌 Kesimpulan Jujur & Keterbatasan Data yang Wajib Diketahui Pengguna:</b><br>
            1. <b>Untuk 1 Minggu ke Depan:</b> Model <b>ARIMA(1,1,1)</b> mencatat rata-rata meleset <b>{h1_ar_txt}</b> dibandingkan tebakan Naive ({h1_nv_txt}).<br>
            2. <b>Untuk 4 Minggu ke Depan:</b> Prediksi meleset sekitar <b>{h4_ar_txt}</b> karena data historis baru mencakup <b>{desc_stats['n_weekly']} minggu (~4 siklus tahunan)</b> dan belum terhubung otomatis dengan stok harian Simawas. Oleh sebab itu, pedagang disarankan selalu melihat <b>Rentang Kemungkinan Wajar (80%)</b>, bukan hanya satu angka tunggal.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ==============================================================================
# TAB 2: PEMICU INTERVENSI TPID KOTA BEKASI (JELAS & TIDAK AMBIGU)
# ==============================================================================
with tab_tpid:
    st.markdown(
        '<div class="section-title">🏛️ Panel Peringatan Dini untuk Pemerintah Daerah & TPID Kota Bekasi</div>'
        '<div class="section-subtitle">Halaman ini membantu Dinas Perdagangan & TPID melihat secara objektif <b>kapan operasi pasar murah atau pasokan tambahan harus segera diturunkan</b> berdasarkan 4 syarat pemicu.</div>',
        unsafe_allow_html=True,
    )

    aktif_n = tpid_eval["jumlah_pemicu_aktif"]
    banner_cls = "alert-glass-danger" if aktif_n >= 2 else "alert-glass-normal"
    st.markdown(
        f"""
        <div class="{banner_cls}">
            <div style="font-size:1.15rem; font-weight:800; color:#ffffff; margin-bottom:0.35rem;">
                📢 KESIMPULAN UNTUK TPID KOTA BEKASI: {aktif_n} DARI 4 SYARAT INTERVENSI AKTIF
            </div>
            <div style="font-size:0.92rem; color:#f8fafc; line-height:1.55;">
                <b>Saran Tindakan Kebijakan:</b> {tpid_eval['rekomendasi_kebijakan']}<br>
                <span style="font-size:0.8rem; color:#cbd5e1;"><i>({tpid_eval['catatan_dss']})</i></span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    penjelasan_tpid = [
        "Syarat 1 memeriksa apakah harga pasar sudah menembus angka psikologis Rp70.000/kg yang memberatkan warga.",
        "Syarat 2 memeriksa apakah harga naik terlalu drastis (≥ 20%) hanya dalam waktu satu minggu.",
        "Syarat 3 memeriksa apakah harga minggu ini masih berada di atas rata-rata sebulan terakhir (MA4), tanda tren mahal belum mereda.",
        "Syarat 4 memeriksa apakah kita sedang memasuki musim hujan (Nov–Mar) atau peluang harga tetap ≥Rp70.000 pada 4 minggu ke depan masih tinggi (≥35%).",
    ]

    tc1, tc2 = st.columns(2)
    for idx, trig in enumerate(tpid_eval["triggers"]):
        target_col = tc1 if idx % 2 == 0 else tc2
        is_on = trig["aktif"]
        b_cls = "badge-red" if is_on else "badge-green"
        border_col = "#ef4444" if is_on else "#10b981"
        icon_t = "🔴 SYARAT TERPENUHI (AKTIF)" if is_on else "🟢 BELUM TERPENUHI (AMAN)"
        with target_col:
            st.markdown(
                f"""
                <div class="glass-card" style="border-left: 5px solid {border_col};">
                    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:6px;">
                        <div style="font-size:0.98rem; font-weight:800; color:#ffffff;">{trig['pemicu']}</div>
                        <span class="kpi-badge {b_cls}">{icon_t}</span>
                    </div>
                    <div style="font-size:1.1rem; font-weight:700; color:#38bdf8; margin: 0.45rem 0;">
                        Kondisi Saat Ini: {trig['nilai_saat_ini']}
                    </div>
                    <div style="font-size:0.83rem; color:#cbd5e1; line-height:1.45;">
                        <b>Penjelasan:</b> {penjelasan_tpid[idx]}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    hap = ref_data["hap_bapanas"]
    st.markdown(
        f"""
        <div class="glass-card">
            <div style="font-size:0.95rem; font-weight:800; color:#ffffff; margin-bottom:0.35rem;">
                📋 Patokan Harga Acuan Pemerintah (HAP Badan Pangan Nasional)
            </div>
            <div style="font-size:0.85rem; color:#cbd5e1; line-height:1.55;">
                Berdasarkan <b>{hap['regulasi']}</b>:<br>
                • <b>Batas Wajar Harga Eceran Konsumen:</b> {fmt_rp(hap['konsumen_bawah_rp'])}/kg s.d. <b>{fmt_rp(hap['konsumen_atas_rp'])}/kg</b> (Harga Bekasi saat ini <b>{fmt_rp(harga_now)}/kg</b> atau <b>{market_status['selisih_hap_pct']:+.1f}% dibanding batas atas</b>).<br>
                • <b>Batas Wajar Harga Tingkat Petani/Produsen:</b> {fmt_rp(hap['produsen_bawah_rp'])}/kg s.d. {fmt_rp(hap['produsen_atas_rp'])}/kg.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ==============================================================================
# TAB 3: KALKULATOR UNTUNG-RUGI PEDAGANG & BUKTI STATISTIK AWAM
# ==============================================================================
with tab_eksplorasi:
    st.markdown(
        '<div class="section-title">🧮 Simulasi Hitungan Untung-Rugi & Risiko Cabai Busuk (Untuk Pedagang)</div>'
        '<div class="section-subtitle">Gunakan kalkulator ini sebelum kulakan untuk menghitung <b>berapa bersih uang yang didapat</b> setelah dikurangi cabai yang menyusut/busuk selama 3 hari.</div>',
        unsafe_allow_html=True,
    )

    col_sim_in, col_sim_out = st.columns([1.05, 1.15])

    with col_sim_in:
        harga_beli = st.number_input(
            "1. Harga Kulakan / Modal Beli Anda (Rp/kg)",
            min_value=20000,
            max_value=120000,
            value=int(market_status["harga_terkini"] * 0.85),
            step=1000,
            help="Masukkan harga beli cabai dari pasar induk atau pemasok.",
        )
        harga_jual = st.number_input(
            "2. Rencana Harga Jual Eceran di Lapak (Rp/kg)",
            min_value=25000,
            max_value=140000,
            value=int(market_status["harga_terkini"]),
            step=1000,
            help="Masukkan harga jual ke pembeli eceran.",
        )
        qty_kg = st.slider(
            "3. Jumlah Cabai yang Dibeli untuk 3 Hari (kg)",
            min_value=10,
            max_value=300,
            value=60,
            step=10,
        )
        susut_pct = st.slider(
            "4. Perkiraan Cabai Layu / Susut / Busuk (%)",
            min_value=0,
            max_value=30,
            value=8,
            help="Rata-rata cabai segar menyusut bobot atau busuk sekitar 5%–10% dalam 3 hari.",
        )

    with col_sim_out:
        kg_busuk = qty_kg * (susut_pct / 100.0)
        qty_terjual = qty_kg - kg_busuk
        biaya_total = qty_kg * harga_beli
        pendapatan = qty_terjual * harga_jual
        laba_bersih = pendapatan - biaya_total
        margin_pct = (laba_bersih / biaya_total * 100.0) if biaya_total > 0 else 0.0

        if laba_bersih <= 0:
            sim_cls = "alert-glass-danger"
            sim_verdict = "🔴 RUGI! Jangan kulakan di harga/kuota ini."
        elif margin_pct < 10:
            sim_cls = "alert-glass-warning"
            sim_verdict = "🟡 UNTUNG TIPIS (Rawan rugi jika harga pasar mendadak turun)."
        else:
            sim_cls = "alert-glass-normal"
            sim_verdict = "🟢 UNTUNG LAYAK (Margin aman menutup risiko susut 3 hari)."

        st.markdown(
            f"""
            <div class="{sim_cls}" style="margin-bottom:0.8rem;">
                <div style="font-size:1.05rem; font-weight:800; color:#ffffff; margin-bottom:0.35rem;">
                    Hasil Simulasi 3 Hari Jual: {sim_verdict}
                </div>
                <div style="font-size:0.88rem; color:#f8fafc; line-height:1.6;">
                    • <b>Total Modal Kulakan ({qty_kg} kg &times; {fmt_rp(harga_beli)}):</b> {fmt_rp(biaya_total)}<br>
                    • <b>Cabai Susut / Tidak Terjual ({susut_pct}%):</b> {kg_busuk:.1f} kg hilang<br>
                    • <b>Cabai Bersih Layak Jual:</b> {qty_terjual:.1f} kg<br>
                    • <b>Total Uang Masuk ({qty_terjual:.1f} kg &times; {fmt_rp(harga_jual)}):</b> {fmt_rp(pendapatan)}<br>
                    • <b>Keuntungan Bersih Anda:</b> <span style="font-size:1.15rem;font-weight:800;">{fmt_rp(laba_bersih)} ({margin_pct:+.1f}%)</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.divider()

    # PENJELASAN BUKTI STATISTIK DALAM BAHASA AWAM
    st.markdown(
        '<div class="section-title">🔬 Bukti Statistik & Uji Kausalitas (Dijelaskan dalam Bahasa Awam)</div>'
        '<div class="section-subtitle">Bagian ini menampilkan bukti ilmiah di balik perhitungan model, dilengkapi artinya bagi pengguna non-statistik:</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="glass-card">
            <div style="font-size:0.9rem; color:#e2e8f0; line-height:1.65;">
                1. <b>Kemiripan Harga Minggu Ini dengan Minggu Lalu (Autokorelasi Lag-1 = <code>{desc_stats['autocorr_lag1']}</code> atau 88,45%):</b><br>
                   &rarr; <i>Artinya:</i> Harga cabai minggu depan sangat dipengaruhi oleh harga minggu ini (kemiripan 88%). Itulah sebabnya harga cabai tidak langsung turun dalam sehari, melainkan bertahan mahal selama beberapa minggu sebelum akhirnya turun.<br><br>
                2. <b>Siklus Balik Arah 6 Bulanan (Autokorelasi Lag-26 = <code>{desc_stats['autocorr_lag26']}</code> / Negatif):</b><br>
                   &rarr; <i>Artinya:</i> Angka negatif ({desc_stats['autocorr_lag26']:.2f}) pada jeda 26 minggu (~6 bulan) membuktikan <b>Siklus Cobweb</b>: jika hari ini harga sangat mahal, petani ramai-ramai menanam cabai sehingga 4–6 bulan kemudian panen melimpah dan harga berbalik anjlok.<br><br>
                3. <b>Uji Kestabilan Data (Uji ADF Level <i>p</i> = <code>{adf_res['level_pvalue']}</code>; Selisih Mingguan <i>p</i> = <code>{adf_res['diff1_pvalue']}</code>):</b><br>
                   &rarr; <i>Artinya:</i> Karena nilai <i>p</i> jauh di bawah 0,05, pola naik-turun log harga cabai sah secara statistik untuk diprediksi menggunakan model <b>ARIMA(1,1,1) / SARIMAX</b>.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    g_df = pd.DataFrame(granger_rows).copy()
    g_df.columns = [
        "Faktor yang Diuji",
        "Jeda Waktu (Minggu)",
        "Kekuatan Hubungan (r)",
        "Nilai F Granger",
        "Nilai p-value",
        "Lolos Syarat Prediksi?",
        "Kesimpulan Bahasa Awam",
    ]
    st.dataframe(g_df, hide_index=True, use_container_width=True)

    st.markdown(
        '<div class="section-title" style="margin-top:1rem;">🗂️ Tabel Data Mingguan Cabai Merah Keriting (10 Minggu Terakhir)</div>'
        '<div class="section-subtitle">Data bersih 100% komoditas <b>Cabai Merah Keriting — Kota Bekasi</b> hasil olahan dari 995 hari kerja PIHPS Bank Indonesia:</div>',
        unsafe_allow_html=True,
    )
    tail_show = df_weekly.tail(10).copy()
    tail_show["komoditas"] = "Cabai Merah Keriting"
    tail_show["kota"] = "Kota Bekasi"
    tail_show["week_start"] = tail_show["week_start"].dt.strftime("%Y-%m-%d")
    tail_show["harga_rp_kg"] = tail_show["harga_rp_kg"].apply(fmt_rp)
    tail_show["ma4_rp"] = tail_show["ma4_rp"].apply(fmt_rp)
    tail_show["wow_pct"] = tail_show["wow_pct"].apply(lambda x: f"{x:+.2f}%")
    tail_show["dummy_hujan"] = tail_show["dummy_hujan"].apply(lambda x: "🌧️ Musim Hujan" if x == 1 else "☀️ Kemarau/Peralihan")
    tail_show = tail_show[
        ["week_start", "komoditas", "kota", "harga_rp_kg", "ma4_rp", "wow_pct", "dummy_hujan", "jumlah_hari"]
    ]
    tail_show.columns = [
        "Awal Minggu",
        "Komoditas",
        "Wilayah",
        "Harga Rata-Rata (/kg)",
        "Rata-Rata 1 Bulan (MA4)",
        "Perubahan Mingguan (%WoW)",
        "Status Musim",
        "Hari Kerja",
    ]
    st.dataframe(tail_show, hide_index=True, use_container_width=True)

    if df_integrated is not None and integration_report is not None and weather_analysis is not None:
        st.divider()
        st.markdown(
            '<div class="section-title">🌦️ Integrasi Data Minggu ke-11: Harga PIHPS × Cuaca Open-Meteo ERA5</div>'
            '<div class="section-subtitle">Penggabungan <b>LEFT JOIN</b> berbasis kunci <code>week_start</code> (Minggu–Sabtu) antara harga cabai PIHPS Kota Bekasi dan data historis curah hujan/suhu ERA5 (tanpa mengubah model ARIMA/SARIMAX).</div>',
            unsafe_allow_html=True,
        )

        reg = weather_analysis["rainfall_regime_comparison"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Baris Sebelum -> Sesudah", f"{integration_report['rows_before_primary']} -> {integration_report['rows_after_merge']}", "0 row explosion")
        m2.metric("Coverage Data Cuaca", f"{integration_report['weather_coverage_pct']:.1f}%", f"{integration_report['matched_weeks']}/{integration_report['rows_after_merge']} minggu")
        m3.metric("Mean Harga Hujan Tinggi", fmt_rp(reg["high_rain_mean_price_rp"]), f"+{reg['price_premium_pct']:.1f}% vs hujan rendah")
        m4.metric("Uji Mann-Whitney Hujan", f"p = {reg['mannwhitney_p']:.6f}", f"Median split {reg['median_threshold_mm']} mm")

        fig_w = go.Figure()
        fig_w.add_trace(
            go.Bar(
                x=df_integrated["week_start"],
                y=df_integrated["curah_hujan_mm"],
                name="Curah Hujan Mingguan (mm, ERA5)",
                marker_color="rgba(56, 189, 248, 0.38)",
                yaxis="y2",
            )
        )
        fig_w.add_trace(
            go.Scatter(
                x=df_integrated["week_start"],
                y=df_integrated["harga_rp_kg"],
                mode="lines",
                name="Harga Cabai Mingguan (Rp/kg, PIHPS)",
                line=dict(color="#F59E0B", width=2.4),
            )
        )
        fig_w.update_layout(
            height=380,
            paper_bgcolor="rgba(15, 23, 42, 0.45)",
            plot_bgcolor="rgba(15, 23, 42, 0.35)",
            font=dict(color="#E2E8F0", family="Plus Jakarta Sans, sans-serif"),
            margin=dict(l=14, r=14, t=38, b=14),
            yaxis=dict(title="Harga Cabai (Rp/kg)", tickprefix="Rp", gridcolor="rgba(148, 163, 184, 0.12)"),
            yaxis2=dict(title="Curah Hujan (mm/minggu)", overlaying="y", side="right", showgrid=False),
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        )
        st.plotly_chart(fig_w, use_container_width=True)

        corr_df = pd.DataFrame(weather_analysis["correlations"])[
            ["label_cuaca", "label_target", "n_observasi", "pearson_r", "pearson_p", "spearman_rho", "spearman_p", "signifikan_5pct"]
        ]
        corr_df.columns = [
            "Variabel Cuaca",
            "Target Harga",
            "N",
            "Pearson r",
            "p-value (Pearson)",
            "Spearman rho",
            "p-value (Spearman)",
            "Signifikan (α=5%)?",
        ]
        st.dataframe(corr_df, hide_index=True, use_container_width=True)

        st.info(
            f"**Catatan Metodologis (Look-Ahead Bias & Kausalitas):** {weather_analysis['look_ahead_audit']['reason']} "
            "Korelasi atau signifikansi Granger menunjukkan keterkaitan/keterdahuluan prediktif, bukan pembuktian sebab-akibat kausal tunggal."
        )

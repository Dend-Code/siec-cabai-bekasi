"""Dashboard Utama SIEC (Streamlit + Plotly) untuk Pedagang & TPID Kota Bekasi."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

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

ROOT_DIR = Path(__file__).resolve().parent
RAW_CSV = ROOT_DIR / "data" / "raw" / "harga_cabai_merah_keriting_bekasi_2023_2026.csv"
REF_JSON = ROOT_DIR / "data" / "raw" / "referensi_pasar_dan_hap.json"

st.set_page_config(
    page_title="SIEC Kota Bekasi — Economic Intelligence Cabai",
    page_icon="🌶️",
    layout="wide",
    initial_sidebar_state="expanded",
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
    return df_daily, df_weekly, stats, adf, ref


@st.cache_data(show_spinner=False)
def run_modeling_cached(df_weekly: pd.DataFrame, model_choice: str, horizon: int, n_origins: int):
    exog_cols = [c for c in ["dummy_hujan", "stok_cabai_ton", "nino_34"] if c in df_weekly.columns]
    granger = run_granger_and_ccf(df_weekly, candidate_cols=exog_cols, max_lag=4)
    passed_exog = [g["variabel"] for g in granger if g["lolos_uji"]]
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


# --- SIDEBAR KONFIGURASI ---
with st.sidebar:
    st.markdown("### 🌶️ SIEC Kota Bekasi")
    st.caption("Sistem Informasi Economic Intelligence Cabai Merah Keriting")
    st.divider()

    model_choice = st.selectbox(
        "Model Proyeksi Aktif",
        ["ARIMA(1,1,1)", "SARIMAX(1,1,1) + Eksogen"],
        index=0,
        help="ARIMA/SARIMAX pada log harga mingguan ln(y_t), dibandingkan dengan Baseline Naive.",
    )
    horizon_weeks = st.slider("Horizon Proyeksi (Minggu)", min_value=4, max_value=8, value=8)
    n_test_origins = st.slider("Titik Uji Walk-Forward", min_value=20, max_value=40, value=30)

    st.divider()
    st.markdown("**Impor Data Eksogen Opsional (IQ2/IQ3)**")
    uploaded_exog = st.file_uploader(
        "Upload CSV (kolom: tanggal/week_start, stok_cabai_ton, nino_34)",
        type=["csv"],
    )
    exog_bytes = uploaded_exog.getvalue() if uploaded_exog is not None else None

    st.divider()
    st.info(
        "**Catatan Metodologi:** Rekomendasi bersifat **Decision Support System (DSS)**, "
        "bukan keputusan otomatis. Baseline Naive ($r = 0,88$) wajib ditampilkan sebagai pembanding."
    )


df_daily, df_weekly, desc_stats, adf_res, ref_data = load_core_data(exog_bytes)
granger_rows, eval_rows, fc_df = run_modeling_cached(
    df_weekly, model_choice, horizon_weeks, n_test_origins
)
market_status = evaluate_market_status(df_weekly)
trader_dss = generate_trader_recommendation(market_status, fc_df, eval_rows)
tpid_eval = evaluate_tpid_triggers(market_status, fc_df)


# --- HEADER ---
st.title("Dashboard Intelijen Ekonomi Cabai Merah Keriting — Kota Bekasi")
st.markdown(
    f"Periode Data PIHPS BI: **{desc_stats['date_min']} s.d. {desc_stats['date_max']}** "
    f"(`{desc_stats['n_daily']}` hari kerja / `{desc_stats['n_weekly']}` minggu) • "
    f"Status Siaga Saat Ini: **:{market_status['warna_siaga']}[{market_status['status_siaga']}]**"
)

tab_pedagang, tab_tpid, tab_eksplorasi = st.tabs(
    [
        "📊 Halaman Utama Pedagang & Proyeksi",
        "🏛️ Pemicu Intervensi TPID (Tab Kebijakan)",
        "🔬 Audit Data, Uji Granger & Simulasi Margin",
    ]
)


# ==============================================================================
# TAB 1: HALAMAN UTAMA PEDAGANG (5 PANEL BERURUTAN SESUAI RANCANGAN)
# ==============================================================================
with tab_pedagang:
    # 1. STATUS HARI INI (5 KPI)
    st.subheader("1. Status Pasar Minggu Berjalan")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric(
        "Harga Aktual (Rp/kg)",
        fmt_rp(market_status["harga_terkini"]),
        f"{market_status['wow_pct']:+.2f}% WoW",
        delta_color="inverse",
    )
    c2.metric(
        "MA 4 Minggu (Rp/kg)",
        fmt_rp(market_status["ma4_rp"]),
        f"Deviasi {fmt_rp(market_status['deviasi_ma4_rp'])}",
        delta_color="off",
    )
    c3.metric(
        "Perubahan Mingguan (%WoW)",
        f"{market_status['wow_pct']:+.2f}%",
        "Ambang Lonjakan: >= 20%",
        delta_color="off",
    )
    c4.metric(
        "Posisi vs HAP Atas (Rp55rb)",
        f"{market_status['selisih_hap_pct']:+.1f}%",
        fmt_rp(market_status["selisih_hap_rp"]),
        delta_color="inverse",
    )
    siaga_emoji = {"BAHAYA": "🔴 BAHAYA", "WASPADA": "🟡 WASPADA", "NORMAL": "🟢 NORMAL"}
    c5.metric(
        "Tingkat Siaga Pasar",
        siaga_emoji[market_status["status_siaga"]],
        "Musim Hujan" if market_status["musim_hujan"] else "Non-Musim Hujan",
        delta_color="off",
    )

    st.divider()

    # 2. GRAFIK PROYEKSI 8 MINGGU DENGAN PITA INTERVAL & PROBABILITAS > Rp70.000
    st.subheader(f"2. Proyeksi Harga {horizon_weeks} Minggu ke Depan ({model_choice} vs Baseline Naive)")

    col_chart, col_prob = st.columns([3, 1])
    with col_chart:
        hist_slice = df_weekly.tail(40)
        fig = go.Figure()

        # Pita interval 95%
        fig.add_trace(
            go.Scatter(
                x=pd.concat([fc_df["week_target"], fc_df["week_target"][::-1]]),
                y=pd.concat([fc_df["ci_upper_95"], fc_df["ci_lower_95"][::-1]]),
                fill="toself",
                fillcolor="rgba(37, 99, 235, 0.12)",
                line=dict(color="rgba(255,255,255,0)"),
                name="Interval Konfidensi 95%",
                hoverinfo="skip",
            )
        )
        # Pita interval 80%
        fig.add_trace(
            go.Scatter(
                x=pd.concat([fc_df["week_target"], fc_df["week_target"][::-1]]),
                y=pd.concat([fc_df["ci_upper_80"], fc_df["ci_lower_80"][::-1]]),
                fill="toself",
                fillcolor="rgba(37, 99, 235, 0.25)",
                line=dict(color="rgba(255,255,255,0)"),
                name="Interval Konfidensi 80%",
                hoverinfo="skip",
            )
        )
        # Aktual historis
        fig.add_trace(
            go.Scatter(
                x=hist_slice["week_start"],
                y=hist_slice["harga_rp_kg"],
                mode="lines+markers",
                name="Harga Aktual Mingguan",
                line=dict(color="#0F172A", width=2.5),
                marker=dict(size=5),
            )
        )
        # MA4
        fig.add_trace(
            go.Scatter(
                x=hist_slice["week_start"],
                y=hist_slice["ma4_rp"],
                mode="lines",
                name="MA4 (Tren Jangka Pendek)",
                line=dict(color="#D97706", width=2, dash="dot"),
            )
        )
        # Proyeksi ARIMA/SARIMAX
        fig.add_trace(
            go.Scatter(
                x=fc_df["week_target"],
                y=fc_df["harga_prediksi"],
                mode="lines+markers",
                name=f"Proyeksi {model_choice}",
                line=dict(color="#2563EB", width=3, dash="dash"),
                marker=dict(size=7, symbol="diamond"),
            )
        )
        # Baseline Naive
        fig.add_trace(
            go.Scatter(
                x=fc_df["week_target"],
                y=fc_df["harga_naive"],
                mode="lines",
                name="Baseline Naive (yt = yt-1)",
                line=dict(color="#64748B", width=1.8, dash="longdash"),
            )
        )

        # Garis Ambang Kritis Rp70k & HAP Rp55k
        fig.add_hline(
            y=70000,
            line_dash="dash",
            line_color="#DC2626",
            annotation_text="Ambang Bahaya: Rp70.000/kg",
            annotation_position="top left",
        )
        fig.add_hline(
            y=55000,
            line_dash="dot",
            line_color="#16A34A",
            annotation_text="HAP Atas Bapanas: Rp55.000/kg",
            annotation_position="bottom left",
        )

        fig.update_layout(
            height=430,
            margin=dict(l=10, r=10, t=30, b=10),
            yaxis_title="Harga Eceran (Rp/kg)",
            xaxis_title="Minggu (week_start)",
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_prob:
        st.markdown("**Probabilitas Menembus Rp70.000/kg**")
        prob_show = fc_df[["horizon_minggu", "harga_prediksi", "prob_tembus_70k_pct"]].copy()
        prob_show.columns = ["W+", "Prediksi (Rp)", "P(>=70rb) %"]
        prob_show["W+"] = prob_show["W+"].apply(lambda x: f"W+{x}")
        prob_show["Prediksi (Rp)"] = prob_show["Prediksi (Rp)"].apply(fmt_rp)
        prob_show["P(>=70rb) %"] = prob_show["P(>=70rb) %"].apply(lambda x: f"{x:.1f}%")
        st.dataframe(prob_show, hide_index=True, use_container_width=True, height=340)

    st.divider()

    # 3. REKOMENDASI PEDAGANG (DSS)
    st.subheader("3. Rekomendasi Taktis Pedagang (Decision Support System)")
    st.caption(f"ℹ️ {trader_dss['catatan_dss']}")
    r1, r2, r3 = st.columns(3)
    with r1:
        st.success(f"**Strategi Pembelian:**\n\n{trader_dss['strategi_beli']}")
    with r2:
        st.warning(f"**Plafon Batas Atas Beli Aman:**\n\n{fmt_rp(trader_dss['batas_atas_beli_rp'])}/kg")
    with r3:
        st.info(f"**Batas Kuota Stok Aman (Susut 3 Hari):**\n\n{trader_dss['stok_minimum_saran']}")

    st.markdown(f"**Alasan Berbasis Bukti:** {trader_dss['alasan']}")
    st.markdown(f"**Tingkat Keyakinan Model:** `{trader_dss['tingkat_keyakinan']}`")

    st.divider()

    # 4 & 5: PANEL PENDORONG & AKURASI MODEL
    col_drv, col_acc = st.columns(2)

    with col_drv:
        st.subheader("4. Panel Pendorong Pasar & Iklim")
        st.markdown(
            f"**Status Iklim BMKG:** {ref_data['peringatan_bmkg_iklim']['status']}  \n"
            f"Efek Historis Musim Hujan (Nov–Mar): **+{desc_stats['rain_premium_pct']:.1f}%** "
            f"(Rata-rata Hujan {fmt_rp(desc_stats['rain_mean'])} vs Kemarau {fmt_rp(desc_stats['dry_mean'])}, "
            f"Mann-Whitney *p* = `{desc_stats['rain_mannwhitney_p']:.5f}`)."
        )
        ref_df = pd.DataFrame(ref_data["referensi_pasar"])
        ref_df["harga_rp_kg"] = ref_df["harga_rp_kg"].apply(
            lambda x: fmt_rp(x) if pd.notna(x) else "n/a (belum tersedia)"
        )
        ref_df.columns = ["Sumber Pasar / Indikator", "Periode", "Harga", "Catatan"]
        st.dataframe(ref_df, hide_index=True, use_container_width=True)

    with col_acc:
        st.subheader("5. Audit Akurasi Model & Keterbatasan Data")
        eval_df = pd.DataFrame(eval_rows)
        eval_disp = eval_df[["horizon_minggu", "model", "mae", "rmse", "mape", "unggul_dari_naive"]].copy()
        eval_disp.columns = ["Horizon (W)", "Model", "MAE (Rp)", "RMSE (Rp)", "MAPE (%)", "Kalahkan Naive?"]
        eval_disp["MAE (Rp)"] = eval_disp["MAE (Rp)"].apply(fmt_rp)
        eval_disp["RMSE (Rp)"] = eval_disp["RMSE (Rp)"].apply(fmt_rp)
        eval_disp["MAPE (%)"] = eval_disp["MAPE (%)"].apply(lambda x: f"{x:.2f}%")
        eval_disp["Kalahkan Naive?"] = eval_disp.apply(
            lambda row: "— (Baseline)" if "Naive" in row["Model"] else ("✅ Ya" if row["Kalahkan Naive?"] else "❌ Tidak"),
            axis=1,
        )
        st.dataframe(eval_disp, hide_index=True, use_container_width=True)

        st.markdown("**Keterbatasan Data yang Wajib Diperhatikan:**")
        for note in ref_data["keterbatasan_data"]:
            st.markdown(f"- {note}")


# ==============================================================================
# TAB 2: PEMICU INTERVENSI TPID KOTA BEKASI
# ==============================================================================
with tab_tpid:
    st.subheader("Matriks Pemicu Intervensi Kebijakan — TPID & Dinas Kota Bekasi")
    st.caption(f"ℹ️ {tpid_eval['catatan_dss']}")

    trig_df = pd.DataFrame(tpid_eval["triggers"])[["pemicu", "nilai_saat_ini", "status"]]
    trig_df.columns = ["Aturan Pemicu Intervensi", "Nilai Terukur Saat Ini", "Status Pemicu"]
    st.dataframe(trig_df, hide_index=True, use_container_width=True)

    if tpid_eval["jumlah_pemicu_aktif"] >= 2:
        st.error(f"**Rekomendasi Kebijakan TPID ({tpid_eval['jumlah_pemicu_aktif']}/4 Pemicu Aktif):**\n\n{tpid_eval['rekomendasi_kebijakan']}")
    else:
        st.success(f"**Rekomendasi Kebijakan TPID ({tpid_eval['jumlah_pemicu_aktif']}/4 Pemicu Aktif):**\n\n{tpid_eval['rekomendasi_kebijakan']}")

    st.markdown("**Referensi Batas Acuan Harga Konsumen & Produsen (Perbadan Bapanas):**")
    hap = ref_data["hap_bapanas"]
    h1, h2, h3 = st.columns(3)
    h1.metric("HAP Bawah Konsumen", fmt_rp(hap["konsumen_bawah_rp"]) + "/kg")
    h2.metric("HAP Atas Konsumen", fmt_rp(hap["konsumen_atas_rp"]) + "/kg")
    h3.metric("Rentang Acuan Produsen", f"{fmt_rp(hap['produsen_bawah_rp'])} – {fmt_rp(hap['produsen_atas_rp'])}")


# ==============================================================================
# TAB 3: AUDIT DATA, UJI GRANGER (IQ2/IQ3) & SIMULASI MARGIN PEDAGANG
# ==============================================================================
with tab_eksplorasi:
    col_g, col_sim = st.columns([1.2, 1])

    with col_g:
        st.subheader("Uji Stasioneritas & Kausalitas Granger (IQ2 & IQ3)")
        st.markdown(
            f"- **Uji ADF Level `ln(y_t)`:** stat = `{adf_res['level_stat']}`, *p* = `{adf_res['level_pvalue']}`  \n"
            f"- **Uji ADF First Difference `Δln(y_t)`:** stat = `{adf_res['diff1_stat']}`, *p* = `{adf_res['diff1_pvalue']}` "
            f"→ Rekomendasi orde differencing `d = {adf_res['recommended_d']}`  \n"
            f"- **Autokorelasi Lag-1:** `r = {desc_stats['autocorr_lag1']}` (persistensi jangka pendek tinggi); "
            f"**Lag-26:** `r = {desc_stats['autocorr_lag26']}` (indikasi pembalikan siklus cobweb)"
        )
        g_df = pd.DataFrame(granger_rows)
        st.dataframe(g_df, hide_index=True, use_container_width=True)

    with col_sim:
        st.subheader("Simulasi Bagaimana-Jika (Margin & Risiko Susut)")
        harga_beli = st.number_input("Rencana Harga Beli Kulakan (Rp/kg)", min_value=20000, max_value=120000, value=int(market_status["harga_terkini"] * 0.85), step=1000)
        harga_jual = st.number_input("Target Harga Jual Eceran (Rp/kg)", min_value=25000, max_value=140000, value=int(market_status["harga_terkini"]), step=1000)
        qty_kg = st.slider("Kuota Pembelian (kg untuk 3 hari)", min_value=10, max_value=300, value=60, step=10)
        susut_pct = st.slider("Asumsi Risiko Susut / Pembusukan (%)", min_value=0, max_value=30, value=8)

        qty_terjual = qty_kg * (1 - susut_pct / 100.0)
        biaya_total = qty_kg * harga_beli
        pendapatan = qty_terjual * harga_jual
        laba_bersih = pendapatan - biaya_total
        margin_pct = (laba_bersih / biaya_total * 100.0) if biaya_total > 0 else 0.0

        s1, s2 = st.columns(2)
        s1.metric("Estimasi Laba Bersih (3 Hari)", fmt_rp(laba_bersih), f"{margin_pct:+.1f}% ROI")
        s2.metric("Volume Layak Jual", f"{qty_terjual:.1f} kg", f"Susut {qty_kg - qty_terjual:.1f} kg")

    st.divider()
    st.subheader("Pratinjau Dataset Mingguan Terintegrasi (10 Minggu Terakhir)")
    st.dataframe(df_weekly.tail(10), use_container_width=True)

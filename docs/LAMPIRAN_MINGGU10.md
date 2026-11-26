# LAMPIRAN PROYEK MINGGU KE-10 — SIEC KOTA BEKASI

Dokumen lampiran implementasi awal prototipe **Sistem Informasi Economic Intelligence Cabai (SIEC)** untuk **Kelompok 1 (Kelas F7A5)**.

---

## Lampiran A. Tautan Repository / Kode Sumber
* **URL GitHub Publik:** https://github.com/Dend-Code/siec-cabai-bekasi
* **Aksesibilitas:** Repositori disetel **Public** sehingga dosen pengampu dan anggota kelompok dapat mengakses, mengkloning, dan meninjau seluruh kode sumber, dataset, dan dokumentasi secara langsung.

---

## Lampiran B. Petunjuk Instalasi dan Menjalankan Prototype
1. Pastikan **Python 3.11+** dan **Git** telah terpasang.
2. Kloning repositori dari GitHub:
   ```bash
   git clone https://github.com/Dend-Code/siec-cabai-bekasi.git
   cd siec-cabai-bekasi
   ```
3. Buat *virtual environment* dan pasang seluruh pustaka Python:
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # macOS/Linux:
   # source .venv/bin/activate
   pip install -r requirements.txt
   ```
4. Jalankan skrip pipeline untuk pembersihan data (ETL), uji stasioneritas/Granger, evaluasi walk-forward Naive vs ARIMA/SARIMAX, dan inisialisasi database SQLite:
   ```bash
   python scripts/run_pipeline.py
   ```
5. Jalankan dashboard interaktif Streamlit:
   ```bash
   streamlit run app.py
   ```
   Lalu buka `http://localhost:8501` di browser.
6. *(Opsional)* Jalankan layanan backend REST API FastAPI dan unit test:
   ```bash
   uvicorn src.api:app --reload --port 8000
   pytest -v
   ```

---

## Lampiran C. Screenshot Demonstrasi Aplikasi
Berikut adalah tangkapan layar aktual dari prototipe **SIEC Kota Bekasi** yang berjalan pada Streamlit + Plotly:

1. **Halaman Utama Pedagang — Status Pasar (5 KPI) & Grafik Proyeksi ARIMA 8 Minggu:**
   ![KPI dan Proyeksi ARIMA](screenshots/01_dashboard_pedagang_kpi_proyeksi.png)
2. **Halaman Utama Pedagang — Rekomendasi DSS, Panel Pendorong Pasar & Audit Akurasi Walk-Forward:**
   ![DSS dan Audit Akurasi](screenshots/02_dashboard_rekomendasi_dss_audit.png)
3. **Tab Kebijakan — Matriks Pemicu Intervensi TPID Kota Bekasi:**
   ![Tab Intervensi TPID](screenshots/03_tab_pemicu_intervensi_tpid.png)
4. **Tab Eksplorasi — Uji Stasioneritas ADF, Uji Granger & Simulasi Margin Susut 3 Hari:**
   ![Tab Uji Granger dan Simulasi](screenshots/04_tab_eksplorasi_granger_simulasi.png)

---

## Lampiran D. Potongan Kode Penting (Inti Prototipe)

### 1. Pipeline Agregasi Mingguan & Transformasi Log Harga (`src/etl.py`)
```python
def aggregate_weekly(df_daily: pd.DataFrame, exog_df: pd.DataFrame | None = None) -> pd.DataFrame:
    work = df_daily.copy()
    work["week_start"] = work["tanggal"] - pd.to_timedelta(
        (work["tanggal"].dt.day_of_week + 1) % 7, unit="D"
    )
    weekly = work.groupby("week_start", as_index=False).agg(
        harga_rp_kg=("harga_rp_kg", "mean"),
        jumlah_hari=("harga_rp_kg", "count"),
        ada_imputasi=("is_imputasi", "any"),
    )
    weekly["log_harga"] = np.log(weekly["harga_rp_kg"])
    weekly["ma4_rp"] = weekly["harga_rp_kg"].rolling(window=4, min_periods=1).mean().round(2)
    weekly["wow_pct"] = (weekly["harga_rp_kg"].pct_change() * 100.0).round(2)
    weekly["dummy_hujan"] = weekly["week_start"].dt.month.isin([11, 12, 1, 2, 3]).astype(int)
    return weekly
```

### 2. Evaluasi Walk-Forward Rolling-Origin: ARIMA vs Baseline Naive (`src/analytics.py`)
```python
for t in range(split_idx, n - h + 1):
    train_y = df_weekly["log_harga"].iloc[:t]
    actual = float(df_weekly["harga_rp_kg"].iloc[t + h - 1])
    naive_val = float(df_weekly["harga_rp_kg"].iloc[t - 1])

    mod_arima = SARIMAX(
        train_y, order=order, enforce_stationarity=False, enforce_invertibility=False
    ).fit(disp=False)
    fc_arima = float(np.exp(mod_arima.forecast(steps=h).iloc[-1]))
```

### 3. Mesin Aturan Sinyal & Rekomendasi DSS Non-Otomatis (`src/dss.py`)
```python
pemicu_harga = harga >= cfg["ambang_bahaya_rp"]  # >= Rp70.000/kg
pemicu_wow = wow_pct >= cfg["ambang_wow_pct"]    # >= 20% per minggu
if pemicu_harga or pemicu_wow:
    status_siaga = "BAHAYA"
elif harga > cfg["hap_atas_rp"] or (harga > ma4):
    status_siaga = "WASPADA"
else:
    status_siaga = "NORMAL"
```

---

## Lampiran E. Pembagian Tugas dan Kontribusi Anggota Kelompok

| No. | Nama Mahasiswa | NIM | Peran | Kontribusi Utama pada Implementasi Minggu ke-10 |
| :---: | :--- | :---: | :--- | :--- |
| 1 | **Dendi Yogia Pratama** | `202310715051` | *Data Researcher & Data Engineer* | Merancang struktur proyek, mengimplementasikan modul ETL (`src/etl.py`), skema ORM basis data (`src/database.py`), REST API FastAPI (`src/api.py`), pengujian otomatis `pytest`, serta publikasi dan manajemen repositori GitHub. |
| 2 | **Muhammad Naufal Hamid** | `202310715204` | *Economic Analyst & Data Analyst* | Merancang & memvalidasi modul ekonometrika ADF/Granger dan evaluasi walk-forward ARIMA/SARIMAX vs Baseline Naive (`src/analytics.py`), merumuskan aturan sinyal DSS pedagang & pemicu kebijakan TPID (`src/dss.py`), serta validasi interpretasi dashboard (`app.py`). |

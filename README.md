# 🌶️ SIEC — Sistem Informasi Economic Intelligence Cabai Kota Bekasi

Prototipe **Sistem Informasi Economic Intelligence Cabai (SIEC)** untuk pemantauan tren harga, proyeksi deret waktu, peringatan dini (*Early Warning System*), dan pendukung keputusan (*Decision Support System*) komoditas **Cabai Merah Keriting di Kota Bekasi**.

Dikembangkan oleh **Kelompok 1 (Kelas F7A5)** — Mata Kuliah Intelijen Ekonomi, Program Studi Informatika, Universitas Bhayangkara Jakarta Raya:
1. **Dendi Yogia Pratama** (`202310715051`) — *Data Researcher & Data Engineer*
2. **Muhammad Naufal Hamid** (`202310715204`) — *Economic Analyst & Data Analyst*

---

## Fitur Utama Prototipe (Minggu ke-10)

1. **Pipeline ETL & Agregasi Mingguan (`src/etl.py`)**:
   - Memuat dataset harian PIHPS BI (`995` hari kerja, 2 Januari 2023 – 23 Oktober 2026).
   - Imputasi *forward-fill* dengan pelacakan flag `is_imputasi`, agregasi mingguan (`199` minggu berurutan), konversi `log_harga = ln(y_t)`, perhitungan **MA4**, **%WoW**, dan dummy musim hujan (`Nov–Mar`).
2. **Modul Ekonometrika & Proyeksi (`src/analytics.py`)**:
   - Uji stasioneritas **ADF** pada level dan *first-difference*.
   - Uji korelasi silang berjeda & kausalitas **Granger** (`IQ2` & `IQ3`).
   - Evaluasi jujur berbasis **Walk-Forward Validation (Rolling-Origin)** membandingkan **Baseline Naive** ($y_t = y_{t-1}$, persistensi $r = 0,8845$) terhadap **ARIMA(1,1,1)** dan **SARIMAX(1,1,1) + Eksogen** dengan metrik **MAE, RMSE, MAPE**.
   - Proyeksi harga **1–8 minggu ke depan** lengkap dengan pita interval konfidensi **80% & 95%** dan estimasi probabilitas harga menembus ambang bahaya **Rp70.000/kg**.
3. **Mesin Aturan Sinyal & Pendukung Keputusan (`src/dss.py`)**:
   - Aturan sinyal terpadu: Ambang Bahaya ($\ge$ Rp70.000/kg), Lonjakan Cepat (%WoW $\ge$ 20%), deviasi terhadap **MA4**, dan posisi terhadap **HAP Bapanas** (Rp55.000/kg).
   - Rekomendasi taktis pedagang (**bersifat pendukung keputusan / DSS, BUKAN keputusan otomatis**): strategi belanja bertahap, plafon harga beli aman (Rp62.000/kg), serta kuota stok aman mengingat sifat cabai yang mudah susut dalam ±3 hari.
   - Matriks evaluasi pemicu intervensi kebijakan **TPID & Dinas Kota Bekasi** (operasi pasar & fasilitasi pasokan KAD).
4. **Backend API & Basis Data (`src/api.py`, `src/database.py`)**:
   - REST API berbasis **FastAPI** (`/health`, `/api/v1/market-pulse`, `/api/v1/forecast`, `/api/v1/evaluation`, `/api/v1/factors`, `/api/v1/recommendations`).
   - Persistensi relasional **SQLAlchemy** (`siec.db` SQLite out-of-the-box atau PostgreSQL via `DATABASE_URL`).
5. **Dashboard Interaktif (`app.py`)**:
   - Antarmuka **Streamlit + Plotly** 1 halaman utama untuk pedagang (**5 panel berurutan**) + tab khusus **Pemicu Intervensi TPID** + tab **Audit Data, Uji Granger & Simulasi Margin**.

---

## Struktur Folder Proyek

```text
siec-cabai-bekasi/
├── .gitignore
├── pyproject.toml
├── requirements.txt
├── README.md
├── app.py                             # Dashboard utama Streamlit + Plotly
├── data/
│   ├── raw/
│   │   ├── harga_cabai_merah_keriting_bekasi_2023_2026.csv
│   │   └── referensi_pasar_dan_hap.json
│   └── processed/
│       └── dataset_mingguan_siec.csv  # Dihasilkan oleh pipeline ETL (199 minggu)
├── src/
│   ├── __init__.py
│   ├── etl.py                         # Pembersihan, imputasi, agregasi mingguan
│   ├── analytics.py                   # ADF, Granger, Walk-Forward Naive vs ARIMA/SARIMAX
│   ├── dss.py                         # Aturan sinyal, rekomendasi DSS pedagang & TPID
│   ├── database.py                    # SQLAlchemy ORM sesuai rancangan ERD
│   └── api.py                         # FastAPI REST API endpoints
├── scripts/
│   └── run_pipeline.py                # CLI runner untuk ETL, evaluasi, dan sinkronisasi DB
├── tests/
│   └── test_siec.py                   # Pengujian otomatis (pytest)
└── docs/
    ├── LAMPIRAN_MINGGU10.md           # Dokumentasi Lampiran A–E
    └── screenshots/                   # Tangkapan layar aplikasi berjalan
```

---

## Petunjuk Instalasi dan Menjalankan Prototipe

### Prasyarat
- **Python 3.11 atau 3.12** terpasang di sistem.
- `git` dan `pip`.

### Langkah 1 — Kloning Repositori & Masuk ke Folder Proyek
```bash
git clone https://github.com/Dend-Code/siec-cabai-bekasi.git
cd siec-cabai-bekasi
```

### Langkah 2 — Buat Virtual Environment & Instal Dependensi
**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Langkah 3 — Jalankan Pipeline ETL & Audit Walk-Forward Model
```bash
python scripts/run_pipeline.py
```
Perintah ini memproses 995 data harian menjadi 199 minggu di `data/processed/dataset_mingguan_siec.csv`, menjalankan uji ADF & walk-forward Naive vs ARIMA/SARIMAX, dan mengisi database lokal `data/siec.db`.

### Langkah 4 — Jalankan Dashboard Interaktif (Streamlit)
```bash
streamlit run app.py
```
Buka browser pada alamat **`http://localhost:8501`** yang tampil di terminal.

### Langkah 5 — (Opsional) Jalankan Backend FastAPI & Uji Otomatis
Menjalankan layanan REST API FastAPI:
```bash
uvicorn src.api:app --reload --port 8000
```
Dokumentasi interaktif Swagger tersedia di `http://localhost:8000/docs`.

Menjalankan pengujian unit otomatis (`pytest`):
```bash
pytest -v
```

---

## Ringkasan Hasil Uji Empiris (Walk-Forward Validation)

Berdasarkan data PIHPS BI 995 hari kerja (`199` minggu, persistensi lag-1 $r = 0,8845$):

| Horizon | Model | MAE | RMSE | MAPE | Keterangan |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **1 Minggu (h=1)** | Baseline Naive ($y_t = y_{t-1}$) | Rp4.475 | Rp5.980 | **8,46%** | Benchmark persistensi kuat |
| **1 Minggu (h=1)** | **ARIMA(1,1,1)** | **Rp4.226** | Rp6.038 | **7,81%** | Unggul tipis pada MAPE & MAE 1-minggu |
| **1 Minggu (h=1)** | SARIMAX(1,1,1) + Hujan | Rp4.259 | Rp6.033 | **7,89%** | Unggul vs Naive |
| **4 Minggu (h=4)** | **Baseline Naive ($y_t = y_{t-1}$)** | **Rp10.204** | **Rp12.589** | **19,51%** | Lebih ketat pada horizon 4-minggu |
| **4 Minggu (h=4)** | ARIMA(1,1,1) | Rp10.276 | Rp12.678 | **19,73%** | Dilaporkan apa adanya sesuai kaidah metodologi |

> **Penafian Metodologis:** Seluruh rekomendasi pada sistem ini berfungsi sebagai **pendukung keputusan (Decision Support System)** dan bukan keputusan otomatis bagi pedagang maupun TPID.

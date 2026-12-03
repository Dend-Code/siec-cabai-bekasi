# LAMPIRAN PROYEK MINGGU KE-11 — INTEGRASI DATA DAN ANALISIS EKONOMI (SIEC KOTA BEKASI)

Dokumen teknis laporan **Minggu ke-11** mata kuliah **Intelijen Ekonomi** untuk prototipe **Sistem Informasi Economic Intelligence Cabai (SIEC) Kota Bekasi**.

---

## 1. Profil Kedua Sumber Data

| Atribut | Sumber Data 1 (Utama) | Sumber Data 2 (Eksternal Independen) |
| :--- | :--- | :--- |
| **Nama Sumber** | Pusat Informasi Harga Pangan Strategis (PIHPS) Bank Indonesia | Open-Meteo Historical Weather API (`archive-api.open-meteo.com/v1/archive`) |
| **Model / Cakupan** | Harga eceran pasar tradisional Kota Bekasi, Jawa Barat | Model reanalisis iklim **ERA5** (resolusi grid `-6.25, 107.0`, elevasi `19,0 m`) |
| **Koordinat Lokasi** | Kota Bekasi (`Jawa Barat`) | Latitude `-6.2383`, Longitude `106.9756` (pusat Kota Bekasi / kawasan Pemkot & Alun-Alun Kota Bekasi; referensi OpenStreetMap/GeoNames) |
| **Periode Data** | `2023-01-02` s.d. `2026-10-23` | `2023-01-02` s.d. `2026-10-23` (`Asia/Jakarta`) |
| **Jumlah Baris Mentah** | `995` baris hari kerja (Senin–Jumat) | `1.391` baris hari kalender (Senin–Minggu) |
| **Variabel Utama** | `harga_rp_kg` (Rp/kg, Cabai Merah Keriting) | `precipitation_sum` (mm/hari), `temperature_2m_mean` (°C) |
| **File Mentah** | `data/raw/harga_cabai_merah_keriting_bekasi_2023_2026.csv` | `data/raw/curah_hujan_bekasi_2023_2026.csv` + `curah_hujan_bekasi_2023_2026_metadata.json` |

---

## 2. Unit Observasi, Kunci Penggabungan, dan Jenis Merge

- **Unit Observasi Terintegrasi:** **Mingguan berbasis kalender Minggu–Sabtu** (`week_start` = hari Minggu awal pekan), konsisten 100% dengan fungsi `compute_week_start()` dan `aggregate_weekly()` pada `src/etl.py`.
- **Kunci Penggabungan (*Join Key*):** `week_start` (`YYYY-MM-DD`, unik di kedua tabel).
- **Jenis *Merge*:** **`LEFT JOIN`** dengan validasi kardinalitas `one_to_one` (`pd.merge(..., on="week_start", how="left", validate="one_to_one")`).
- **Dataset Utama (Sisi Kiri):** Dataset mingguan harga cabai PIHPS BI (`199` minggu berurutan dari `2023-01-01` s.d. `2026-10-18`), sehingga seluruh minggu observasi harga tetap utuh dan tidak terjadi *row explosion*.
- **Output Dataset Terintegrasi:** `data/processed/dataset_terintegrasi_minggu11.csv` (`199` baris × `25` kolom), tanpa menimpa `data/processed/dataset_mingguan_siec.csv` maupun file mentah.

---

## 3. Standardisasi, Agregasi, dan Transformasi

1. **Standardisasi Tanggal:** Parsing format ISO `YYYY-MM-DD` pada kedua sumber, pengecekan duplikasi tanggal (`0` duplikat), dan pemetaan ke `week_start` Minggu–Sabtu.
2. **Agregasi Mingguan Sumber 1 (PIHPS):** `harga_rp_kg` (`MEAN`), `jumlah_hari` (`COUNT`), `log_harga = ln(harga_rp_kg)`, `ma4_rp` (*rolling 4-week mean*), `wow_pct` (% perubahan mingguan), dan `dummy_hujan` (`1` untuk Nov–Mar).
3. **Agregasi Mingguan Sumber 2 (Open-Meteo ERA5):**
   - `curah_hujan_mm` menggunakan **`SUM`** (`precipitation_sum`, mm/minggu).
   - `curah_hujan_max_harian_mm` menggunakan **`MAX`** (puncak hujan harian dalam minggu, mm).
   - `hari_hujan` menghitung jumlah hari dengan curah hujan $\ge 1{,}0$ mm/hari.
   - `suhu_rata_c` menggunakan **`MEAN`** (`temperature_2m_mean`, °C).
   - Audit kelengkapan minggu melalui `jumlah_hari_cuaca` dan `cuaca_lengkap_7_hari` (`jumlah_hari_cuaca == 7`).
4. **Transformasi Fitur Kausal Berjeda (*Lag*):** Pembuatan `curah_hujan_mm_lag1`, `curah_hujan_mm_lag4`, `suhu_rata_c_lag1`, `suhu_rata_c_lag4` menggunakan `.shift(1)` dan `.shift(4)` **tanpa *backfill* masa depan** agar bebas *look-ahead bias*.

---

## 4. Kamus Data Dataset Terintegrasi (`dataset_terintegrasi_minggu11.csv`)

| Kolom | Tipe | Satuan | Sumber | Definisi |
| :--- | :--- | :--- | :--- | :--- |
| `week_start` | `date` | `YYYY-MM-DD` | Kedua sumber | Tanggal hari Minggu awal pekan (kunci *join*). |
| `harga_rp_kg` | `float` | Rp/kg | PIHPS BI | Rata-rata mingguan harga eceran Cabai Merah Keriting Kota Bekasi. |
| `jumlah_hari` | `int` | hari | PIHPS BI | Jumlah hari kerja PIHPS dalam pekan (`5`). |
| `ada_imputasi` | `bool` | boolean | PIHPS BI | Penanda imputasi harian (`False` pada seluruh 199 minggu). |
| `komoditas`, `kota` | `str` | teks | PIHPS BI | `"Cabai Merah Keriting"`, `"Kota Bekasi"`. |
| `log_harga` | `float` | log(Rp/kg) | Turunan | Logaritma natural harga mingguan. |
| `ma4_rp` | `float` | Rp/kg | Turunan | *Moving average* 4 minggu (`min_periods=1`). |
| `wow_pct` | `float` | % | Turunan | Perubahan persentase mingguan (`1` NaN pada minggu ke-1). |
| `dummy_hujan` | `int` | 0/1 | Kalender | `1` jika bulan `week_start` $\in \{\text{Nov–Mar}\}$, else `0`. |
| `curah_hujan_mm` | `float` | mm/minggu | Open-Meteo ERA5 | Total (`SUM`) curah hujan mingguan. |
| `curah_hujan_max_harian_mm` | `float` | mm/hari | Open-Meteo ERA5 | Curah hujan harian tertinggi dalam minggu. |
| `hari_hujan` | `float` | hari | Open-Meteo ERA5 | Jumlah hari dengan hujan $\ge 1{,}0$ mm/hari. |
| `suhu_rata_c` | `float` | °C | Open-Meteo ERA5 | Rata-rata (`MEAN`) suhu udara 2m mingguan. |
| `jumlah_hari_cuaca` | `int` | hari | Open-Meteo ERA5 | Jumlah observasi harian cuaca dalam minggu (`6` atau `7`). |
| `jumlah_missing_harian` | `int` | baris | Audit | Jumlah baris harian cuaca bernilai kosong dalam minggu (`0`). |
| `cuaca_lengkap_7_hari` | `bool` | boolean | Audit | `True` jika tersedia penuh 7 hari kalender (`197` dari `199` minggu). |
| `ada_missing_cuaca` | `bool` | boolean | Audit | `True` bila terdapat *missing* harian (`False` seluruhnya). |
| `curah_hujan_mm_lag1`, `_lag4` | `float` | mm/minggu | Turunan | Curah hujan mingguan 1 dan 4 minggu sebelumnya (NaN di awal deret dipertahankan). |
| `suhu_rata_c_lag1`, `_lag4` | `float` | °C | Turunan | Suhu rata-rata 1 dan 4 minggu sebelumnya (NaN di awal deret dipertahankan). |
| `median_hujan_mingguan_mm` | `float` | mm/minggu | Turunan | Median curah hujan mingguan historis (`36,5` mm). |
| `kategori_curah_hujan` | `str` | kategori | Turunan | `"Tinggi (>= Median)"` atau `"Rendah (< Median)"`. |
| `sumber_cuaca` | `str` | teks | Metadata | `"Open-Meteo ERA5 (-6.2383, 106.9756)"`. |

---

## 5. Diagram Alur Integrasi Data

```mermaid
flowchart TD
    A["PIHPS BI Harian<br/>995 baris (2023-01-02 s.d. 2026-10-23)"] --> B["load_raw_pihps & aggregate_weekly<br/>(Minggu-Sabtu, MEAN harga)"]
    C["Open-Meteo Archive API (ERA5)<br/>1.391 baris (-6.2383, 106.9756)"] --> D["load_raw_weather & aggregate_weather_weekly<br/>(Minggu-Sabtu, SUM hujan, MEAN suhu)"]
    B --> E["Validasi Uniqueness week_start<br/>(199 kunci unik)"]
    D --> E
    E --> F["LEFT JOIN (on='week_start', validate='one_to_one')"]
    F --> G["Validasi Pasca-Merge:<br/>199 -> 199 baris, 0 duplikat, 100% coverage"]
    G --> H["dataset_terintegrasi_minggu11.csv (199 x 25)<br/>& SQLite data/siec.db (cuaca_mingguan, audit_integrasi)"]
    H --> I["Analisis Ekonomi (Pearson/Spearman, Musim, ADF, Granger)<br/>& Dashboard Streamlit + FastAPI"]
```

---

## 6. Hasil Validasi Integrasi

- **Baris & Kolom Sebelum Integrasi (Utama):** `199` baris × `10` kolom.
- **Baris & Kolom Data Cuaca Mingguan:** `199` baris × `9` kolom.
- **Baris & Kolom Setelah Integrasi:** `199` baris × `25` kolom (*row explosion* = `False`).
- **Duplikasi `week_start`:** `0` sebelum *merge*, `0` sesudah *merge*.
- ***Unmatched Records* & *Coverage*:** `0` minggu tidak cocok; *coverage* data cuaca **`100,0%`** (`199/199` minggu).
- **Kelengkapan Hari per Minggu:** `197` minggu lengkap `7` hari; hanya `2` minggu batas rentang yang berisi `6` hari (`2023-01-01` karena `start_date=2023-01-02` dan `2026-10-18` karena `end_date=2026-10-23`).
- ***Missing Values* Pasca-*Merge*:** `0` pada variabel inti; hanya `NaN` alami akibat pergeseran *lag* (`wow_pct`: 1, `curah_hujan_mm_lag1`: 1, `curah_hujan_mm_lag4`: 4, `suhu_rata_c_lag1`: 1, `suhu_rata_c_lag4`: 4) yang sengaja tidak di-*backfill*.

---

## 7. Ringkasan Hasil Analisis Ekonomi Terintegrasi

1. **Korelasi Curah Hujan & Harga Cabai:**
   - Curah hujan mingguan (`curah_hujan_mm`) berkorelasi positif signifikan terhadap level harga (`harga_rp_kg`): Pearson $r = +0{,}2710$ ($p = 0{,}0001$), Spearman $\rho = +0{,}2991$ ($p < 0{,}0001$).
   - Hubungan menguat pada jeda **1 minggu (`curah_hujan_mm_lag1`)**: Pearson $r = +0{,}3039$ ($p < 0{,}0001$), Spearman $\rho = +0{,}3332$ ($p < 0{,}0001$), dan tetap positif pada **lag-4** ($r = +0{,}2544$, $\rho = +0{,}2825$).
   - Korelasi terhadap perubahan mingguan (`wow_pct`) sangat lemah dan tidak signifikan ($r = +0{,}0152$ kontemporer; $r = +0{,}0806$ lag-1, $p > 0{,}25$), menunjukkan curah hujan lebih terkait pada pergeseran rezim level harga dibanding lonjakan satu minggu tunggal.
   - Suhu rata-rata mingguan (`suhu_rata_c`) tidak berkorelasi linear signifikan dengan level harga ($r = +0{,}0208, p = 0{,}7705$).
2. **Perbandingan Rezim Curah Hujan Tinggi vs Rendah (*Median Split* `36,5` mm/minggu):**
   - Periode curah hujan tinggi (`100` minggu): rata-rata harga **Rp55.219/kg** (median Rp50.125/kg).
   - Periode curah hujan rendah (`99` minggu): rata-rata harga **Rp48.088/kg** (median Rp45.500/kg).
   - Selisih **+Rp7.131/kg (+14,83%)**, signifikan secara statistik pada uji Mann-Whitney U ($U = 6420{,}0$, $p = 0{,}000297$).
   - Data ERA5 juga mengonfirmasi bahwa bulan musim hujan kalender (`Nov–Mar`) memiliki rata-rata curah hujan hampir 3 kali lipat (`63,61 mm/minggu`) dibanding `Apr–Okt` (`21,42 mm/minggu`).
3. **Uji Stasioneritas & Granger (Bebas dari Bug `verbose=False`):**
   - `curah_hujan_mm` stasioner pada level (ADF `-3,6434`, $p = 0{,}004984$) dan `suhu_rata_c` stasioner pada level (ADF `-4,3738`, $p = 0{,}000330$).
   - Uji Granger terhadap `diff(log_harga)`: `curah_hujan_mm` tidak signifikan pada $\alpha = 5\%$ (terkuat pada lag 2: $F = 2{,}885, p = 0{,}0583$), sementara `suhu_rata_c` signifikan secara statistik pada lag 2 ($F = 5{,}146, p = 0{,}0067$). Sesuai kaidah metodologi, signifikansi Granger hanya menunjukkan keterdahuluan prediktif (*predictive precedence*), **bukan** bukti hubungan sebab-akibat kausal langsung.
4. **Pencegahan *Look-Ahead Bias* pada Model Prediksi:**
   - Spesifikasi **ARIMA(1,1,1)** dan **SARIMAX(1,1,1) + `dummy_hujan`** **tidak diubah**. Observasi cuaca aktual ERA5 pada horizon $t+h$ belum tersedia di waktu prediksi $t$, sehingga tidak dimasukkan langsung ke dalam SARIMAX *ex-ante*.

---

## 8. Keterbatasan Sumber Data

1. **Grid Reanalisis vs Lokasi Sentra Produksi:** Data ERA5 merepresentasikan grid Kota Bekasi (pasar konsumen), sedangkan gangguan pasokan cabai juga dipengaruhi cuaca di daerah sentra produksi (Jawa Barat/Jawa Tengah/Jawa Timur) dan faktor logistik.
2. **Ketiadaan Data Stok/Volume Pasokan Riil:** Dataset stok harian Simawas maupun volume pasokan Pasar Induk belum tersedia lokal sehingga analisis sisi suplai fisik masih dibatasi oleh proksi cuaca dan referensi pasar statis.
3. **Minggu Batas Rentang:** Minggu pertama (`2023-01-01`) dan minggu terakhir (`2026-10-18`) masing-masing hanya mencakup 6 hari observasi cuaca sesuai batas tanggal dataset PIHPS (`2023-01-02` s.d. `2026-10-23`).
4. **Anomali Pelaporan Harga Harian:** Sebanyak `58,0%` transisi harga harian bernilai nol (potensi *carry-forward* di data sumber) dan lonjakan satu hari `2025-06-20` (+93,55%) tetap tercatat sebagaimana aslinya.

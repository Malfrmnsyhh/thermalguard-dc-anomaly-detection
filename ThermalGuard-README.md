
# ThermalGuard — AI-Powered Thermal Anomaly Detection & Early-Warning System for Data Center Cooling

> Dokumen diskusi project. Ditulis untuk dibahas bersama coding agent (Antigravity/Claude Code/Codex) dan sebagai peta jalan pembangunan. Status per 22 Desember 2026: Fase 1 (bedah data inlet) hampir selesai.

## 1. Apa yang dibangun

Sistem peringatan dini anomali termal data center: model machine learning yang membaca telemetri pendinginan (suhu inlet, suhu outlet, konsumsi daya per node server), mendeteksi pola tidak normal **sebelum** suhu melewati batas berbahaya, dan menyajikannya lewat API + dashboard heatmap rack.

Tiga lapisan deteksi, dari yang paling sederhana ke paling cerdas:

1. **Rule layer (ASHRAE TC 9.9)** — ambang batas fisika: suhu inlet, laju perubahan (rate of change maks 5°C/15 menit), delta-T outlet−inlet.
2. **Isolation Forest** — baseline ML klasik multivariat, mendeteksi kombinasi nilai yang tidak biasa.
3. **LSTM (deep learning)** — autoencoder/forecasting untuk degradasi lambat yang tidak tertangkap rule, dengan horizon prediksi mengikuti HazardNet (6 jam).

Hasil akhir disajikan sebagai FastAPI scoring service + dashboard Next.js (heatmap rack, health score, tombol simulasi skenario), di-deploy dengan Docker ke VPS.

## 2. Kenapa project ini (konteks pemilik)

- Kelanjutan modul **Data Center Operations** pada MSDC Enterprise ERP yang dibangun saat magang Full-Stack di JTV (Jawa Pos Group): modul itu mencatat dan memantau, ThermalGuard menganalisis dan memprediksi.
- Persiapan magang **Machine Learning & Data Science di PT PAL Indonesia**: project end-to-end data/ML/DL yang bisa didemokan dan dipertanggungjawabkan secara ilmiah.
- Server magang sudah dimatikan, jadi demo real-time memakai **telemetry simulator** Python dengan injeksi anomali berlabel.

## 3. Data

### 3.1 HazardNet / Marconi-A2 (data latih utama)

- Sumber: Zenodo DOI 10.5281/zenodo.10050368, lisensi CC BY 4.0. Repo pendamping: github.com/MSKazemi/HazardNet.
- Isi: suhu inlet, suhu outlet, konsumsi daya dari **3.312 node** superkomputer Marconi A2 (CINECA), 14 Jan–31 Des 2019.
- Tiga file `.csv.gz` (~1 GB total) di `data/raw/`, **tidak diekstrak**, tidak masuk git. Pandas membaca `.csv.gz` langsung.
- Posisi ilmiah project: **replikasi + ekstensi HazardNet** — data dan definisi masalah sama, baseline bisa dibandingkan, ditambah lapisan deteksi, simulator, dan produk. Nama HazardNet disitasi sebagai fondasi data, bukan nama project.
- HazardNet asli: klasifikasi biner thermal hazard, horizon prediksi 6 jam, label ground truth digenerate statistik berbasis rule dari suhu inlet, model TCN 1D/2D/3D (PyTorch), LSTM (TensorFlow/Keras), SVM baseline, jendela input 36 time step, evaluasi precision/recall/F1. Tidak ada API/dashboard/simulator — itu ruang kontribusi ThermalGuard.

### 3.2 Data lanjutan (fase akhir, opsional)

- **M100 time-aggregated anomaly** (Zenodo 7541722): label anomali asli Nagios, agregasi 15 menit. Ambil satu subset per-rack saja (dataset penuh 24,8 GB).
- **NREL ESIF cooling**: sisi fasilitas/PUE (supply/return temp + cooling power).
- Dataset DAD **dikeluarkan**: anomalinya serangan jaringan MQTT, bukan kegagalan termal.

## 4. Temuan Fase 1 (sudah terbukti dari data, 22 Des 2026)

Semua angka di bawah dihitung manual oleh pemilik di `notebooks/01_bedah_inlet.ipynb`.

### Struktur file inlet

- Format **wide**: 3.313 kolom = 1 kolom waktu (`index`) + 3.312 node bernama pola `r065c01s01` (rack/chassis/slot).
- **50.573 baris**, 14 Jan 2019 18:10 – 31 Des 2019 22:50, interval median persis **10 menit**, **nol celah** > 10 menit. Deret waktu rapat sempurna.
- Matriks utuh ≈ 167,5 juta sel ≈ 1,34 GB RAM (float64) / 670 MB (float32) → strategi baca: `nrows`, `usecols`, dan chunked accumulation (Σx, Σx²).

### Satu node (r065c01s01)

- μ = 30,98°C, median = 31,0°C (distribusi simetris), σ = 2,48°C, min 23,0, max 39,93 (z ≈ 3,6), NaN = 0.
- Persentil: p1 26,0 · p5 27,0 · p25 29,0 · p50 31,0 · p75 32,7 · p95 35,57 · p99 37,0.
- **Temuan kunci 1:** batas rekomendasi ASHRAE 27°C berada di **persentil ke-5** fasilitas ini — alarm ambang tetap akan berbunyi 95% waktu. Ambang deteksi wajib diturunkan dari distribusi data (p95/p99 atau z-score), bukan disalin dari standar.

### Satu rack (rack 065, 72 node)

- Node terpanas kronis r065c12s04 μ = 37,01°C; terdingin r065c06s02 μ = 28,29°C. **Sebaran 8,7°C dalam satu rack.**
- σ per node seragam ~2,0–2,7; nol NaN di 72 node.
- Rata-rata rack μ̄ = 32,06°C; σ antar-node 2,32°C ≈ σ dalam-node 2,48°C (dua sumber keragaman sebanding).
- **Stratifikasi vertikal tiga zona** (rata-rata per chassis): c01–c06 ≈ 29,5°C (dingin), c07–c11 naik ~0,55°C/chassis (transisi), c12–c18 ≈ 34,5°C (panas); lonjakan terbesar c11→c12 (+1,8°C).
- Node r065c01s01 peringkat 43/72 (sisi sejuk, tidak mewakili rack).
- **Temuan kunci 2:** posisi fisik (chassis = ketinggian, buoyancy udara panas naik) menentukan suhu lebih kuat daripada waktu. Deteksi anomali wajib **per node** (μⱼ, σⱼ, z-score), dan `rack/chassis/slot` hasil parsing nama node adalah variabel feature engineering yang sah.

### Seluruh fasilitas (3.312 node, chunked Σx/Σx²)

- Pola chassis **global dan monoton naik**: c01 29,65 · c02 28,85 · c03 29,29 · c04 31,14 · c05 32,19 · c06 32,15 · c07 32,92 · c08 33,16 · c09 33,94 · c10 34,40 · c11 34,76 · c12 35,66 · c13 35,71 · c14 35,51 · c15 35,65 · c16 35,77 · c17 34,97 · c18 36,92°C. Rentang bawah-atas ≈ 8°C. Variabel chassis sah dipakai global.
- Rack terdingin: 67 (30,67°C), 66 (30,83), 68 (31,51), 97 (31,55), 83 (31,82). (Rack terpanas menyusul dari output lengkap.)

## 5. Perhitungan inti yang harus dikuasai (urutan belajar)

1. ✅ Mean, median, varians, simpangan baku, persentil, min/max
2. ✅ Z-score: z = (x − μ)/σ — penggaris keanehan; juga rumus scaling fitur
3. ✅ Hukum varians total: σ²_total = E[σ²_dalam] + σ²_antar — variabel baik menyerap keragaman yang bisa dijelaskan
4. Korelasi (daya ↔ suhu) — menguji apakah stratifikasi murni buoyancy atau beban kerja
5. Delta-T = outlet − inlet; rate of change 15 menit (RoC)
6. Rolling mean/std — statistik berjendela waktu
7. Confusion matrix, precision, recall, F1, false-alarm rate
8. Loss function & gradient descent — cara model belajar
9. Reconstruction error LSTM autoencoder — skor anomali deep learning

## 6. Skema telemetri target

`timestamp, rack_id, zone, inlet_temp_c, outlet_temp_c, delta_t, relative_humidity, dew_point_c, pdu_power_kw, cpu_util_pct, fan_speed_rpm, supply_air_temp, return_air_temp, cooling_power_kw, temp_roc_15m` + label/skenario untuk simulasi.

Skenario injeksi simulator:

1. **CRAC failure** — supply air naik perlahan, inlet melewati ambang.
2. **Hotspot/airflow blockage** — daya normal tapi delta-T melonjak di satu rack.
3. **Sensor drift/spike** — suhu melonjak tak masuk akal, menguji RoC alarm dan Isolation Forest.

## 7. Rencana fase

| Fase | Isi                                                                                     | Deliverable                                            |
| ---- | --------------------------------------------------------------------------------------- | ------------------------------------------------------ |
| 0 ✅ | Setup workspace: venv, `data/raw/`, `.gitignore`, `requirements.txt`, repo GitHub | Repo `thermalguard-dc-anomaly-detection`             |
| 1 🔄 | Bedah data inlet: struktur, distribusi, rack, fasilitas                                 | `notebooks/01_bedah_inlet.ipynb` + kesimpulan        |
| 2    | Mapping skema + EDA outlet & power, korelasi, delta-T, RoC                              | Notebook EDA + feature engineering (rack/chassis/slot) |
| 3    | Baseline: rule ASHRAE-terkalibrasi + Isolation Forest                                   | Skor anomali + evaluasi precision/recall/F1            |
| 4    | Deep learning: LSTM autoencoder/forecasting + MLflow tracking                           | Model terlatih + perbandingan baseline vs DL           |
| 5    | Telemetry simulator + injeksi anomali berlabel                                          | Stream real-time untuk demo                            |
| 6    | Produk: FastAPI `/score` + dashboard Next.js heatmap + Docker + deploy VPS            | Sistem hidup yang bisa didemokan                       |
| 7    | Bukti & portofolio: benchmark, README final, narasi CV/LinkedIn                         | Project siap presentasi                                |

## 8. Stack & struktur repo

- **Lab:** Jupyter notebook (`.ipynb`) di `notebooks/` — eksplorasi, perhitungan, kesimpulan tertulis, output tersimpan sebagai bukti.
- **Produksi:** modul Python di `src/` (simulator, training, API FastAPI), dashboard Next.js, Docker.
- Library bertahap: pandas/numpy/matplotlib (Fase 1) → scikit-learn (Fase 3) → PyTorch (Fase 4) → FastAPI (Fase 6). Python 3.14, venv per project.
- Git: commit atomik granular per kesatuan temuan, pesan konvensional (`feat(notebooks): ...`, `docs: ...`). Dataset dan venv tidak pernah masuk repo.

## 9. Aturan kerja dengan coding agent (penting)

Pemilik project **belajar dengan menulis kode sendiri**. Agent yang membantu wajib:

1. **Jangan menuliskan kode jadi untuk ditempel** ("jangan langsung blek code-nya") dan **jangan mengerjakan langkahnya sendiri**. Bimbing per langkah: jelaskan konsep dan perhitungannya (analogi + rumus matematika), beri kerangka kecil, pemilik yang mengetik dan menjalankan.
2. Jelaskan dengan bahasa sederhana apa yang dibangun dan keterhubungannya dengan pengalaman pemilik sebelum langkah besar (unduhan besar, library baru, arsitektur).
3. Koreksi lewat link GitHub/output yang ditempel pemilik; tunjukkan bug dengan jujur termasuk bug dari saran agent sendiri.
4. Setiap fase selesai dengan deliverable terverifikasi + kesimpulan tertulis di notebook + commit atomik.
5. Angka yang diklaim harus berasal dari output nyata, bukan perkiraan yang disajikan sebagai fakta.

## 10. Pertanyaan terbuka untuk didiskusikan

- Label anomali: mengikuti definisi statistik HazardNet persis, atau definisi sendiri berbasis persentil/z-score per node? Dampaknya ke komparabilitas baseline.
- Unit deteksi: per node (3.312 deret) atau agregat per rack (46 deret)? Trade-off granularitas vs komputasi.
- Jendela input LSTM: mengikuti HazardNet 36 step (6 jam) atau eksperimen sendiri?
- Split train/test: berbasis waktu (wajib untuk time-series, hindari leakage) — titik potongnya di bulan apa?
- Simulator: replay data asli + injeksi, atau generate sintetis penuh dari distribusi yang dipelajari?
- Dashboard: heatmap per rack dulu, atau langsung per node?

## 11. Referensi

- HazardNet dataset: https://zenodo.org/records/10050368 (CC BY 4.0)
- HazardNet repo: https://github.com/MSKazemi/HazardNet
- M100 anomaly: https://zenodo.org/records/7541722
- ASHRAE TC 9.9 thermal guidelines (inlet 18–27°C, RoC maks 5°C/15 menit)
- Repo project: https://github.com/Malfrmnsyhh/thermalguard-dc-anomaly-detection

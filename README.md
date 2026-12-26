# ThermalGuard — Data Center Thermal Anomaly Detection & Early-Warning System

Project pribadi berbasis **Data Science & Machine Learning** untuk menganalisis telemetri pendinginan data center dan membangun sistem peringatan dini (*early-warning*) anomali termal sebelum suhu server melewati batas berbahaya.

> **Latar Belakang Project:** Project ini dikembangkan sebagai kelanjutan dari pengalaman membangun modul **Data Center Operations (DC Ops)** saat magang. Jika modul DC Ops konvensional berfokus pada pencatatan dan pemantauan (*monitoring*), **ThermalGuard** melangkah lebih jauh ke tahap **analisis berbasis fisika termal dan deteksi anomali prediktif** menggunakan Machine Learning & Deep Learning.

---

## 1. Menganalisis Apa & Untuk Apa?

### Apa yang Dianalisis?
Data telemetri nyata dari **3.312 node server** (46 rack × 18 chassis × 4 slot) milik superkomputer **Marconi A2 (CINECA, Italia)** selama hampir satu tahun penuh (**14 Jan 2019 – 31 Des 2019**, interval 10 menit, total **50.573 titik waktu** per node):
1. **Suhu Udara Masuk (`Inlet_Air_Temp`)** — suhu udara dingin yang masuk ke sisi depan server.
2. **Suhu Udara Keluar (`Outlet_Air_Temp`)** — suhu udara panas yang keluar dari sisi belakang server.
3. **Konsumsi Daya (`Power_Consumption`)** — beban daya listrik (Watt) tiap node server.

### Untuk Apa Project Ini Dibangun?
Di operasional data center nyata, pemantauan suhu konvensional menghadapi dua masalah utama:
- **Alert Fatigue (Banjir Alarm Palsu):** Aturan batas statis (misalnya standar ASHRAE 27 °C) berbunyi terus-menerus pada fasilitas yang secara normal beroperasi lebih hangat, sehingga operator cenderung mengabaikan alarm.
- **Silent Failure (Anomali Halus yang Lolos):** Gangguan seperti kipas melemah, hambatan aliran udara (*airflow blockage*), *hot-air recirculation*, atau *CRAC degradation* sering kali belum menembus ambang batas kritis global, padahal sudah menyimpang jauh dari pola normal node tersebut.

**Tujuan ThermalGuard:**
1. Memahami perilaku fisika & statistik termal data center secara menyeluruh (spasial, vertikal, temporal, dan hubungan daya $\leftrightarrow \Delta T$).
2. Membangun **3 lapisan deteksi anomali** secara bertahap:
   - **Layer 1 — Rule Layer Terkalibrasi:** *Rate of Change* (RoC) berbasis ASHRAE TC 9.9, $\Delta T = T_{\text{out}} - T_{\text{in}}$, dan deviasi adaptif per node.
   - **Layer 2 — Machine Learning Klasik (Isolation Forest):** menangkap kombinasi fitur multivariat yang tidak wajar secara non-linear (misal daya normal/rendah tetapi $\Delta T$ melonjak).
   - **Layer 3 — Deep Learning (LSTM Autoencoder / Forecasting):** menangkap degradasi lambat dan inersia termal (*temporal lag*).
3. Menyajikan hasil akhir sebagai layanan skor API (**FastAPI**) + dashboard heatmap rack (**Next.js**) lengkap dengan *telemetry simulator* untuk demo skenario kegagalan termal.

---

## 2. Kesimpulan Hasil Pembedahan Data (EDA)

Seluruh angka di bawah ini dihitung langsung dari data mentah di [notebooks/01_bedah_inlet.ipynb](notebooks/01_bedah_inlet.ipynb) dan [notebooks/02_bedah_outlet_power.ipynb](notebooks/02_bedah_outlet_power.ipynb).

### Fase 1 — Bedah `Inlet_Air_Temp` (3.312 Node, 46 Rack)
- **Integritas Data Sempurna:** Format *wide* (**50.573 baris × 3.313 kolom** = 1 kolom `index` + 3.312 node `r065c01s01`–`r110c18s04`), interval tepat **10 menit**, **0 celah waktu** (`> 10 menit`), dan **0 `NaN`** di seluruh gedung.
- **Ambang Statis ASHRAE Tidak Layak Pakai Langsung:** Pada node sampel `r065c01s01` ($\mu = 30{,}98\text{ °C}$, median $= 31{,}0\text{ °C}$, $\sigma = 2{,}48\text{ °C}$), batas ASHRAE **27 °C** berada di **persentil ke-5 ($x_5 = 27{,}0\text{ °C}$)** — artinya batas statis ini akan memicu alarm di **95% waktu**.
- **Ketimpangan Suhu Normal Sangat Lebar (~18 °C Antar-Node):**
  - Rata-rata global $\mu = 33{,}48\text{ °C}$ ($\sigma_{\text{antar-node}} = 2{,}94\text{ °C}$), merentang dari **`25,17 °C`** (`r079c02s03`) hingga **`43,12 °C`** (`r077c18s04`).
  - Dalam satu rack (`r065`, 72 node) saja, sebaran rata-ratanya mencapai **`8,7 °C`** (`28,29 °C` hingga `37,01 °C`).
  - Antar-rack (46 rack): terpanas di `r072` (`35,63 °C`), `r071` (`35,21 °C`), `r076` (`35,20 °C`); terdingin di `r067` (`30,67 °C`), `r066` (`30,83 °C`).
- **Stratifikasi Vertikal Global (Chassis 1 $\rightarrow$ 18):** Suhu inlet naik konsisten dari bagian bawah (**`28,85–29,65 °C`** di c01–c03) hingga bagian atas (**`36,92 °C`** di c18) — selisih **~8 °C**.
- **Pola Temporal & *Regime Shift* (Rack 065):**
  - Siklus harian hampir datar total (selisih jam terdingin vs terpanas hanya **`0,16 °C`** — operasi superkomputer 24/7).
  - Terdapat ***regime shift* bulanan:** Jan–Okt stabil di `31,0–31,8 °C`, Juni mengalami fluktuasi lebar (`22,1–40,1 °C`), lalu **Nov–Des naik ke `33,54–35,00 °C` (+3,5 °C)**.

### Fase 2 — Bedah `Outlet_Air_Temp`, `Power_Consumption`, & Fisika Termal (Rack 065)
- **Keselarasan 3 Dataset 100% Identik:** Ketiga file (`inlet`, `outlet`, `power`) memiliki 3.313 kolom dan 50.573 timestamp yang persis sama, dengan **0 `NaN`** di Rack 065.
- **Profil Sinyal Rack 065:**
  - `Inlet`: `19,00 – 44,00 °C` (rata-rata `32,06 °C`)
  - `Outlet`: `26,23 – 63,23 °C` (rata-rata `40,21 °C`)
  - `Power`: `0,00 – 430,10 W` (rata-rata `234,50 W`; terdapat titik `0 W` sehingga rasio terhadap $P$ wajib menghindari pembagian nol)
  - $\Delta T = T_{\text{out}} - T_{\text{in}}$: rata-rata **`8,15 °C`** (`-2,96 °C` s/d `23,07 °C`).
- **Kasus $\Delta T < 0$ (Hanya `0,05%` / 1.986 sel):** Terjadi saat beban komputasi ringan/rendah (rata-rata daya **`128,05 W`**, hampir setengah dari rata-rata normal **`234,56 W`** saat $\Delta T \ge 0$). Artinya $\Delta T$ sedikit negatif saat daya rendah adalah *noise* sensor / *recirculation* ringan, bukan kegagalan kritis — berbeda jika terjadi saat daya tinggi.
- **Memisahkan Efek Daya vs *Buoyancy* (Temuan Kunci Per Chassis):**
  - Chassis `2–6` beroperasi di daya rendah (**`141,5–148,5 W`**, $\Delta T \approx 5{,}0\text{–}5{,}8\text{ °C}$), sedangkan Chassis `7–18` melompat ~2× lipat (**`268,4–280,1 W`**, $\Delta T \approx 8{,}6\text{–}10{,}6\text{ °C}$).
  - Di dalam blok atas (`c07–c18`), daya relatif konstan (`~275 W`), **tetapi `inlet_mean` tetap naik dari `30,79 °C` (c07) ke `34,79 °C` (c12) dan `34,54 °C` (c18)** — membuktikan secara terpisah bahwa efek *buoyancy* (udara panas naik) benar-benar nyata di luar faktor beban daya.
- **Korelasi Spasial vs Temporal:**
  - **Spasial (antar-18 rata-rata chassis):** `r(delta_t, power) = 0,973`, `r(outlet, power) = 0,938`, `r(inlet, power) = 0,842` — membuktikan hukum kekekalan energi ($\Delta T \propto P$) secara rata-rata jangka panjang.
  - **Temporal (50.573 waktu di `r065c01s01`):** `r(power, outlet) = 0,6732`, `r(power, inlet) = 0,6111`, `r(power, delta_t) = 0,4899` — korelasi per-10-menit lebih rendah karena respons **kipas dinamis ($\dot{m}$ berubah-ubah)** dan **inersia termal (*lag*)**, yang menjadi alasan ilmiah penggunaan model non-linear (Isolation Forest) & sekuensial (LSTM).
- **Rate of Change (RoC) & Jebakan *Rolling Z-Score* (`r065c01s01`):**
  - `RoC 10m` merentang `-6,63 °C` hingga `+5,83 °C`, melewati batas setara ASHRAE (`|RoC| > 3,33 °C`) hanya **23 kali/tahun** (`|RoC 20m| > 5,0 °C`: **12 kali/tahun**) — sangat bersih untuk Rule Layer.
  - Perbandingan alarm `|z| > 3`: `Z-statis` = **15** (Desember: `0`) vs `Z-rolling` 24 jam mentah = **668** (Desember: `50`). Ketika suhu stabil selama 24 jam, $\sigma_{\text{roll}} \approx 0$ membuat fluktuasi normal kecil memicu *false alarm*. Solusinya pada pemodelan berikutnya: gunakan deviasi terhadap *rolling mean* ($T - \mu_{\text{roll}}$) atau *hybrid rolling z-score* dengan batas bawah $\sigma_{\min}$.

---

## 3. Hasil Pemodelan & Benchmark Deteksi Anomali (Fase 3 & Fase 4)

Seluruh model dievaluasi secara adil (*apples-to-apples*) pada node `r065c01s01` dengan **Time-Based Split** (**Train:** Jan–Okt 2019, `41.760` baris normal | **Test:** Nov–Des 2019, `8.743` baris) yang disuntikkan **3 skenario kegagalan DC Ops nyata** (total `78` titik anomali = `0,89%`):
- **`crac_failure` (36 step / 6 jam):** AC ruangan melemah pelan (`inlet`, `outlet`, dan rata-rata rack naik `+1 → +6 °C`).
- **`airflow_blockage` (36 step / 6 jam):** kipas macet / aliran udara tersumbat (`inlet` & `power` normal, `outlet` +8 °C).
- **`sensor_spike` (6 step / 1 jam):** lonjakan error sensor mendadak (`inlet` +7 °C).

### Papan Skor 6 Pendekatan (Data Ujian Identik)

| Model / Arsitektur | Precision | Recall | F1-Score | FAR | `crac_failure` | `airflow_blockage` | `sensor_spike` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Rule Layer (`Inlet`)** | `0,538` | `0,090` | `0,154` | **`0,07%`** | `2,8%` | `0,0%` | **`100,0%`** |
| **2. LSTM Autoencoder (36 step, CUDA)** | `0,099` | `0,346` | `0,153` | `2,86%` | `0,0%` | `58,3%` | **`100,0%`** |
| **3. LSTM Forecaster (Horizon 3h, CUDA)** | `0,148` | `0,397` | `0,216` | `2,07%` | `0,0%` | `69,4%` | **`100,0%`** |
| **4. Isolation Forest v1 (suhu mentah)** | `0,286` | `0,385` | `0,328` | `0,87%` | `0,0%` | `66,7%` | **`100,0%`** |
| **5. Isolation Forest v2 (fitur adaptif)** | `0,493` | `0,474` | `0,484` | `0,44%` | `0,0%` | **`86,1%`** | **`100,0%`** |
| **6. ThermalGuard Hybrid (Node IsoForest v2 + Rack CRAC Monitor)** | **`0,596`** | **`0,718`** | **`0,651`** | **`0,44%`** | **`52,8%`** | **`86,1%`** | **`100,0%`** |

### Temuan Kunci Pemodelan (Detail di [03_baseline_rule_isoforest.ipynb](notebooks/03_baseline_rule_isoforest.ipynb) & [04_lstm_autoencoder.ipynb](notebooks/04_lstm_autoencoder.ipynb))
- **Feature Engineering Adaptif Memotong *False Positive* 50%:** Error analysis pada Isolation Forest v1 mengungkap 50 dari 75 FP muncul di Desember akibat *regime shift* `+3,5 °C`. Mengganti suhu absolut dengan deviasi relatif 24 jam (`inlet_dev_24h`, `outlet_dev_24h`, `delta_t_dev_24h`) dan `roc_3h` menurunkan FP dari `75 → 38` (`FAR = 0,44%`) serta menaikkan F1 dari `0,328 → 0,484`.
- **Perbandingan Jujur Deep Learning vs ML Klasik (RTX 3050 CUDA):** `LSTM Forecaster` (memprediksi 3 jam ke depan tanpa "menyontek" frame sekarang) mengalahkan `LSTM Autoencoder` (`F1: 0,216` vs `0,153`), namun keduanya masih di bawah `Isolation Forest v2` (`0,484`) di level 1 node karena fluktuasi jadwal job HPC bersifat acak (*high irreducible noise*).
- **Terobosan Arsitektur Multi-Level (*Node + Rack*):** `CRAC Failure` selalu lolos di level 1 node karena tertelan *noise* individu (`std = 2,48 °C`). Dengan menambahkan **Rack CRAC Monitor** pada rata-rata 72 node (`rack_dev_24h > 3,06 °C`), *noise* acak saling menghapus sehingga **`crac_failure` melompat dari `0% → 52,8%` dengan `0` tambahan *False Positive*** — mendorong **ThermalGuard Hybrid** mencapai **`F1 = 0,651`** (>4× baseline Rule Layer) dan **100% deteksi pada level *event* (3/3 skenario)**!

---

## 4. Implikasi Langsung ke Desain Model ML

| Hasil Pembedahan Data | Keputusan Desain Engineering & ML |
| :--- | :--- |
| Rentang suhu normal antar-node ~18 °C | Normalisasi & *baseline* wajib **per node**, bukan ambang global |
| Stratifikasi vertikal (+8 °C) & beda antar-rack (~5 °C) | Parsing `rack`, `chassis`, `slot` dan selisih terhadap tetangga rack menjadi fitur wajib |
| *Regime shift* +3,5 °C di Nov–Des | Evaluasi wajib memakai **time-based train/test split** (hindari *data leakage*) & fitur deviasi adaptif 24 jam |
| Hubungan $P \leftrightarrow \Delta T$ non-linear & job HPC acak | **Isolation Forest v2** paling efektif & ringan untuk anomali lokal multivariat di level node |
| Anomali fasilitas (`CRAC Failure`) tenggelam di *noise* 1 node | Gunakan deteksi **multi-level (Node + Rack)** agar *noise* 72 node saling menghilangkan |

---

## 5. Struktur Repositori

```text
thermalguard-dc-anomaly-detection/
├── data/
│   └── raw/                               # Dataset Marconi A2 .csv.gz (di-ignore Git, ~1 GB)
├── notebooks/
│   ├── 01_bedah_inlet.ipynb               # Fase 1: EDA lengkap Inlet (1 node → 3.312 node + temporal)
│   ├── 02_bedah_outlet_power.ipynb        # Fase 2: EDA Outlet & Power, Delta-T, korelasi, RoC, rolling
│   ├── 03_baseline_rule_isoforest.ipynb   # Fase 3: Rule Layer vs Isolation Forest v1/v2 + error analysis
│   └── 04_lstm_autoencoder.ipynb          # Fase 4: LSTM Autoencoder & Forecaster (CUDA) + ThermalGuard Hybrid
├── ThermalGuard-README.md                 # Catatan perencanaan & diskusi arsitektur internal
├── requirements.txt                       # Dependensi Python (termasuk scikit-learn & PyTorch CUDA)
├── .gitignore
└── README.md
```

---

## 6. Cara Menjalankan Secara Lokal

1. **Clone repositori & aktifkan virtual environment:**
   ```bash
   git clone https://github.com/Malfrmnsyhh/thermalguard-dc-anomaly-detection.git
   cd thermalguard-dc-anomaly-detection
   python -m venv .venv
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   pip install --extra-index-url https://download.pytorch.org/whl/cu126 -r requirements.txt
   ```
2. **Unduh dataset mentah** dari Zenodo ([HazardNet / Marconi A2](https://zenodo.org/records/10050368), CC BY 4.0) dan letakkan ketiga file `.csv.gz` berikut di folder `data/raw/` (tidak perlu diekstrak):
   - `Marconi_A2_Inlet_Air_Temp.csv.gz`
   - `Marconi_A2_Outlet_Air_Temp.csv.gz`
   - `Marconi_A2_Power_Consumption.csv.gz`
3. **Buka notebook eksperimen** di Jupyter / VS Code (`notebooks/01` hingga `notebooks/04`) menggunakan kernel `.venv`.

---

## 7. Referensi & Lisensi Data

- **Dataset Utama:** HazardNet / Marconi A2 Thermal & Power Telemetry — [Zenodo DOI 10.5281/zenodo.10050368](https://zenodo.org/records/10050368) (Lisensi CC BY 4.0) · [GitHub HazardNet](https://github.com/MSKazemi/HazardNet).
- **Standar Acuan:** ASHRAE TC 9.9 Thermal Guidelines for Data Processing Environments (rekomendasi inlet 18–27 °C, laju perubahan suhu maks 5 °C/15 menit).

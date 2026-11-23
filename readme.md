# Klasifikasi Orientasi Jalur Karier Mahasiswa (PT Vinix Seven Aurum)

Repositori ini merupakan lampiran kode sumber, artefak model, dan prototipe aplikasi web dari **Laporan Proyek Akhir Magang** pada program **S1 Teknik Informatika, Fakultas Ilmu Komputer, Universitas Duta Bangsa Surakarta**.

* **Penyusun:** Faris Pratama Putra (NIM `230103163`)
* **Instansi Magang:** PT Vinix Seven Aurum (VINIX7) — Divisi Web & UI/UX Developer
* **Periode Magang:** 4 Agustus – 9 November 2026

## Ringkasan Proyek

Sistem ini memetakan orientasi jalur karier mahasiswa ke dalam empat kategori target (**`expand`**, **`stay`**, **`switch`**, dan **`unsure`**) berdasarkan 9 skor modul asesmen kompetensi (`M1`–`M9`) dan 4 atribut gaya kerja (`Work Style`, `Cognitive Style`, `Motivasi`, `Kultur Kerja`). Pemodelan menggunakan algoritma **XGBoost Classifier** dalam *pipeline* Scikit-Learn yang mengikuti kerangka kerja **CRISP-DM** bebas *data leakage*, dilengkapi interpretabilitas **SHAP**, serta diimplementasikan dalam antarmuka web interaktif berbasis **Streamlit**.

## Ringkasan Dataset & Tantangan Data

* **Sumber Data:** `Data Vinix7.xlsx` (`2.975` baris, `13` fitur input mentah, `0` *missing value* pada fitur `X`, menjadi `26` fitur setelah `OneHotEncoder(drop=None)`).
* **Pembagian Data (Stratified Split 80:20, `random_state=42`):**
  * **Training Set:** `2.380` sampel (digunakan untuk 5-Fold Stratified CV dan pemilihan strategi terbaik).
  * **Hold-Out Test Set Murni:** `595` sampel (disimpan terpisah dan hanya disentuh 1 kali untuk evaluasi akhir).
* **Ketimpangan Kelas (*Class Imbalance*) & Tumpang Tindih Skor:**

| Kelas Target | Jumlah Data | Proporsi | Rata-Rata Total Skor M1–M9 | Bobot Referensi |
| :--- | :---: | :---: | :---: | :---: |
| `expand` | 1.776 | 59,70% | 68,71 | 0,4187x |
| `stay` | 435 | 14,62% | 68,86 | 1,7098x |
| `switch` | 410 | 13,78% | 68,41 | 1,8140x |
| `unsure` | 354 | 11,90% | 63,17 | 2,1025x |

## Ringkasan Metodologi (CRISP-DM Bebas *Data Leakage*)

1. **Prapemrosesan dalam `Pipeline`:** Menggabungkan `SimpleImputer` (median untuk numerik, modus untuk kategorikal) dan `OneHotEncoder(drop=None, handle_unknown="ignore")` untuk mempertahankan seluruh kategori pada pemecahan simpul pohon XGBoost.
2. **Validasi Silang Bebas *Data Leakage*:** Penanganan *class imbalance* (*Balanced Class Weight*, *Random Oversampling*, dan *Random Undersampling*) diterapkan ketat **di dalam setiap *training fold*** 5-Fold Stratified CV, sementara *validation fold* tetap dipertahankan pada distribusi asli.
3. **Optimasi Hyperparameter:** Menggunakan `RandomizedSearchCV` dengan metrik evaluasi utama **`f1_macro`** (untuk menghindari *Accuracy Paradox*) pada 9 hyperparameter XGBoost (`n_estimators=200`, `learning_rate=0.1`, `max_depth=6`, `min_child_weight=3`, `subsample=0.7`, `colsample_bytree=0.9`, `gamma=0.0`, `reg_alpha=0.5`, `reg_lambda=3.0`).
4. **Interpretabilitas & Deployment:** Analisis kontribusi fitur menggunakan `TreeExplainer` (SHAP) dan ekspor *pipeline* terlatih ke `model_pipeline_vinix7.pkl` serta `xgboost_model_vinix7.json`.

## Hasil Evaluasi Model

### Perbandingan 5-Fold Stratified CV (Training Set — 2.380 Sampel)

| Model / Strategi (In-Fold CV) | CV Accuracy | CV F1-Macro | CV F1-Weighted |
| :--- | :---: | :---: | :---: |
| Dummy Classifier (`most_frequent`) | 59,71% | 18,69% (±0,02%) | 44,64% |
| XGBoost Baseline (Tanpa Penanganan) | 59,41% | 23,88% (±0,80%) | 47,27% |
| **XGBoost Tuned + Balanced Class Weight (Terpilih)** | **45,92%** | **34,42% (±2,18%)** | **46,76%** |
| XGBoost Tuned + Random Oversampling (In-Fold CV) | 41,93% | 33,55% (±1,85%) | 44,02% |
| XGBoost Tuned + Random Undersampling (In-Fold CV) | 37,02% | 32,43% (±1,63%) | 39,54% |

### Evaluasi Akhir pada Hold-Out Test Set Murni (595 Sampel)

* **Hold-Out Test F1-Macro:** **31,73%** (`+13,04` poin persentase dibanding Dummy `18,68%`; selisih CV vs Test `-2,70` poin persentase).
* **Hold-Out Test Accuracy:** **42,86%** (Referensi Dummy: `59,66%`) | **Test F1-Weighted:** **43,87%**.

| Kelas / Rata-Rata | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `expand` | 0,6137 | 0,5549 | 0,5828 | 355 |
| `stay` | 0,1979 | 0,2184 | 0,2077 | 87 |
| `switch` | 0,1771 | 0,2073 | 0,1910 | 82 |
| `unsure` | 0,2683 | 0,3099 | 0,2876 | 71 |
| **Macro Avg** | **0,3142** | **0,3226** | **0,3173** | **595** |
| **Weighted Avg** | **0,4515** | **0,4286** | **0,4387** | **595** |

### Ringkasan Fitur Paling Berpengaruh (SHAP)

Lima fitur teratas berdasarkan rata-rata nilai absolut SHAP (`Global |SHAP|`) pada model final:
1. **Skor M3 (Industry):** `0,2090` (tertinggi pada kelas `unsure`: `0,3299`)
2. **Skor M2 (Skills):** `0,1780` (tertinggi pada kelas `switch`: `0,2871`)
3. **Skor M4 (Interest):** `0,1771` (tertinggi pada kelas `unsure`: `0,2477`)
4. **Skor M7 (Branding):** `0,1766` (tertinggi pada kelas `unsure`: `0,2518`)
5. **Skor M1 (Background):** `0,1493`

> **Catatan Validitas Interpretasi SHAP:** Meskipun metodologi evaluasi bebas *data leakage* dan mengungguli *baseline* Dummy, daya pisah antar kelas masih terbatas karena rata-rata skor `M1`–`M9` antar kelas `expand`, `stay`, dan `switch` sangat berhimpitan. Oleh karena itu, nilai SHAP hanya menggambarkan pola keputusan internal model dan belum dapat dijadikan kesimpulan kausal mutlak.

## Struktur Repositori

```text
.
├── visualisasi.py                   # Pipeline pelatihan, 5-Fold CV, evaluasi hold-out, SHAP, & ekspor model
├── app_demo.py                      # Aplikasi web interaktif berbasis Streamlit
├── demo_prediksi.py                 # Skrip demo inferensi berbasis terminal (CLI)
├── model_pipeline_vinix7.pkl        # Bundel pipeline terlatih (siap inferensi)
├── xgboost_model_vinix7.json        # Model XGBoost native dalam format JSON
├── confusion_matrix_vinix7.png      # Visualisasi Confusion Matrix pada Hold-Out Test Set
├── shap_summary_bar_vinix7.png      # Visualisasi SHAP Summary Bar per kelas
├── shap_beeswarm_expand_vinix7.png  # Visualisasi SHAP Beeswarm untuk kelas expand
├── requirements.txt                 # Daftar pustaka Python yang dibutuhkan
├── .gitignore                       # Daftar file/folder yang dikecualikan dari Git
└── README.md                        # Dokumentasi proyek
```

## Cara Instalasi & Menjalankan Aplikasi

### 1. Instalasi Dependensi

Pastikan Python 3.9+ telah terpasang, lalu jalankan perintah berikut di terminal (PowerShell / Command Prompt):

```bash
pip install -r requirements.txt
```

### 2. Menjalankan Aplikasi Web Interaktif (Streamlit)

Pastikan file `model_pipeline_vinix7.pkl` berada di folder yang sama dengan `app_demo.py`, lalu jalankan:

```bash
python -m streamlit run app_demo.py
```

Aplikasi akan terbuka otomatis di browser pada alamat `http://localhost:8501`.

### 3. Menjalankan Demo CLI atau Melatih Ulang Model (Opsional)

* **Demo prediksi via terminal:**
  ```bash
  python demo_prediksi.py
  ```
* **Melatih ulang seluruh *pipeline* dan menghasilkan grafik evaluasi:** *(membutuhkan file `Data Vinix7.xlsx` di folder proyek)*
  ```bash
  python visualisasi.py
  ```

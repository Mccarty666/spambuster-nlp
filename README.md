# SpamBuster: Klasifikasi Pesan Singkat (SMS) Spam Berbahasa Indonesia

Prototipe sistem deteksi SMS Spam berbahasa Indonesia menggunakan arsitektur *Transformer* (**IndoBERT**), dilengkapi dengan antarmuka **REST API (FastAPI)**, integrasi **Telegram Bot API**, eksplorasi data visual (**Wordcloud**), serta dasbor web interaktif (**Streamlit**).

Proyek ini dikembangkan untuk memenuhi tugas akhir mata kuliah *Natural Language Processing* (NLP) di Program Studi Informatika, Universitas Pembangunan Jaya.

---

## Spesifikasi & Fitur Utama

* **Tema:** Klasifikasi Teks & Keamanan Siber (*Text Classification & Cybersecurity*)
* **Model Utama:** *Fine-Tuned* IndoBERT (`indobenchmark/indobert-base-p1`) menggunakan PyTorch dan Hugging Face Transformers
* **Model Pembanding (Baseline):** Multinomial Naive Bayes, Logistic Regression, dan Support Vector Machine (LinearSVC) dengan ekstraksi fitur TF-IDF
* **Antarmuka API:** FastAPI dengan dokumentasi interaktif otomatis (Swagger UI) & Telegram Bot API untuk pengujian pesan jarak jauh
* **Visualisasi Data:** Pemetaan kata kunci dominan (*Trending Topic*) modus penipuan dan pesan normal menggunakan Wordcloud
* **Antarmuka Pengguna:** Aplikasi web interaktif berbasis Streamlit untuk inferensi *real-time* dan perbandingan metrik evaluasi

---

## Struktur Direktori Proyek

```text
spambuster-nlp/
├── data/
│   └── dataset_sms_spam_v1.csv      # Dataset SMS Spam & Ham Bahasa Indonesia
├── models/                          # Direktori penyimpanan bobot model hasil fine-tuning (diabaikan Git)
├── outputs/
│   ├── eda_summary.json             # Statistik distribusi dataset & daftar kata kunci teratas
│   ├── wordcloud_spam.png           # Visualisasi Wordcloud kategori SMS Spam
│   ├── wordcloud_ham.png            # Visualisasi Wordcloud kategori SMS Normal (Ham)
│   ├── baseline_metrics.json        # Hasil evaluasi model Machine Learning konvensional
│   └── indobert_metrics.json        # Hasil evaluasi model Fine-Tuned IndoBERT
├── src/
│   ├── __init__.py
│   ├── preprocessing.py             # Case folding, cleaning, & normalisasi kata slang
│   ├── eda_wordcloud.py             # Pembuatan grafik Wordcloud & ringkasan eksplorasi data
│   ├── train_baseline.py            # Pelatihan & pengujian model pembanding (NB, LR, SVM)
│   ├── train_indobert.py            # Pipeline fine-tuning model IndoBERT
│   └── inference.py                 # Engine inferensi & perhitungan latensi prediksi
├── api.py                           # Server REST API menggunakan FastAPI
├── bot.py                           # Layanan integrasi Telegram Bot API
├── app.py                           # Aplikasi antarmuka web interaktif Streamlit
├── .env                             # Variabel lingkungan / token API (diabaikan Git)
├── .gitignore                       # Daftar file/folder yang dikecualikan dari repositori
├── README.md                        # Dokumentasi proyek
└── requirements.txt                 # Daftar pustaka Python yang dibutuhkan
```

---

## Prasyarat Sistem

* **Python:** Versi 3.10 – 3.13 (64-bit)
* **Perangkat Keras (Disarankan):** GPU NVIDIA dengan dukungan CUDA untuk mempercepat proses *fine-tuning* IndoBERT (sistem tetap dapat berjalan menggunakan CPU secara otomatis jika GPU tidak tersedia)

---

## Panduan Instalasi & Konfigurasi

1. **Clone Repositori**
   ```bash
   git clone https://github.com/Mccarty666/spambuster-nlp.git
   cd spambuster-nlp
   ```

2. **Buat dan Aktifkan Virtual Environment**
   * **Windows (PowerShell):**
     ```powershell
     python -m venv venv
     .\venv\Scripts\activate
     ```
   * **Linux / macOS:**
     ```bash
     python3 -m venv venv
     source venv/bin/activate
     ```

3. **Instal PyTorch & Dependensi Proyek**
   * Untuk pengguna GPU NVIDIA (CUDA 12.8+):
     ```bash
     pip install torch --index-url https://download.pytorch.org/whl/cu128
     ```
   * Untuk pengguna CPU saja:
     ```bash
     pip install torch
     ```
   * Instal seluruh pustaka pendukung:
     ```bash
     pip install -r requirements.txt
     ```

4. **Konfigurasi Environment Variables (Opsional untuk Bot Telegram)**
   Buat file `.env` pada folder utama (*root*) dan tambahkan token bot dari `@BotFather`:
   ```env
   TELEGRAM_BOT_TOKEN=masukkan_token_bot_telegram_anda_disini
   ```

---

## Urutan Eksekusi Pipeline

Pastikan dataset `dataset_sms_spam_v1.csv` sudah tersedia di dalam folder `data/`, lalu jalankan skrip berikut secara berurutan dari direktori utama proyek:

1. **Eksplorasi Data & Pembuatan Wordcloud**
   ```bash
   python -m src.eda_wordcloud
   ```

2. **Pelatihan Model Pembanding (Baseline Machine Learning)**
   ```bash
   python -m src.train_baseline
   ```

3. **Fine-Tuning Model IndoBERT**
   ```bash
   python -m src.train_indobert
   ```

4. **Generate Evaluasi Charts (Opsional)**
   ```bash
   python src/generate_charts.py
   ```
   Menghasilkan visualisasi metrik di folder `outputs/`.

---

## Menjalankan Aplikasi Prototipe

Setelah model selesai dilatih dan tersimpan di `models/indobert_spam/`, buka terminal terpisah untuk masing-masing layanan berikut:

1. **Menjalankan FastAPI Server (Terminal 1)**
   ```bash
   uvicorn api:app --reload
   ```
   Dokumentasi interaktif API (Swagger UI) dapat diakses melalui browser di `http://127.0.0.1:8000/docs`.

2. **Menjalankan Aplikasi Web Streamlit (Terminal 2)**
   ```bash
   streamlit run app.py
   ```
   Antarmuka web akan terbuka secara otomatis di `http://localhost:8501`.

3. **Menjalankan Telegram Bot (Terminal 3 - Opsional)**
   ```bash
   python bot.py
   ```

---

## Tim Pengembang

* **Riandra Fajar Putra Pratama** (2024071007)
* **Reezqee Rascal Gultom** (2024071021)

Program Studi Informatika — **Universitas Pembangunan Jaya**# Update log 1
# Update log 2
# Update log 3
# Update log 4

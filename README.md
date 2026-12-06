# 🤖 Backend Chatbot Layanan Informasi Resmi — SMA Negeri 1 Geyer

Sistem **Backend API Chatbot AI** untuk layanan informasi sekolah **SMA Negeri 1 Geyer** berbasis **RAG (*Retrieval-Augmented Generation*)**.

Sistem ini dirancang khusus agar **ringan, cepat, hemat biaya/token, anti-mengarang (*anti-halusinasi*)**, serta mudah dihubungkan ke **Website Sekolah** maupun **WhatsApp Cloud API**.

---

## 📖 Penjelasan Sederhana (Untuk Orang Awam)

### Apa bedanya Chatbot ini dengan AI biasa (seperti ChatGPT)?
- **AI biasa** menjawab berdasarkan hafalan internet secara umum, sehingga sering **mengarang jawaban** jika ditanya aturan spesifik sekolah (misal jadwal seragam atau syarat kenaikan kelas SMA Negeri 1 Geyer).
- **Chatbot RAG ini** bekerja seperti **"Asisten Tata Usaha yang memegang map berisi dokumen resmi sekolah"**:
  1. Saat siswa atau orang tua bertanya, sistem **mencari dulu jawaban pastinya di dalam dokumen resmi sekolah** (file PDF/teks tentang Profil, PPDB, Kurikulum, Kesiswaan, dan Layanan TU).
  2. AI **hanya diperbolehkan menjawab berdasarkan isi dokumen resmi tersebut**.
  3. Jika informasinya memang tidak tertulis di dokumen sekolah, bot **tidak akan mengarang**—melainkan langsung meminta maaf dengan sopan dan mengarahkan pengguna menghubungi staf **Tata Usaha (TU)** sekolah.

---

## ⚙️ Bagaimana Cara Kerja Sistem Ini?

Sistem terbagi menjadi **2 tahap utama**:

### Tahap 1: Memasukkan & Mempelajari Dokumen Sekolah (`ingest.py`)
```text
[File PDF / TXT Sekolah di folder data/]
        │
        ▼
1. Pembersihan Teks (hapus spasi & karakter aneh)
        │
        ▼
2. Pemotongan Teks (Chunking: tiap 1.000 huruf, tumpang tindih 200 huruf)
        │
        ▼
3. Pengubahan Teks jadi Angka Vektor (Model AI Ringan ONNX)
        │
        ▼
[Tersimpan rapi di Database Lokal: chroma_db/]
```

### Tahap 2: Menjawab Pertanyaan Pengguna (`main.py` & `rag_service.py`)
```text
[Pertanyaan Siswa / Orang Tua dari Web atau WhatsApp]
        │
        ▼
1. Cek Anti-Spam (Rate Limiter) & Cek Memori Cache (kalau pernah ditanya -> langsung jawab <10 ms!)
        │
        ▼
2. Jika percakapan bersambung ("Bayar nggak?") -> Otomatis dilengkapi konteksnya ("Apakah PPDB bayar?")
        │
        ▼
3. Hybrid Search: Cari 3 potongan dokumen paling cocok (Gabungan Makna Vector + Kata Kunci/Singkatan BM25)
        │
        ├── Jika tidak ada dokumen yang cocok ──► Langsung arahkan ke Tata Usaha (hemat kuota AI!)
        │
        ▼ (Jika ada dokumen yang cocok)
4. Kirim 3 potongan dokumen + pertanyaan ke AI Groq (openai/gpt-oss-20b) dengan aturan ketat
        │
        ▼
[Jawaban Resmi + Daftar Dokumen Sumber + Tersimpan ke Laporan Analitik Sekolah]
```

---

## ✨ Fitur Utama & Manfaatnya untuk Sekolah

| Fitur | Manfaat Nyata (Bahasa Sederhana) |
| :--- | :--- |
| **Ringan & Cepat (FastEmbed ONNX)** | Tidak butuh komputer mahal atau kartu grafis (GPU). Pemakaian RAM hemat (~300–400 MB) dan proses membaca dokumen selesai dalam hitungan detik. |
| **Hybrid Search (Makna + Kata Kunci)** | Paham bahasa santai (*"aturan baju hari Jumat"*) **sekaligus** presisi menangkap singkatan/kode resmi sekolah (*NPSN, PPDB, SNBP, PIP, KKTP, SPTJM*) secara otomatis tanpa perlu input kamus manual. |
| **Anti-Halusinasi & Hemat Kuota** | Jika ada orang iseng bertanya di luar topik sekolah (*"resep nasi goreng"*), sistem langsung menolak tanpa memanggil AI berbayar/Groq—menghemat kuota token. |
| **Response Cache (Memori Cepat)** | Pertanyaan yang sering diulang-ulang saat jam sibuk (misal musim PPDB) langsung dijawab dalam **1–5 milidetik**. |
| **Obrolan Nyambung (Multi-Turn Memory)** | Pengguna bisa bertanya lanjutan secara alami (*"Jadwal PPDB kapan?"* → *"Bayar nggak?"*) dan bot tetap nyambung. |
| **Upload PDF Tanpa Koding (Admin API)** | Staf TU/Admin bisa mengunggah PDF pengumuman baru lewat API/web admin dan otak bot langsung ter-update otomatis **tanpa perlu restart server**. |
| **Laporan Analitik Pertanyaan** | Sekolah bisa melihat pertanyaan apa yang paling sering ditanyakan dan **pertanyaan mana yang belum bisa dijawab bot** (sebagai bahan melengkapi dokumen). Identitas pengguna otomatis disamarkan demi privasi. |
| **Siap Website & WhatsApp + Anti-Spam** | CORS sudah aktif untuk frontend web, kerangka Webhook WhatsApp sudah bekerja secara asinkron (*BackgroundTasks*), dan dilengkapi pembatas spam (*Rate Limiting*). |

---

## 📁 Struktur Folder & Fungsi Setiap File

```text
chatbot/
├── data/                         # Tempat menyimpan file dokumen resmi sekolah (.pdf atau .txt)
│   ├── info_sman1_geyer.txt      # (Simulasi) Profil sekolah, jadwal PPDB, seragam, kenaikan kelas
│   ├── kurikulum_ujian_snbt.txt  # (Simulasi) Jam belajar, mapel Fase F, kelulusan, kuota SNBP
│   ├── kesiswaan_beasiswa_ekskul.txt # (Simulasi) Beasiswa PIP, jadwal ekskul, poin pelanggaran
│   └── kehumasan_layanan_tu.txt  # (Simulasi) Legalisir ijazah, mutasi, ijazah hilang, layanan TU
├── ingest.py                     # Script untuk membaca dokumen di folder data/ dan menyimpannya ke database
├── rag_service.py                # Otak utama AI: Hybrid Search, Threshold, Cache, Memori Obrolan, Rate Limit
├── analytics.py                  # Pencatat statistik & laporan pertanyaan pengguna (database SQLite)
├── main.py                       # Server Backend API (FastAPI) penghubung ke Web, Admin, dan WhatsApp
├── requirements.txt              # Daftar library/alat tambahan Python yang dibutuhkan
├── .env.example                  # Contoh file pengaturan (API Key, batas spam, dll.)
├── .gitignore                    # Daftar file rahasia/sementara yang dilarang ikut naik ke GitHub
└── README.md                     # Panduan dokumentasi proyek ini
```

> **Catatan:** Folder `chroma_db/` (database vektor), `.model_cache/` (cache model AI), dan `logs/` (laporan SQLite) akan **terbuat otomatis** saat program dijalankan di komputer Anda.

---

## 🛠️ Panduan Instalasi & Menjalankan di Laptop (Pemula / Windows)

### Prasyarat
1. **Python 3.10 – 3.12** sudah terinstal di komputer Anda ([download di python.org](https://www.python.org/downloads/) — centang *"Add Python to PATH"* saat install).
2. **Groq API Key (Gratis, tanpa kartu kredit):**
   - Buka [https://console.groq.com](https://console.groq.com) dan login pakai akun Google/GitHub.
   - Masuk menu **API Keys** → klik **Create API Key** → salin kodenya (berawalan `gsk_...`).

---

### Langkah-Langkah Menjalankan (Gunakan Command Prompt / `cmd`)

Buka folder proyek ini di **Command Prompt (`cmd`)**, lalu jalankan perintah berikut **satu per satu**:

#### 1. Buat & Aktifkan Ruang Kerja Python (Virtual Environment)
Agar instalasi proyek ini rapi dan tidak bercampur dengan program lain di laptop:
```cmd
python -m venv .venv
.venv\Scripts\activate
```
*(Tanda berhasil: di sisi paling kiri terminal akan muncul tulisan `(.venv)`.)*

> **Jika memakai PowerShell** (bukan `cmd`), aktifkan dengan: `.\.venv\Scripts\Activate.ps1`

#### 2. Install Semua Library yang Dibutuhkan
```cmd
pip install -r requirements.txt
```
Tunggu hingga selesai (±250–300 MB, tidak perlu install PyTorch yang berat).

#### 3. Buat File Pengaturan `.env` dan Isi API Key Groq
```cmd
copy .env.example .env
notepad .env
```
Di jendela Notepad yang terbuka, ganti baris `GROQ_API_KEY` dengan kunci yang Anda salin dari Groq tadi:
```env
GROQ_API_KEY=gsk_tempel_kode_groq_anda_disini
```
Tekan **`Ctrl + S`** untuk menyimpan, lalu tutup Notepad.

#### 4. Masukkan Data Sekolah ke Database (Ingestion)
```cmd
python ingest.py
```
*(Saat pertama kali dijalankan, sistem akan mengunduh model bahasa ringan ±220 MB satu kali saja ke `.model_cache/`. Setelah itu proses selesai dalam 1–2 detik!)*

#### 5. Nyalakan Server Backend Chatbot
```cmd
uvicorn main:app --reload
```
Jika muncul tulisan `RAG LCEL Service siap!` dan `Uvicorn running on http://127.0.0.1:8000`, artinya **server sudah hidup!**

#### 6. Uji Coba Langsung di Browser (Tanpa Aplikasi Tambahan)
Buka browser lalu kunjungi halaman dokumentasi interaktif (Swagger UI):
👉 **http://127.0.0.1:8000/docs**

Klik **`POST /api/chat`** → klik **`Try it out`** → masukkan pertanyaan → klik **`Execute`**.

---

## 🔌 Daftar Endpoint API (Untuk Tim Frontend & Admin)

Base URL lokal: `http://127.0.0.1:8000`

### 1. Cek Kesehatan Sistem
- **`GET /health`** — Menampilkan status server, jumlah potongan dokumen yang termuat, status Hybrid Search, jumlah cache, dan sesi aktif.

### 2. Chat Pengguna (Utama)
- **`POST /api/chat`**
  - **Request Body (JSON):**
    ```json
    {
      "question": "Apa seragam hari Jumat dan minimal kehadiran naik kelas?",
      "session_id": "user-web-01"
    }
    ```
    *(Field `session_id` bersifat **opsional**. Isi dengan ID unik per pengguna jika ingin obrolan bersambung/multi-turn.)*
  - **Response (JSON):**
    ```json
    {
      "question": "Apa seragam hari Jumat dan minimal kehadiran naik kelas?",
      "standalone_question": "Apa seragam hari Jumat dan minimal kehadiran naik kelas?",
      "answer": "Pada hari Jumat peserta didik mengenakan Seragam Pramuka Lengkap... Minimal kehadiran untuk naik kelas adalah 90%...",
      "sources": [
        {
          "source": "info_sman1_geyer.txt",
          "page": 1,
          "chunk_id": 6,
          "similarity_score": 0.6421,
          "bm25_score": 8.152,
          "snippet": "4. Hari Jumat: Seragam Pramuka Lengkap..."
        }
      ],
      "top_similarity": 0.6421,
      "matched_context": true,
      "cached": false,
      "fallback_triggered": false,
      "latency_ms": 842,
      "session_id": "user-web-01"
    }
    ```
- **`DELETE /api/chat/session/{session_id}`** — Menghapus riwayat percakapan (cocok untuk tombol *"Obrolan Baru / Reset Chat"* di frontend).

### 3. Endpoint Admin (Wajib Header `X-API-Key`)
Gunakan header `X-API-Key` sesuai nilai `ADMIN_API_KEY` di `.env` (default: `sman1geyer_admin_secret_key`).

| Method & Endpoint | Fungsi |
| :--- | :--- |
| `GET /api/admin/documents` | Melihat daftar seluruh file `.pdf` / `.txt` di folder `data/`. |
| `POST /api/admin/upload` | Mengunggah file `.pdf` / `.txt` baru + otomatis memperbarui database (`auto_reingest=true`) tanpa restart server. |
| `POST /api/admin/reingest` | Memicu pembaruan indeks ChromaDB & BM25 serta mengosongkan cache secara manual. |
| `DELETE /api/admin/documents/{filename}` | Menghapus dokumen tertentu dari `data/` dan memperbarui indeks otomatis. |
| `GET /api/admin/analytics` | Mengambil laporan statistik (total pertanyaan, *cache hit rate*, rata-rata kecepatan, pertanyaan populer, dan daftar pertanyaan yang belum terjawab). |

### 4. Endpoint Webhook WhatsApp Cloud API (Meta)
| Method & Endpoint | Fungsi |
| :--- | :--- |
| `GET /webhook` | Verifikasi *Challenge Token* wajib saat mendaftarkan URL server di Meta App Dashboard. |
| `POST /webhook` | Menerima pesan masuk WhatsApp secara asinkron (*BackgroundTasks*), langsung membalas HTTP 200 ke Meta, dan meneruskan pesan ke RAG menggunakan nomor pengirim sebagai `session_id`. |

---

## 📄 Cara Mengganti Data Dummy dengan PDF Resmi Sekolah

Ada **2 cara mudah**:

1. **Cara Manual (Lewat Folder):**
   - Hapus file simulasi `.txt` di dalam folder `data/`, lalu masukkan file `.pdf` resmi sekolah (profil, kesiswaan, kurikulum, kehumasan).
   - Jalankan `python ingest.py`, lalu jalankan ulang server `uvicorn main:app --reload`.
2. **Cara Otomatis (Lewat API Admin — Tanpa Restart Server):**
   - Unggah PDF langsung melalui `POST /api/admin/upload` (bisa dari halaman `/docs` maupun dashboard admin web) dengan menyertakan `X-API-Key`.

---

## 🔧 Penjelasan Pengaturan di File `.env`

Seluruh perilaku sistem dapat disesuaikan di file `.env` tanpa perlu mengubah kode Python:

| Variabel | Default | Penjelasan Sederhana |
| :--- | :--- | :--- |
| `GROQ_API_KEY` | *(Wajib diisi)* | Kunci rahasia API dari [console.groq.com](https://console.groq.com). |
| `GROQ_MODEL_NAME` | `openai/gpt-oss-20b` | Model LLM Groq (dijalankan dengan `reasoning_effort="low"` agar cepat & hemat token). |
| `SIMILARITY_THRESHOLD` | `0.35` | Ambang batas kemiripan makna (0.0–1.0). Naikkan jika ingin lebih ketat, turunkan sedikit (misal `0.30`) jika terlalu sering menolak pertanyaan sah. |
| `BM25_MIN_SCORE` | `2.0` | Ambang batas kecocokan kata kunci/singkatan (Hybrid Search). |
| `CACHE_TTL_SECONDS` | `3600` | Lama penyimpanan jawaban di cache (dalam detik; 3600 = 1 jam). |
| `MAX_HISTORY_TURNS` | `3` | Jumlah pasang tanya-jawab terakhir yang diingat per pengguna. |
| `RATE_LIMIT_PER_MINUTE` | `20` | Batas maksimal pertanyaan per menit per pengguna (mencegah spam). |
| `ADMIN_API_KEY` | `sman1geyer_admin_secret_key` | Kata sandi rahasia untuk mengakses menu Admin (**wajib diganti** sebelum dipakai di server publik!). |
| `CORS_ORIGINS` | `*` | Daftar alamat website frontend yang diizinkan mengakses API (ganti ke domain resmi sekolah saat produksi). |

---

## 🔐 Catatan Keamanan Sebelum Hosting / Produksi
1. **Jangan pernah mengunggah file `.env`** ke GitHub (sudah diamankan oleh `.gitignore`).
2. **Ganti `ADMIN_API_KEY` dan `WHATSAPP_VERIFY_TOKEN`** dengan kata sandi acak yang panjang sebelum server dipasang online.
3. **Batasi `CORS_ORIGINS`** hanya ke alamat domain website resmi SMA Negeri 1 Geyer saat sudah live.
4. Untuk integrasi **WhatsApp Cloud API**, server wajib di-hosting pada alamat **HTTPS publik** (VPS Linux, Railway, atau Hugging Face Spaces).

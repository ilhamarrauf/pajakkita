# PajakKita — Asisten Pajak UMKM

Chatbot RAG (Retrieval-Augmented Generation) berbahasa Indonesia untuk menjawab pertanyaan pajak UMKM berdasarkan **dokumen resmi** (PP, PMK, panduan DJP), lengkap dengan sitasi pasal dan kalkulator PPh final 0,5%.

> Status: **tahap awal (setup)**. Fitur dibangun bertahap; lihat bagian Roadmap.

## Masalah

Pelaku UMKM orang pribadi di Indonesia sering bingung soal kewajiban PPh final 0,5%:
- Apakah omzet saya kena pajak?
- Berapa persen dan bagaimana hitungnya?
- Omzet Rp500 juta pertama apakah benar bebas pajak?
- Aturan mana yang berlaku sekarang?

Model AI umum menjawab dari "hafalan" yang bisa kedaluwarsa (misalnya masih mengacu aturan lama sebelum PP 20/2026). PajakKita menjawab **hanya berdasarkan dokumen resmi terbaru** yang dikumpulkan, dengan sitasi pasal, dan menghitung dengan kalkulator.

## Rencana Fitur

- [x] **Retrieval (RAG)** — cari paragraf/pasal relevan dari dokumen resmi
- [x] **Chain** — susun jawaban berdasarkan konteks + sitasi (nama aturan + pasal)
- [ ] **Memory** — ingat pertanyaan sebelumnya untuk follow-up
- [ ] **Tool kalkulator PPh final** — hitung 0,5% x (omzet - 500 juta) untuk OP; cek batas Rp4,8 M/tahun
- [x] **Guardrail** — prompt menolak jawaban di luar dokumen: "tidak ditemukan di dokumen"
- [x] **UI Streamlit** — chat + daftar sumber
- [ ] **Evaluasi** — 20 soal uji penuh (in-scope + out-of-scope), akurasi jawaban, ketepatan sitasi, perilaku menolak

## Sumber Data (rencana)

Dokumen resmi publik, disimpan dengan tanggal unduh & tanggal berlaku:
- PP 55/2022 (JDIH Kemenkeu/BPK)
- PP 20/2026 (perubahan PP 55/2022, JDIH/pajak.go.id)
- PMK 164/2023
- Panduan/artikel resmi `pajak.go.id`

> Aturan pajak bisa berubah. Jawaban PajakKita **bukan nasihat pajak pribadi**; selalu cek ke DJP/KPP atau konsultan pajak untuk keputusan resmi.

## Stack

- Python 3.14
- LangChain + `langchain-openai` (endpoint OpenAI-compatible Kenari: `https://kenari.id/v1`)
- Embedding: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` via `fastembed` (lokal, gratis; default) — bisa diganti `text-embedding-3-small` via Kenari lewat `EMBEDDING_BACKEND=kenari` (butuh saldo)
- Streamlit untuk UI
- Git / GitHub untuk kode

## Cara Menjalankan (tahap setup)

1. Pastikan `.env` sudah dibuat dari `.env.example`, lalu isi `KENARI_API_KEY` (key dari dashboard <https://kenari.id>; jangan pernah commit key ke GitHub).
2. Aktivasi virtual environment:
   - PowerShell: `.\.venv\Scripts\Activate.ps1`
   - CMD: `.venv\Scripts\activate.bat`
3. Tes koneksi:
   ```bash
   python src/check_connection.py
   ```

Kalau langkah [1/3] dan [2/3] mengeluarkan OK, koneksi LLM sudah siap untuk tahap berikutnya (retrieval).

## Cara Menjalankan Aplikasi

1. Bangun index dokumen (sekali saja; model embedding lokal ~220 MB akan diunduh otomatis ke `~/.cache/pajakkita_fastembed`):
   ```bash
   .venv\Scripts\python.exe src\retrieval.py
   ```
2. Jalankan UI Streamlit:
   ```bash
   .venv\Scripts\python.exe -m streamlit run src\app.py
   ```
3. Buka alamat lokal yang muncul di terminal (biasanya `http://localhost:8501`).
4. (Opsional) Cek kualitas retrieval saja tanpa LLM:
   ```bash
   .venv\Scripts\python.exe src\test_retrieval.py
   ```

## Struktur Folder

```
PajakKita/
├── README.md
├── requirements.txt
├── .gitignore
├── .env.example
├── data/raw/          # dokumen sumber (PDF/teks)
├── notebooks/         # eksperimen & evaluasi
├── src/
│   └── check_connection.py
├── report/            # laporan project
├── slides/            # slide presentasi
└── demo/              # video demo cadangan
```

## Roadmap

1. Setup repo + tes koneksi API (sekarang)
2. Kumpulkan & ekstrak dokumen pajak resmi + tulis soal uji
3. Bangun retrieval (chunking per pasal + embeddings + vector store)
4. Chain RAG + sitasi + UI Streamlit
5. Memory + guardrail
6. Tool kalkulator PPh + (opsional) agent
7. Evaluasi, README final, laporan, slide, demo

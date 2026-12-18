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

- [ ] **Retrieval (RAG)** — cari paragraf/pasal relevan dari dokumen resmi
- [ ] **Chain** — susun jawaban berdasarkan konteks + sitasi (nama aturan + pasal)
- [ ] **Memory** — ingat pertanyaan sebelumnya untuk follow-up
- [ ] **Tool kalkulator PPh final** — hitung 0,5% x (omzet - 500 juta) untuk OP; cek batas Rp4,8 M/tahun
- [ ] **Guardrail** — tolak jawaban di luar dokumen: "tidak ditemukan di dokumen"
- [ ] **UI Streamlit** — chat + daftar sumber
- [ ] **Evaluasi** — 20 soal uji (in-scope + out-of-scope), akurasi jawaban, ketepatan sitasi, perilaku menolak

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
- Embedding: `text-embedding-3-small` (via Kenari)
- Streamlit untuk UI (nanti)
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

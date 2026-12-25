# PajakKita — Asisten Pajak UMKM

Chatbot RAG (Retrieval-Augmented Generation) berbahasa Indonesia yang menjawab pertanyaan **PPh final UMKM 0,5%** hanya berdasarkan dokumen resmi — lengkap dengan sitasi pasal, memory percakapan, dan kalkulator pajak.

![Tampilan PajakKita](demo/ui_home_desktop.png)

## Masalah

Pelaku UMKM di Indonesia sering bingung soal kewajiban PPh final 0,5%: apakah omzet saya kena pajak, berapa hitungnya, aturan mana yang berlaku. Model AI umum menjawab dari "hafalan" yang bisa kedaluwarsa (misalnya masih memakai aturan sebelum PP 20/2026). PajakKita menjawab dari dokumen resmi terbaru, menyebut pasalnya, dan menghitung dengan kalkulator.

## Fitur

- **Retrieval hybrid (RAG)** — cosine similarity (embedding) + BM25 (kata kunci), digabung dengan RRF multi-query; 1 chunk per pasal + chunk tetangga untuk ayat lanjutan.
- **Sitasi pasal** — setiap jawaban menyebut `[PP 20/2026 Pasal 57]` dsb.; UI menampilkan teks sumber yang diambil.
- **Memory + query rewriting** — pertanyaan lanjutan ("kalau omzetnya Rp1 miliar?") ditulis ulang jadi pertanyaan mandiri dan dijawab dengan konteks riwayat.
- **Tool kalkulator PPh final** — LangChain tool `hitung_pph_final` (deterministik) untuk orang pribadi (pengurang Rp500 juta) & badan; LLM wajib memanggil tool, bukan menghitung di kepala.
- **Guardrail** — menjawab HANYA dari konteks; menolak sopan jika informasi tidak ada di dokumen.
- **Web UI custom** — FastAPI + HTML/CSS/JS (tema burgundy, responsif, markdown jawaban, panel sumber).
- **Evaluasi** — 20 soal uji (16 ber-sumber + 4 di luar dokumen).

## Arsitektur

```text
Browser (web/ HTML/CSS/JS)
   │  POST /api/ask {question, history}
   ▼
FastAPI (src/api.py)
   │
   ▼
Chain (src/chain.py)
   ├─ query rewriting (jika ada history)
   ├─ LocalRetriever (src/retrieval.py)
   │     ├─ multi-query expansion
   │     ├─ hybrid: cosine embedding + BM25
   │     ├─ RRF fusion, maks 1 chunk/pasal
   │     └─ neighbor chunk (ayat lanjutan)
   ├─ prompt anti-halusinasi + sitasi
   ├─ LLM (Claude Sonnet 5 via Kenari) + tool hitung_pph_final
   └─ jawaban + daftar sumber
```

## Hasil Evaluasi

**Retrieval (16 soal ber-sumber, 482 chunk):** Hit@1 50% · Hit@3 62.5% · Hit@5 93.8% · Hit@6 **100%** (dengan boost dokumen & RRF).

**End-to-end chain (20 soal, model Claude Sonnet 5):**

| Metrik | Hasil |
|---|---|
| Error | 0/20 |
| Jawaban in-scope menyertakan sitasi | 16/16 |
| Soal hitungan (Q11–Q15) angka benar | 5/5 |
| Soal di luar dokumen ditolak | 3/4 penuh, 1/4 (Q19) menjawab info historis + menegaskan tidak bisa memastikan kondisi saat ini |
| Rata-rata latency | ±14.7 detik |

Catatan: test set kecil (20 soal) dan dipakai untuk tuning, jadi angka ini adalah evaluasi awal, bukan klaim generalisasi.

## Teknologi

- Python 3.14, FastAPI, Uvicorn
- LangChain (`langchain-core`, `langchain-openai`)
- Embedding lokal: `fastembed` + `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (default lokal); bisa diganti `text-embedding-3-small` via Kenari (`EMBEDDING_BACKEND=kenari`, butuh saldo).
- LLM: `claude-sonnet-5` via [Kenari](https://kenari.id) (endpoint OpenAI-compatible).
- Retrieval: `rank-bm25` + numpy cosine.
- Frontend: HTML/CSS/JS custom + `marked` (markdown lokal di `web/vendor/`).

## Menjalankan Lokal

1. Buat & aktifkan venv, lalu install dependensi lokal:
   ```bash
   python -m venv .venv
   .venv\Scripts\python.exe -m pip install -r requirements-dev.txt
   ```
2. Salin `.env.example` → `.env`, isi `KENARI_API_KEY` (key `kn-...`). Default lokal memakai `EMBEDDING_BACKEND=local` (gratis).
3. Bangun index dokumen (sekali; model embedding lokal ~220 MB diunduh otomatis ke `~/.cache/pajakkita_fastembed`):
   ```bash
   .venv\Scripts\python.exe src\retrieval.py
   ```
4. Jalankan web:
   ```bash
   .venv\Scripts\python.exe -m uvicorn src.api:app --reload --port 8000
   ```
   Buka `http://127.0.0.1:8000`.
5. (Opsional) Evaluasi:
   ```bash
   .venv\Scripts\python.exe src\test_retrieval.py
   .venv\Scripts\python.exe src\evaluate_chain.py
   ```

Versi Streamlit lama masih ada di `src/app.py` (tidak dipakai untuk demo utama).

## Deploy (Vercel — gratis)

- Root project sudah menyediakan `main.py` (entrypoint FastAPI) dan `requirements.txt` ramping.
- Environment variables di Vercel:
  - `KENARI_API_KEY` (secret)
  - `KENARI_BASE_URL=https://kenari.id/v1`
  - `KENARI_MODEL=claude-sonnet-5`
  - `EMBEDDING_BACKEND=kenari`
  - `KENARI_EMBED_MODEL=text-embedding-3-small`
  - `CONTEXT_K=12`, `TOP_K=6`
- Penting: untuk mode `EMBEDDING_BACKEND=kenari`, index harus dibangun ulang dengan model embedding Kenari (`python src/retrieval.py --force`) dan folder `index/` ikut di-deploy. Endpoint embeddings Kenari dibayar dari saldo (tidak termasuk kuota paket chat).

## Struktur Folder

```
├── main.py                # entrypoint FastAPI untuk Vercel
├── requirements.txt       # dependensi runtime (ramping)
├── requirements-dev.txt   # tambahan untuk lokal
├── src/
│   ├── api.py             # FastAPI endpoints + serve web/
│   ├── chain.py           # memory, rewrite, prompt, tool calling
│   ├── retrieval.py       # chunking, hybrid search, RRF, retriever LangChain
│   ├── embeddings.py      # backend embedding lokal/Kenari
│   ├── calculator.py      # LangChain tool hitung_pph_final
│   ├── config.py          # env + metadata dokumen
│   ├── evaluate_chain.py  # evaluasi end-to-end 20 soal
│   ├── test_retrieval.py  # evaluasi retrieval
│   └── ...
├── web/                   # frontend custom (HTML/CSS/JS, burgundy)
├── index/                 # chunks.jsonl + embeddings.npy + meta.json
├── data/                  # dokumen teks, sumber, soal uji, hasil evaluasi
└── demo/                  # screenshot & (nanti) video demo
```

## Sumber Data

- PP No. 55 Tahun 2022 tentang Penyesuaian Pengaturan di Bidang Pajak Penghasilan
- PP No. 20 Tahun 2026 tentang Perubahan atas PP No. 55 Tahun 2022 (berlaku 22 April 2026)
- PMK No. 164 Tahun 2023 tentang Tata Cara Pengenaan PPh atas Penghasilan dari Usaha Wajib Pajak dengan Peredaran Bruto Tertentu
- URL & tanggal unduh: `data/sources.json`

> Aturan pajak bisa berubah. PajakKita **bukan nasihat pajak resmi**; untuk keputusan resmi cek ke DJP/KPP.

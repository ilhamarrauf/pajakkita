"""Konfigurasi dan metadata dokumen untuk PajakKita."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
TEXT_DIR = DATA_DIR / "text"
INDEX_DIR = ROOT / "index"
EVAL_PATH = DATA_DIR / "eval_questions.csv"
SOURCES_PATH = DATA_DIR / "sources.json"

KENARI_API_KEY = os.getenv("KENARI_API_KEY", "").strip()
KENARI_BASE_URL = os.getenv("KENARI_BASE_URL", "https://kenari.id/v1").strip()
KENARI_MODEL = os.getenv("KENARI_MODEL", "deepseek-v4-1-flash-1214").strip()
KENARI_EMBED_MODEL = os.getenv("KENARI_EMBED_MODEL", "text-embedding-3-small").strip()

# Hybrid retrieval: alpha = bobot cosine; sisanya bobot BM25 (keyword)
HYBRID_ALPHA = float(os.getenv("HYBRID_ALPHA", "0.55"))
MAX_PER_PASAL = int(os.getenv("MAX_PER_PASAL", "1"))
DOC_BOOST = float(os.getenv("DOC_BOOST", "0.15"))

# Backend embedding: "local" (fastembed/ONNX, gratis) atau "kenari" (butuh saldo)
EMBEDDING_BACKEND = os.getenv("EMBEDDING_BACKEND", "local").strip().lower()
LOCAL_EMBED_MODEL = os.getenv(
    "LOCAL_EMBED_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
).strip()

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "550"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "80"))
TOP_K = int(os.getenv("TOP_K", "6"))
CONTEXT_K = int(os.getenv("CONTEXT_K", "12"))

# Metadata per dokumen sumber. Kunci = nama file di data/text/ tanpa .txt
DOC_META = {
    "PP_55_2022": {
        "label": "PP 55/2022",
        "short_title": (
            "PP No. 55 Tahun 2022 tentang Penyesuaian Pengaturan di Bidang Pajak Penghasilan"
        ),
        "berlaku": "20 Desember 2022",
        "catatan": "Diubah oleh PP 20/2026",
        "cut_before_penjelasan": True,
        "split_lampiran": False,
    },
    "PP_20_2026": {
        "label": "PP 20/2026",
        "short_title": (
            "PP No. 20 Tahun 2026 tentang Perubahan atas PP No. 55 Tahun 2022"
        ),
        "berlaku": "22 April 2026",
        "catatan": "Perubahan atas PP 55/2022",
        "cut_before_penjelasan": True,
        "split_lampiran": False,
    },
    "PMK_164_2023": {
        "label": "PMK 164/2023",
        "short_title": (
            "PMK No. 164 Tahun 2023 tentang Tata Cara Pengenaan PPh atas "
            "Penghasilan dari Usaha Wajib Pajak dengan Peredaran Bruto Tertentu"
        ),
        "berlaku": "29 Desember 2023",
        "catatan": "Aturan pelaksanaan PP 55/2022",
        "cut_before_penjelasan": False,
        "split_lampiran": True,
    },
}

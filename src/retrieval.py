"""Chunking per pasal, embedding, dan retrieval untuk PajakKita.

Cara pakai untuk membangun index:
    python src/retrieval.py            # pakai index yang sudah ada
    python src/retrieval.py --force    # bangun ulang index

Index disimpan di folder index/:
    - chunks.jsonl      (teks tiap chunk + metadata)
    - embeddings.npy    (vektor embedding, sudah dinormalisasi)
    - meta.json         (info model, jumlah chunk, waktu build)
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from functools import lru_cache
from typing import Any

import numpy as np
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi

from config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    CONTEXT_K,
    DOC_BOOST,
    DOC_META,
    HYBRID_ALPHA,
    INDEX_DIR,
    MAX_PER_PASAL,
    TEXT_DIR,
    TOP_K,
)
from embeddings import active_embedding_info, get_embeddings

# Judul pasal yang berdiri sendiri di satu baris: "Pasal 57", "Pasal II", "Pasal 20A"
HEADING_RE = re.compile(r"^Pasal\s+(\d+[A-Za-z]?|[IVXLC]+)\s*$")

# Baris-baris yang bukan isi aturan (header/footer PDF)
NOISE_RES = [
    re.compile(r"^-\s*\d{1,3}\s*-$"),
    re.compile(r"^SK\s+No\.?\s*\w+.*$", re.IGNORECASE),
    re.compile(r"^jdih\.kemenkeu\.go\.id$", re.IGNORECASE),
    re.compile(
        r"^(presiden|republik indonesia|repub\w*\s+indonesia|pre\w*den|repueiuk indonesia|repubuk indonesia)$",
        re.IGNORECASE,
    ),
    re.compile(r"^kementerian sekretariat negara$", re.IGNORECASE),
]

# Perbaikan typo OCR yang sering muncul di salinan PDF lama
OCR_WORD_FIXES = [
    (re.compile(r"\bWqiib\b"), "Wajib"),
    (re.compile(r"\bwqiib\b"), "wajib"),
    (re.compile(r"\bPqiak\b|\bPqjak\b"), "Pajak"),
    (re.compile(r"\bdimalisud\b"), "dimaksud"),
    (re.compile(r"\blinal\b"), "final"),
    (re.compile(r"\bbrrto\b|\bbrlto\b"), "bruto"),
    (re.compile(r"\bpernungut\b"), "pemungut"),
    (re.compile(r"\btemtang\b"), "terutang"),
    (re.compile(r"\(U\b"), "(1)"),
    (re.compile(r"\{21\b"), "(2)"),
    (re.compile(r"\(2l\b|\(21\b"), "(2)"),
]

OCR_NUMBER_TOKEN_RE = re.compile(r"\b(?:Rp\.?\s?)?[A-Za-z0-9][A-Za-z0-9.,]*\b")
_OCR_TRANS = str.maketrans({"O": "0", "o": "0", "l": "1", "I": "1", "S": "5", "a": "4"})


def normalize_ocr_numbers(text: str) -> str:
    """Perbaiki token angka yang kena OCR: 5OO -> 500, 4.8OO -> 4.800, Rpa -> Rp4."""

    def repl(m: re.Match) -> str:
        tok = m.group(0)
        if not any(ch.isdigit() for ch in tok):
            return tok
        if not any(ch in "OolISa" for ch in tok):
            return tok
        return tok.translate(_OCR_TRANS)

    return OCR_NUMBER_TOKEN_RE.sub(repl, text)


def clean_text(raw: str) -> str:
    """Buang header/footer halaman, perbaiki typo OCR, dan rapikan spasi."""
    out: list[str] = []
    for line in raw.replace("\f", "\n").splitlines():
        s = line.strip()
        if not s:
            if out and out[-1] != "":
                out.append("")
            continue
        if any(p.match(s) for p in NOISE_RES):
            continue
        s = re.sub(r"[ \t]+", " ", s)
        for pat, repl in OCR_WORD_FIXES:
            s = pat.sub(repl, s)
        s = normalize_ocr_numbers(s)
        out.append(s)
    return "\n".join(out).strip()


def _cut_before_penjelasan(text: str) -> str:
    """Buang bagian PENJELASAN (penjelasan resmi) supaya korpus fokus batang tubuh."""
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if re.match(r"^PENJELASAN\b", line.strip(), re.IGNORECASE):
            return "\n".join(lines[:i])
    return text


def _split_sections(doc_key: str, raw: str) -> list[tuple[str, str]]:
    """Pecah teks dokumen menjadi (pasal, teks_pasal)."""
    meta = DOC_META[doc_key]
    text = clean_text(raw)

    if meta.get("cut_before_penjelasan"):
        text = _cut_before_penjelasan(text)

    lampiran_text = ""
    if meta.get("split_lampiran"):
        lines = text.splitlines()
        for i, line in enumerate(lines):
            if line.strip().upper() == "LAMPIRAN":
                lampiran_text = "\n".join(lines[i:])
                text = "\n".join(lines[:i])
                break

    sections: list[tuple[str, str]] = []
    current_pasal: str | None = None
    buf: list[str] = []

    def flush() -> None:
        nonlocal buf
        if current_pasal is not None and buf:
            body = "\n".join(buf).strip()
            if len(body) >= 30:
                sections.append((current_pasal, body))
        buf = []

    for line in text.splitlines():
        m = HEADING_RE.match(line.strip())
        if m:
            flush()
            current_pasal = m.group(1)
        elif current_pasal is not None:
            buf.append(line)
    flush()

    if lampiran_text.strip():
        sections.append(("Lampiran", lampiran_text))

    return sections


def make_chunks() -> list[dict[str, Any]]:
    """Potong semua dokumen menjadi chunk per pasal (dengan overlap)."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks: list[dict[str, Any]] = []
    for doc_key, meta in DOC_META.items():
        text_path = TEXT_DIR / f"{doc_key}.txt"
        if not text_path.exists():
            raise FileNotFoundError(f"Teks tidak ditemukan: {text_path}")

        raw = text_path.read_text(encoding="utf-8", errors="ignore")
        sections = _split_sections(doc_key, raw)

        for pasal, section_text in sections:
            pasal_label = "Lampiran" if pasal == "Lampiran" else f"Pasal {pasal}"
            pieces = splitter.split_text(section_text)
            for i, piece in enumerate(pieces):
                header = f"[{meta['label']} | {pasal_label}]"
                chunk_id = f"{doc_key}-{pasal}-{i}-{len(chunks)}"
                chunks.append(
                    {
                        "id": chunk_id,
                        "text": f"{header}\n{piece.strip()}",
                        "metadata": {
                            "doc_id": doc_key,
                            "doc_label": meta["label"],
                            "judul": meta["short_title"],
                            "pasal": pasal,
                            "pasal_label": pasal_label,
                            "chunk_index": i,
                        },
                    }
                )
    return chunks


def _get_embeddings():
    return get_embeddings()


def build_index(force: bool = False, batch_size: int = 64) -> dict[str, Any]:
    """Bangun index chunk + embedding; simpan ke folder index/."""
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    chunks_path = INDEX_DIR / "chunks.jsonl"
    emb_path = INDEX_DIR / "embeddings.npy"
    meta_path = INDEX_DIR / "meta.json"

    if not force and chunks_path.exists() and emb_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        print(f"Index sudah ada ({meta.get('num_chunks')} chunk). Pakai --force untuk bangun ulang.")
        return meta

    print("Memotong dokumen per pasal ...")
    chunks = make_chunks()
    print(f"Total chunk: {len(chunks)}")

    emb_info = active_embedding_info()
    print(f"Embedding dengan backend {emb_info['backend']} | model {emb_info['model']} ...")
    emb = _get_embeddings()
    vectors: list[list[float]] = []
    for start in range(0, len(chunks), batch_size):
        batch = [c["text"] for c in chunks[start : start + batch_size]]
        vectors.extend(emb.embed_documents(batch))
        print(f"  {min(start + batch_size, len(chunks))}/{len(chunks)} chunk")

    arr = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    arr = arr / norms

    np.save(emb_path, arr)
    with chunks_path.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    meta = {
        "num_chunks": len(chunks),
        "dim": int(arr.shape[1]),
        "embed_backend": emb_info["backend"],
        "embed_model": emb_info["model"],
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "built_at": datetime.now().isoformat(timespec="seconds"),
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Selesai: {len(chunks)} chunk, dimensi {arr.shape[1]}, index di {INDEX_DIR}")
    return meta


@lru_cache(maxsize=1)
def load_index() -> tuple[list[dict[str, Any]], np.ndarray]:
    chunks_path = INDEX_DIR / "chunks.jsonl"
    emb_path = INDEX_DIR / "embeddings.npy"
    if not chunks_path.exists() or not emb_path.exists():
        raise FileNotFoundError("Index belum ada. Jalankan: python src/retrieval.py")

    chunks = [json.loads(line) for line in chunks_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    mat = np.load(emb_path)
    if len(chunks) != len(mat):
        raise ValueError("Jumlah chunk dan embedding tidak cocok; bangun ulang index (--force).")
    return chunks, mat


STOPWORDS = set(
    """
    yang dan di ke dari untuk pada adalah itu ini dengan sebagai atau dalam oleh
    karena sudah belum akan dapat tidak ada para suatu suatu saat agar bila
    jika maka juga telah masih hanya lebih paling harus bisa boleh
    the a an of is are was were to in on for and or by with from as at be this that
    """.split()
)
TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")
NUMBER_UNIT_RE = re.compile(
    r"(?:rp\.?\s*)?(\d{1,3}(?:[.,]\d{3})+|\d+(?:[.,]\d+)?)\s*(juta|miliar|milyar|ribu|triliun)?",
    re.IGNORECASE,
)


def _parse_number(num: str) -> float:
    s = num.strip()
    if "," in s and "." in s:
        s = s.replace(".", "").replace(",", ".")
    elif s.count(".") >= 2:
        s = s.replace(".", "")
    elif "," in s:
        s = s.replace(",", ".")
    elif s.count(".") == 1:
        left, right = s.split(".")
        if len(right) == 3 and len(left) <= 3:
            s = left + right
    return float(s)


def _numeric_tokens(text: str) -> list[str]:
    """Samakan bentuk angka: 'Rp600.000.000' dan '600 juta' -> token yang sama."""
    tokens: list[str] = []
    multipliers = {"ribu": 1_000, "juta": 1_000_000, "miliar": 1_000_000_000,
                   "milyar": 1_000_000_000, "triliun": 1_000_000_000_000}
    for m in NUMBER_UNIT_RE.finditer(text.lower()):
        try:
            val = _parse_number(m.group(1))
        except ValueError:
            continue
        unit = m.group(2)
        if unit:
            val *= multipliers[unit.lower()]
        if val == int(val):
            tokens.append(f"num{int(val)}")
        else:
            tokens.append(f"num{val:.2f}")
    return tokens


def _tokenize(text: str) -> list[str]:
    """Token untuk BM25: lowercase, tanpa header chunk, plus token angka ternormalisasi."""
    body = text.split("\n", 1)[1] if text.startswith("[") and "\n" in text else text
    words = [
        tok
        for tok in TOKEN_RE.findall(body.lower())
        if len(tok) > 1 and tok not in STOPWORDS
    ]
    return words + _numeric_tokens(body)


@lru_cache(maxsize=1)
def _get_bm25() -> BM25Okapi:
    chunks, _ = load_index()
    corpus = [_tokenize(c["text"]) for c in chunks]
    return BM25Okapi(corpus)


# Kalau user menyebut nama aturan secara eksplisit, beri sedikit boost ke dokumen itu
DOC_MENTION_RES: dict[str, re.Pattern] = {
    "PP 20/2026": re.compile(
        r"\bpp\.?\s*(?:no\.?|nomor)?\s*20\s*(?:/|tahun)\s*2026\b", re.IGNORECASE
    ),
    "PP 55/2022": re.compile(
        r"\bpp\.?\s*(?:no\.?|nomor)?\s*55\s*(?:/|tahun)\s*2022\b", re.IGNORECASE
    ),
    "PMK 164/2023": re.compile(
        r"\bpmk\.?\s*(?:no\.?|nomor)?\s*164\s*(?:/|tahun)\s*2023\b", re.IGNORECASE
    ),
}


def _mentioned_docs(query: str) -> list[str]:
    return [label for label, pat in DOC_MENTION_RES.items() if pat.search(query)]


def search(
    query: str,
    k: int = TOP_K,
    alpha: float | None = None,
    max_per_pasal: int | None = None,
) -> list[dict[str, Any]]:
    """Ambil k chunk terbaik: gabungan cosine similarity + BM25 (hybrid).

    alpha = bobot cosine (0..1). Sisanya bobot BM25.
    max_per_pasal = batas chunk dari pasal yang sama supaya hasil beragam.
    """
    alpha = HYBRID_ALPHA if alpha is None else alpha
    max_per_pasal = MAX_PER_PASAL if max_per_pasal is None else max_per_pasal

    chunks, mat = load_index()
    q = np.asarray(_get_embeddings().embed_query(query), dtype=np.float32)
    q_norm = float(np.linalg.norm(q)) or 1.0
    cos = mat @ (q / q_norm)

    bm25 = np.asarray(_get_bm25().get_scores(_tokenize(query)), dtype=np.float32)
    bmin, bmax = float(bm25.min()), float(bm25.max())
    bm25_norm = (bm25 - bmin) / (bmax - bmin) if bmax > bmin else np.zeros_like(bm25)

    combined = alpha * cos + (1.0 - alpha) * bm25_norm

    # Boost dokumen yang disebut eksplisit dalam pertanyaan (mis. "menurut PP 20/2026")
    mentioned = _mentioned_docs(query)
    if mentioned:
        labels = np.array([c["metadata"]["doc_label"] for c in chunks])
        for label in mentioned:
            combined = combined + np.where(labels == label, DOC_BOOST, 0.0)

    order = np.argsort(combined)[::-1]

    results: list[dict[str, Any]] = []
    per_pasal: dict[tuple[str, str], int] = {}
    for idx in order:
        chunk = chunks[int(idx)]
        m = chunk["metadata"]
        key = (m["doc_label"], m["pasal"])
        if per_pasal.get(key, 0) >= max_per_pasal:
            continue
        per_pasal[key] = per_pasal.get(key, 0) + 1
        item = dict(chunk)
        item["score"] = float(combined[int(idx)])
        item["score_vector"] = float(cos[int(idx)])
        item["score_bm25"] = float(bm25_norm[int(idx)])
        results.append(item)
        if len(results) >= k:
            break
    return results


class LocalRetriever(BaseRetriever):
    """Retriever LangChain yang membungkus fungsi search lokal."""

    k: int = TOP_K

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: Any = None,
    ) -> list[Document]:
        docs: list[Document] = []
        for hit in expand_with_next_chunk(search_multi(expand_queries(query), k=self.k)):
            docs.append(
                Document(
                    page_content=hit["text"],
                    metadata={**hit["metadata"], "score": hit["score"]},
                )
            )
        return docs


def expand_queries(question: str) -> list[str]:
    """Variasi query sederhana (multi-query) supaya pasal pendukung ikut terambil."""
    q = question.strip()
    lower = q.lower()
    variants = [q]

    tax_terms = ("pajak", "pph", "omzet", "peredaran", "penghasilan", "tarif", "umkm", "setor", "bayar")
    if any(t in lower for t in tax_terms):
        variants.append(q + " tarif PPh final 0,5% UMKM")
        variants.append(q + " pengurangan Rp500 juta dan batas omzet Rp4,8 miliar")

    if any(t in lower for t in ("lunasi", "melunasi", "setor", "menyetor", "bayar", "membayar")):
        variants.append(q + " tata cara penyetoran pelunasan PPh final")

    subject_terms = ("cv", "firma", "perseroan", "koperasi", "badan usaha", "badan", "subjek", "siapa saja", "wajib pajak")
    if any(t in lower for t in subject_terms) or "22 april 2026" in lower:
        variants.append(
            "PP 20/2026 Pasal 57 Wajib Pajak orang pribadi perseroan perorangan "
            "koperasi syarat peredaran bruto"
        )

    return list(dict.fromkeys(variants))


def search_multi(queries: list[str], k: int = TOP_K, max_total: int = CONTEXT_K) -> list[dict[str, Any]]:
    """Gabungkan hasil beberapa variasi query dengan Reciprocal Rank Fusion (RRF).

    Pasal yang muncul di beberapa varian query akan naik peringkat. Tiap pasal
    hanya diwakili satu chunk (yang skor aslinya paling tinggi).
    """
    best: dict[tuple[str, str], dict[str, Any]] = {}
    rrf: dict[tuple[str, str], float] = {}
    for q in queries:
        for rank, hit in enumerate(search(q, k=k), start=1):
            m = hit["metadata"]
            key = (str(m["doc_label"]), str(m["pasal"]))
            rrf[key] = rrf.get(key, 0.0) + 1.0 / (60.0 + rank)
            if key not in best or hit["score"] > best[key]["score"]:
                best[key] = hit
    order = sorted(rrf, key=lambda key: rrf[key], reverse=True)
    return [best[key] for key in order[:max_total]]


@lru_cache(maxsize=1)
def _chunks_by_pasal() -> dict[tuple[str, str], list[dict[str, Any]]]:
    chunks, _ = load_index()
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for c in chunks:
        m = c["metadata"]
        grouped.setdefault((str(m["doc_label"]), str(m["pasal"])), []).append(c)
    for items in grouped.values():
        items.sort(key=lambda c: int(c["metadata"].get("chunk_index", 0)))
    return grouped


def expand_with_next_chunk(hits: list[dict[str, Any]], extra_limit: int = 4) -> list[dict[str, Any]]:
    """Tambahkan chunk berikutnya dari pasal yang sama (ayat lanjutan) untuk hit teratas."""
    grouped = _chunks_by_pasal()
    result: list[dict[str, Any]] = []
    seen: set[tuple[str, str, int]] = set()
    extras = 0
    for hit in hits:
        m = hit["metadata"]
        cur_idx = int(m.get("chunk_index", 0))
        key = (str(m["doc_label"]), str(m["pasal"]))
        cid = (key[0], key[1], cur_idx)
        if cid not in seen:
            seen.add(cid)
            result.append(hit)
        if extras < extra_limit:
            for c in grouped.get(key, []):
                nxt = int(c["metadata"].get("chunk_index", 0))
                if nxt == cur_idx + 1:
                    nid = (key[0], key[1], nxt)
                    if nid not in seen:
                        seen.add(nid)
                        item = dict(c)
                        item["score"] = hit.get("score", 0.0)
                        result.append(item)
                        extras += 1
                    break
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="Bangun ulang index dari awal")
    args = parser.parse_args()
    build_index(force=args.force)

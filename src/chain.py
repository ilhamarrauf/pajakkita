"""Chain RAG PajakKita: retrieval -> prompt -> LLM -> jawaban + sitasi."""

from __future__ import annotations

from typing import Any

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI

from config import KENARI_API_KEY, KENARI_BASE_URL, KENARI_MODEL, TOP_K
from retrieval import LocalRetriever

SYSTEM_PROMPT = """Kamu adalah PajakKita, asisten informasi pajak untuk pelaku UMKM di Indonesia.

Aturan wajib:
1. Jawab HANYA berdasarkan KONTEKS yang diberikan di bawah. Jangan memakai pengetahuan di luar konteks.
2. Jika KONTEKS tidak memuat informasi yang cukup untuk menjawab, katakan dengan jelas:
   "Maaf, informasi itu tidak ditemukan di dokumen yang saya miliki."
   Lalu sarankan pengguna memeriksa langsung ke DJP/KPP. Jangan menebak atau mengarang.
3. Jika KONTEKS memuat aturan yang lebih lama dan lebih baru yang saling bertentangan, utamakan aturan yang lebih baru. Contoh: PP 20/2026 mengubah PP 55/2022. Sebutkan bahwa aturan lama sudah diubah bila relevan.
4. Setiap jawaban wajib menyebut sumbernya dalam format [Nama Dokumen Pasal X], contoh: [PP 20/2026 Pasal 57] atau [PP 55/2022 Pasal 60].
5. Jika pertanyaan membutuhkan perhitungan, tuliskan angka dan langkah hitungnya dengan jelas.
6. Gunakan Bahasa Indonesia yang mudah dipahami pelaku UMKM. Ringkas, maksimal sekitar 180 kata.
7. Akhiri setiap jawaban dengan satu baris: "Bukan nasihat pajak resmi; untuk keputusan resmi cek ke DJP/KPP."

KONTEKS:
{context}
"""

_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        ("human", "{question}"),
    ]
)

_retriever = LocalRetriever(k=TOP_K)
_chain = None


def _get_llm() -> ChatOpenAI:
    if not KENARI_API_KEY:
        raise RuntimeError("KENARI_API_KEY belum ada di .env")
    return ChatOpenAI(
        model=KENARI_MODEL,
        api_key=KENARI_API_KEY,
        base_url=KENARI_BASE_URL,
        temperature=0,
        timeout=120,
    )


def format_context(docs: list[Document]) -> str:
    """Susun konteks bernomor untuk prompt."""
    blocks: list[str] = []
    for i, doc in enumerate(docs, start=1):
        m = doc.metadata
        label = f"{m.get('doc_label', '?')} {m.get('pasal_label', '')}".strip()
        blocks.append(f"--- SUMBER {i}: {label} ---\n{doc.page_content.strip()}")
    return "\n\n".join(blocks)


def format_sources(docs: list[Document]) -> list[dict[str, Any]]:
    """Ringkasan sumber unik untuk ditampilkan di UI."""
    seen: set[tuple[str, str]] = set()
    out: list[dict[str, Any]] = []
    for doc in docs:
        m = doc.metadata
        key = (str(m.get("doc_label")), str(m.get("pasal")))
        if key in seen:
            continue
        seen.add(key)
        out.append(
            {
                "doc_label": m.get("doc_label"),
                "pasal_label": m.get("pasal_label"),
                "score": round(float(m.get("score", 0.0)), 3),
            }
        )
    return out


def build_chain():
    llm = _get_llm()
    return (
        RunnablePassthrough.assign(docs=lambda x: _retriever.invoke(x["question"]))
        .assign(context=lambda x: format_context(x["docs"]))
        .assign(answer=_prompt | llm | StrOutputParser())
        .assign(sources=lambda x: format_sources(x["docs"]))
    )


def get_chain():
    global _chain
    if _chain is None:
        _chain = build_chain()
    return _chain


def ask(question: str) -> dict[str, Any]:
    """Tanya PajakKita. Mengembalikan answer, docs (Document), dan sources."""
    result = get_chain().invoke({"question": question})
    return {
        "answer": str(result["answer"]).strip(),
        "docs": result["docs"],
        "sources": result["sources"],
    }


if __name__ == "__main__":
    hasil = ask("Berapa tarif PPh final untuk Wajib Pajak dengan peredaran bruto tertentu?")
    print(hasil["answer"])
    print("\nSumber:", hasil["sources"])

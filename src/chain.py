"""Chain RAG PajakKita: memory + query rewriting + retrieval + tool kalkulator + sitasi."""

from __future__ import annotations

from typing import Any

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI

from calculator import hitung_pph_final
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
5. Kamu punya tool `hitung_pph_final`. Jika pengguna memberi angka omzet dan menanyakan PPh final 0,5%, WAJIB panggil tool itu untuk menghitung — jangan menghitung sendiri di kepala. Panggil tool paling banyak SATU kali untuk satu pertanyaan; setelah menerima hasil tool, langsung susun jawaban akhir. Lalu jelaskan hasilnya dengan sitasi pasal dari KONTEKS.
6. Baca bunyi pasal dengan cermat. Jika pasal mengatakan "tetap dikenai ... sampai dengan akhir Tahun Pajak", jangan menyimpulkan sebaliknya. Pilih ayat yang paling spesifik untuk situasi yang ditanyakan; jangan mencampur ketentuan untuk kasus yang berbeda.
7. Jika KONTEKS memuat aturan lama yang sudah diubah, sebut sebagai aturan lama yang tidak lagi berlaku; jangan mengutipnya seolah mendukung aturan baru.
8. Gunakan Bahasa Indonesia yang mudah dipahami pelaku UMKM. Ringkas, maksimal sekitar 180 kata.
9. Akhiri setiap jawaban dengan satu baris: "Bukan nasihat pajak resmi; untuk keputusan resmi cek ke DJP/KPP."

KONTEKS:
{context}
"""

_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        MessagesPlaceholder("history", optional=True),
        ("human", "{question}"),
    ]
)

_REWRITE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Tugasmu HANYA menulis ulang pertanyaan terakhir pengguna agar menjadi pertanyaan mandiri "
            "yang bisa dipahami tanpa riwayat obrolan. Jangan menjawab pertanyaannya. "
            "Balas hanya dengan pertanyaan hasil tulis ulang, dalam Bahasa Indonesia, satu kalimat.",
        ),
        ("human", "Riwayat obrolan:\n{history_text}\n\nPertanyaan terakhir: {question}"),
    ]
)

_retriever = LocalRetriever(k=TOP_K)
_TOOLS = [hitung_pph_final]
_TOOL_MAP = {t.name: t for t in _TOOLS}


def _get_llm(*, with_tools: bool = False):
    if not KENARI_API_KEY:
        raise RuntimeError("KENARI_API_KEY belum ada di .env")
    llm = ChatOpenAI(
        model=KENARI_MODEL,
        api_key=KENARI_API_KEY,
        base_url=KENARI_BASE_URL,
        temperature=0,
        timeout=120,
    )
    return llm.bind_tools(_TOOLS) if with_tools else llm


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


def _clean_history(history: list[dict[str, str]] | None) -> list[dict[str, str]]:
    cleaned: list[dict[str, str]] = []
    for item in (history or [])[-6:]:
        role = str(item.get("role", "")).lower().strip()
        content = str(item.get("content", "")).strip()
        if not content:
            continue
        if role in ("user", "human"):
            cleaned.append({"role": "user", "content": content[:1000]})
        elif role in ("assistant", "ai", "bot"):
            cleaned.append({"role": "assistant", "content": content[:1200]})
    return cleaned


def _history_to_messages(history: list[dict[str, str]]) -> list[HumanMessage | AIMessage]:
    msgs: list[HumanMessage | AIMessage] = []
    for item in history:
        if item["role"] == "user":
            msgs.append(HumanMessage(content=item["content"]))
        else:
            msgs.append(AIMessage(content=item["content"]))
    return msgs


def _history_to_text(history: list[dict[str, str]]) -> str:
    lines: list[str] = []
    for item in history[-4:]:
        who = "Pengguna" if item["role"] == "user" else "PajakKita"
        lines.append(f"{who}: {item['content'][:600]}")
    return "\n".join(lines)


def _rewrite_question(question: str, history_text: str) -> str:
    """Ubah pertanyaan lanjutan jadi pertanyaan mandiri untuk retrieval."""
    if not history_text:
        return question
    try:
        chain = _REWRITE_PROMPT | _get_llm() | StrOutputParser()
        result = chain.invoke({"history_text": history_text, "question": question})
        first_line = (result or "").strip().splitlines()[0].strip()
        return first_line or question
    except Exception:  # noqa: BLE001
        return question


def retrieve_documents(query: str) -> list[Document]:
    return _retriever.invoke(query)


def ask(question: str, history: list[dict[str, str]] | None = None) -> dict[str, Any]:
    """Tanya PajakKita dengan konteks percakapan sebelumnya."""
    cleaned = _clean_history(history)
    history_text = _history_to_text(cleaned)
    retrieval_query = _rewrite_question(question, history_text)

    docs: list[Document] = retrieve_documents(retrieval_query)
    context = format_context(docs)

    messages = _prompt.invoke(
        {
            "context": context,
            "history": _history_to_messages(cleaned),
            "question": question,
        }
    ).to_messages()

    llm_tools = _get_llm(with_tools=True)
    response = llm_tools.invoke(messages)

    used_tools: list[str] = []
    tool_trace: list[dict[str, Any]] = []

    for _ in range(3):
        tool_calls = getattr(response, "tool_calls", None) or []
        if not tool_calls:
            break
        messages.append(response)
        for tc in tool_calls:
            name = tc.get("name", "")
            args = tc.get("args", {}) or {}
            tool = _TOOL_MAP.get(name)
            if tool is None:
                result_text = f"Tool tidak dikenal: {name}"
            else:
                try:
                    result_text = str(tool.invoke(args))
                except Exception as exc:  # noqa: BLE001
                    result_text = f"Tool error: {exc}"
                used_tools.append(name)
                tool_trace.append({"tool": name, "args": args, "result": result_text})
            messages.append(ToolMessage(content=result_text, tool_call_id=tc.get("id", "tool")))
        response = llm_tools.invoke(messages)

    answer = response.content
    if not isinstance(answer, str):
        answer = str(answer)

    return {
        "answer": answer.strip(),
        "docs": docs,
        "sources": format_sources(docs),
        "rewritten_question": retrieval_query,
        "used_tools": list(dict.fromkeys(used_tools)),
        "tool_trace": tool_trace,
    }


if __name__ == "__main__":
    hasil = ask("Omzet saya Rp600 juta setahun, berapa PPh final saya?")
    print(hasil["answer"])
    print("\nTool:", hasil["used_tools"], "| Sumber:", hasil["sources"])

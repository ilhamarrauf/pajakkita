"""Backend API FastAPI untuk PajakKita (web UI)."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from chain import ask  # noqa: E402


class HistoryItem(BaseModel):
    role: str = Field(..., pattern="^(user|assistant)$")
    content: str = Field(..., max_length=4000)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    history: list[HistoryItem] = Field(default_factory=list, max_length=6)


class SourceItem(BaseModel):
    doc_label: str
    pasal_label: str
    score: float
    snippet: str


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceItem]
    latency_ms: int
    used_tools: list[str] = Field(default_factory=list)


app = FastAPI(title="PajakKita API", version="0.2.0")


def _snippet(text: str, limit: int = 420) -> str:
    lines = text.strip().splitlines()
    if lines and lines[0].startswith("[") and "]" in lines[0]:
        text = "\n".join(lines[1:]).strip()
    text = " ".join(text.split())
    return text[:limit] + ("…" if len(text) > limit else "")


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "PajakKita",
        "index_ready": (ROOT_DIR / "index" / "chunks.jsonl").exists(),
    }


@app.post("/api/ask", response_model=AskResponse)
def ask_endpoint(req: AskRequest) -> AskResponse:
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Pertanyaan tidak boleh kosong.")

    started = time.perf_counter()
    try:
        hasil = ask(question, history=[h.model_dump() for h in req.history])
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=500, detail=f"Gagal memproses pertanyaan: {exc}"
        ) from exc
    latency_ms = int((time.perf_counter() - started) * 1000)

    seen: set[tuple[str, str]] = set()
    sources: list[SourceItem] = []
    for doc in hasil["docs"]:
        m = doc.metadata
        key = (str(m.get("doc_label", "?")), str(m.get("pasal", "")))
        if key in seen:
            continue
        seen.add(key)
        sources.append(
            SourceItem(
                doc_label=str(m.get("doc_label", "?")),
                pasal_label=str(m.get("pasal_label", "")),
                score=round(float(m.get("score", 0.0)), 3),
                snippet=_snippet(doc.page_content),
            )
        )

    return AskResponse(
        answer=hasil["answer"],
        sources=sources,
        latency_ms=latency_ms,
        used_tools=list(hasil.get("used_tools") or []),
    )


WEB_DIR = ROOT_DIR / "web"
if WEB_DIR.exists():
    # Harus dipasang paling akhir supaya route /api/* tetap diutamakan.
    app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")

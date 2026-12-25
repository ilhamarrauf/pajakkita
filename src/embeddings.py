"""Backend embedding untuk PajakKita.

Dua pilihan (atur lewat .env -> EMBEDDING_BACKEND):
- local  : fastembed (ONNX, multilingual MiniLM) — gratis, offline setelah model diunduh.
- kenari : OpenAIEmbeddings via Kenari — butuh saldo (text-embedding-3-small).
"""

from __future__ import annotations

from pathlib import Path

from langchain_core.embeddings import Embeddings

from config import (
    EMBEDDING_BACKEND,
    KENARI_API_KEY,
    KENARI_BASE_URL,
    KENARI_EMBED_MODEL,
    LOCAL_EMBED_MODEL,
)

# Simpan model ONNX di luar folder project (biar nggak ikut tersinkron OneDrive)
CACHE_DIR = Path.home() / ".cache" / "pajakkita_fastembed"


class FastEmbedEmbeddings(Embeddings):
    """Wrapper LangChain Embeddings di atas fastembed (lokal/ONNX)."""

    def __init__(self, model_name: str, cache_dir: Path = CACHE_DIR) -> None:
        from fastembed import TextEmbedding

        self.model_name = model_name
        cache_dir.mkdir(parents=True, exist_ok=True)
        self._model = TextEmbedding(model_name=model_name, cache_dir=str(cache_dir))

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [list(map(float, v)) for v in self._model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return list(map(float, next(self._model.embed([text]))))


def active_embedding_info() -> dict[str, str]:
    """Info backend yang sedang aktif (ditulis ke meta index)."""
    if EMBEDDING_BACKEND == "kenari":
        return {"backend": "kenari", "model": KENARI_EMBED_MODEL}
    return {"backend": "local", "model": LOCAL_EMBED_MODEL}


def get_embeddings() -> Embeddings:
    """Buat objek Embeddings sesuai backend di .env."""
    if EMBEDDING_BACKEND == "kenari":
        if not KENARI_API_KEY:
            raise RuntimeError("KENARI_API_KEY belum ada di .env")
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(
            model=KENARI_EMBED_MODEL,
            api_key=KENARI_API_KEY,
            base_url=KENARI_BASE_URL,
            check_embedding_ctx_length=False,
        )

    if EMBEDDING_BACKEND == "local":
        return FastEmbedEmbeddings(LOCAL_EMBED_MODEL)

    raise ValueError(
        f"EMBEDDING_BACKEND tidak dikenal: {EMBEDDING_BACKEND!r} "
        "(pilih 'local' atau 'kenari')"
    )

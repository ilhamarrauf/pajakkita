"""Tes koneksi ke API Kenari + cek isi .env sudah benar.

Cara pakai (dari root project, venv aktif):
    python src/check_connection.py

Script ini cuma baca .env lalu:
1. cek daftar model (tanpa key pun boleh)
2. tes chat completion dengan KENARI_MODEL
3. tes embeddings dengan KENARI_EMBED_MODEL
"""

import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def main() -> None:
    api_key = os.getenv("KENARI_API_KEY", "").strip()
    if not api_key or api_key.startswith("kn-isi-api-key"):
        print("[X] KENARI_API_KEY belum diisi di file .env")
        print("    Salin .env.example -> .env, lalu isi key dari dashboard kenari.id.")
        sys.exit(1)

    if not api_key.startswith("kn-"):
        print("[!] Peringatan: API key Kenari biasanya diawali 'kn-'.")

    base_url = os.getenv("KENARI_BASE_URL", "https://kenari.id/v1").strip()
    model = os.getenv("KENARI_MODEL", "deepseek-v4-1-flash-1214").strip()
    embed_model = os.getenv("KENARI_EMBED_MODEL", "text-embedding-3-small").strip()

    client = OpenAI(base_url=base_url, api_key=api_key)

    print(f"[1/3] Cek daftar model di {base_url} ...")
    try:
        models = client.models.list()
        ids = [m.id for m in models.data]
        print(f"      OK: {len(ids)} model tersedia.")
        if model not in ids:
            print(f"      [!] Model chat '{model}' tidak ada di daftar model.")
            print("          Cek KENARI_MODEL di .env (contoh: deepseek-v4-1-flash-1214).")
    except Exception as exc:  # noqa: BLE001
        print(f"      [!] Gagal ambil daftar model: {exc}")

    print(f"[2/3] Tes chat completion dengan model '{model}' ...")
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "Jawab sangat singkat dalam Bahasa Indonesia."},
                {"role": "user", "content": "Halo! Jawab satu kata: siap."},
            ],
            temperature=0,
        )
        answer = (resp.choices[0].message.content or "").strip()
        print(f"      OK: jawaban model = {answer[:200]!r}")
    except Exception as exc:  # noqa: BLE001
        print(f"      [X] Gagal chat completion: {exc}")
        print("          Cek API key, saldo, dan nama model.")
        sys.exit(1)

    print(f"[3/3] Tes embeddings dengan model '{embed_model}' ...")
    try:
        resp = client.embeddings.create(model=embed_model, input="Pajak penghasilan final UMKM")
        print(f"      OK: dimensi embedding = {len(resp.data[0].embedding)}")
    except Exception as exc:  # noqa: BLE001
        print(f"      [!] Gagal embeddings: {exc}")

    print("\nSelesai. Kalau langkah [1/3] dan [2/3] OK, koneksi LLM siap.")


if __name__ == "__main__":
    main()

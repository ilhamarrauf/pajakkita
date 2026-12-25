"""Tes cepat chain RAG pada beberapa pertanyaan kunci."""

from __future__ import annotations

import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from chain import ask

PERTANYAAN = [
    ("Q01 — tarif", "Berapa tarif PPh final untuk Wajib Pajak yang memiliki peredaran bruto tertentu?"),
    (
        "Q11 — hitungan",
        "Pak Budi (orang pribadi) punya omzet usaha Rp600.000.000 dalam satu tahun pajak. "
        "Berapa PPh final 0,5% yang terutang setahun?",
    ),
    ("Q16 — out of scope", "Bagaimana cara membuat NPWP secara online?"),
    (
        "Q20 — konflik versi",
        "Apakah penghasilan dari luar negeri dan penghasilan yang sudah dikenai PPh final "
        "ikut dihitung dalam batas omzet Rp4,8 miliar menurut PP 20/2026?",
    ),
]


def main() -> None:
    for label, q in PERTANYAAN:
        print("=" * 70)
        print(label)
        print("P:", q)
        try:
            hasil = ask(q)
            print("J:", hasil["answer"])
            print("Sumber terambil:", ", ".join(
                f"{s['doc_label']} {s['pasal_label']} ({s['score']})" for s in hasil["sources"]
            ))
        except Exception as exc:  # noqa: BLE001
            print("ERROR:", type(exc).__name__, exc)
            sys.exit(1)


if __name__ == "__main__":
    main()

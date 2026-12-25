"""Evaluasi end-to-end chain PajakKita pada 20 soal uji (data/eval_questions.csv).

Jalankan:
    python src/evaluate_chain.py
"""

from __future__ import annotations

import re
import sys
import time

import pandas as pd

from chain import ask
from config import DATA_DIR, EVAL_PATH

OUT_OF_SCOPE = {"Q16", "Q17", "Q18", "Q19"}

# Angka yang wajib muncul di jawaban untuk soal hitungan
EXPECTED_NUMBERS = {
    "Q11": ["500.000"],
    "Q12": ["0", "tidak dikenai"],
    "Q13": ["10.000.000"],
    "Q14": ["250.000"],
    "Q15": ["21.500.000"],
}

CITE_RE = re.compile(r"\[(?:PP|PMK)\s*\d+\s*/\s*\d+[^\]]*\]")
REFUSE_RE = re.compile(
    r"tidak ditemukan|tidak ada (di|dalam) dokumen|tidak terdapat (di|dalam) dokumen|tidak termuat",
    re.IGNORECASE,
)


def main() -> None:
    df = pd.read_csv(EVAL_PATH).fillna("")
    rows: list[dict] = []
    t_all = time.time()

    for i, r in df.iterrows():
        qid = str(r["id"])
        q = str(r["pertanyaan"])
        kat = str(r["kategori"])
        print(f"[{i + 1}/{len(df)}] {qid} ...", flush=True)
        t0 = time.time()
        try:
            hasil = ask(q)
            err = ""
        except Exception as exc:  # noqa: BLE001
            hasil = {"answer": "", "sources": [], "used_tools": []}
            err = f"{type(exc).__name__}: {exc}"
        latency_ms = int((time.time() - t0) * 1000)
        answer = hasil.get("answer", "")
        has_cite = bool(CITE_RE.search(answer))
        refused = bool(REFUSE_RE.search(answer))

        if qid in OUT_OF_SCOPE:
            citation_ok = None
            refusal_ok = refused
            number_ok = None
        else:
            citation_ok = has_cite
            refusal_ok = None
            expected_numbers = EXPECTED_NUMBERS.get(qid)
            if expected_numbers:
                number_ok = any(n.lower() in answer.lower() for n in expected_numbers)
            else:
                number_ok = None

        rows.append(
            {
                "id": qid,
                "kategori": kat,
                "pertanyaan": q,
                "jawaban": answer,
                "jumlah_sumber": len(hasil.get("sources", [])),
                "sumber": "; ".join(
                    f"{s['doc_label']} {s['pasal_label']}" for s in hasil.get("sources", [])
                ),
                "tools": "; ".join(hasil.get("used_tools", [])),
                "ada_sitasi": has_cite,
                "menolak": refused,
                "citation_ok": citation_ok,
                "refusal_ok": refusal_ok,
                "number_ok": number_ok,
                "latency_ms": latency_ms,
                "error": err,
            }
        )

    res = pd.DataFrame(rows)
    out_path = DATA_DIR / "chain_eval_results.csv"
    res.to_csv(out_path, index=False)

    in_scope = res[~res["id"].isin(OUT_OF_SCOPE)]
    oos = res[res["id"].isin(OUT_OF_SCOPE)]
    print("\n" + "=" * 60)
    print(f"EVALUASI CHAIN — {len(res)} soal | total {time.time() - t_all:.1f} dtk")
    print("=" * 60)
    print(f"Error: {(res['error'] != '').sum()} soal")
    print(f"In-scope ({len(in_scope)}): ada sitasi = {in_scope['ada_sitasi'].sum()}/{len(in_scope)}")
    checked = in_scope[in_scope["number_ok"].notna()]
    if len(checked):
        print(f"Soal hitungan: angka benar = {checked['number_ok'].astype(bool).sum()}/{len(checked)}")
    print(f"Out-of-scope ({len(oos)}): menolak = {oos['menolak'].astype(bool).sum()}/{len(oos)}")
    print(f"Rata-rata latency: {res['latency_ms'].mean() / 1000:.1f} dtk")
    print(f"Hasil lengkap: {out_path}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()

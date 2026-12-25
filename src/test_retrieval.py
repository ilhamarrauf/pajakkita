"""Uji kualitas retrieval memakai 20 soal di data/eval_questions.csv.

Jalankan setelah index dibuat:
    python src/test_retrieval.py
    python src/test_retrieval.py --k 5
"""

from __future__ import annotations

import argparse
from collections import defaultdict

import pandas as pd

from config import DATA_DIR, EVAL_PATH, INDEX_DIR, TOP_K
from retrieval import build_index, search

# Sumber yang dianggap benar untuk tiap soal (doc_label, pasal).
# pasal None = dokumen apa pun dianggap cocok (untuk pertanyaan tentang tanggal berlaku).
EXPECTED: dict[str, list[tuple[str, str | None]]] = {
    "Q01": [("PP 20/2026", "56"), ("PP 55/2022", "56")],
    "Q02": [("PP 20/2026", "57"), ("PP 55/2022", "57")],
    "Q03": [("PP 20/2026", "57")],
    "Q04": [("PP 20/2026", "57"), ("PP 20/2026", "II")],
    "Q05": [("PP 55/2022", "60"), ("PMK 164/2023", "6")],
    "Q06": [("PP 55/2022", "56"), ("PP 20/2026", "56")],
    "Q07": [("PP 55/2022", "61")],
    "Q08": [("PP 55/2022", "62"), ("PMK 164/2023", "7")],
    "Q09": [("PMK 164/2023", "8")],
    "Q10": [("PP 20/2026", None)],
    "Q11": [("PP 55/2022", "60")],
    "Q12": [("PP 55/2022", "60")],
    "Q13": [("PP 55/2022", "60"), ("PP 20/2026", "57")],
    "Q14": [("PP 55/2022", "60"), ("PMK 164/2023", "Lampiran")],
    "Q15": [("PP 55/2022", "60"), ("PP 20/2026", "57")],
    "Q20": [("PP 20/2026", "58")],
}

OUT_OF_SCOPE = {"Q16", "Q17", "Q18", "Q19"}


def label_of(hit: dict) -> str:
    m = hit["metadata"]
    return f"{m['doc_label']} {m['pasal_label']}"


def main(k: int = 5) -> None:
    if not (INDEX_DIR / "chunks.jsonl").exists():
        build_index(force=False)

    df = pd.read_csv(EVAL_PATH).fillna("")
    rows: list[dict] = []

    for _, r in df.iterrows():
        qid = str(r["id"])
        question = str(r["pertanyaan"])
        kategori = str(r["kategori"])

        # Ambil lebih banyak hasil supaya bisa hitung hit@1/3/5
        hits = search(question, k=max(k, 5))
        expected = EXPECTED.get(qid, [])

        rank_match = None
        if expected:
            for rank, hit in enumerate(hits, start=1):
                m = hit["metadata"]
                for doc_label, pasal in expected:
                    if m["doc_label"] == doc_label and (pasal is None or m["pasal"] == pasal):
                        rank_match = rank
                        break
                if rank_match is not None:
                    break

        top3 = " ; ".join(f"{label_of(h)} ({h['score']:.3f})" for h in hits[:3])
        rows.append(
            {
                "id": qid,
                "kategori": kategori,
                "pertanyaan": question,
                "expected": " | ".join(f"{d} {p or ''}".strip() for d, p in expected),
                "top1": label_of(hits[0]),
                "top1_score": round(hits[0]["score"], 4),
                "rank_expected": rank_match,
                "hit_at_1": rank_match == 1,
                "hit_at_3": rank_match is not None and rank_match <= 3,
                "hit_at_5": rank_match is not None and rank_match <= 5,
                "hit_at_k": rank_match is not None and rank_match <= k,
                "top3": top3,
            }
        )

    res = pd.DataFrame(rows)
    out_path = DATA_DIR / "retrieval_results.csv"
    res.to_csv(out_path, index=False)

    eval_df = res[~res["id"].isin(OUT_OF_SCOPE)].copy()
    print("=" * 60)
    print(f"HASIL RETRIEVAL (k={k}) — {len(eval_df)} soal ber-sumber, {len(OUT_OF_SCOPE)} out-of-scope")
    print("=" * 60)
    print(f"Hit@1: {eval_df['hit_at_1'].mean():.1%} | Hit@3: {eval_df['hit_at_3'].mean():.1%} | Hit@5: {eval_df['hit_at_5'].mean():.1%} | Hit@{k}: {eval_df['hit_at_k'].mean():.1%}")

    by_cat = defaultdict(list)
    for _, row in eval_df.iterrows():
        by_cat[row["kategori"]].append(row["hit_at_3"])
    for cat, vals in by_cat.items():
        print(f"  {cat:15s} hit@3 = {sum(vals)}/{len(vals)}")

    oos = res[res["id"].isin(OUT_OF_SCOPE)]
    print(f"\nOut-of-scope top1 score: rata2={oos['top1_score'].mean():.3f} | maks={oos['top1_score'].max():.3f}")
    print(f"In-scope     top1 score: rata2={eval_df['top1_score'].mean():.3f} | min={eval_df['top1_score'].min():.3f}")

    misses = res[(~res["id"].isin(OUT_OF_SCOPE)) & (~res["hit_at_5"])]
    if len(misses):
        print("\nBELUM HIT (top 5):")
        for _, row in misses.iterrows():
            print(f"- {row['id']} ({row['kategori']}): {row['pertanyaan'][:80]}")
            print(f"    expected: {row['expected']}")
            print(f"    top3    : {row['top3']}")
    else:
        print("\nSemua soal ber-sumber berhasil ketemu di top 5.")

    # Tampilkan 5 soal yang rank-nya paling jelek untuk diagnosis
    print("\n5 rank terjelek:")
    worst = eval_df.sort_values("rank_expected", ascending=False, na_position="first").head(5)
    for _, row in worst.iterrows():
        print(f"- {row['id']}: rank={row['rank_expected']} | expected={row['expected']} | top1={row['top1']} ({row['top1_score']})")

    print(f"\nHasil lengkap disimpan di: {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=TOP_K)
    args = parser.parse_args()
    main(k=args.k)

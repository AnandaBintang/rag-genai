"""
Jalankan 10 prompt evaluasi dan simpan hasil retrieval ke CSV.
Mode: retrieval-only (skor evaluasi kualitatif diisi manual).
"""

from __future__ import annotations

import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from embedder import load_model
from generator import generate_retrieval_only, generate_with_llm, print_answer
from retriever import retrieve
from store import load_index

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVAL_DIR = os.path.join(BASE_DIR, "eval")
INDEX_DIR = os.path.join(BASE_DIR, "data", "index")
QUESTIONS_PATH = os.path.join(EVAL_DIR, "questions.jsonl")
RESULTS_PATH = os.path.join(EVAL_DIR, "results.csv")


def load_questions() -> list[dict]:
    questions = []
    with open(QUESTIONS_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                questions.append(json.loads(line))
    return questions


def main():
    print("=== Evaluasi 10 Prompt RAG ===\n")
    embed_model = load_model()
    index, chunks = load_index(INDEX_DIR)
    questions = load_questions()

    result_rows = []
    all_answers = []

    for q in questions:
        qid = q["id"]
        question = q["pertanyaan"]
        kategori = q["kategori"]

        print(f"\n{'='*60}")
        print(f"[{qid}] [{kategori.upper()}]")
        print(f"Q: {question}")

        retrieved = retrieve(question, index, chunks, embed_model, top_k=3)
        result = generate_with_llm(question, retrieved)
        print_answer(result)

        all_answers.append(result)

        for r in retrieved:
            result_rows.append({
                "id": qid,
                "kategori": kategori,
                "pertanyaan": question,
                "rank": r.rank,
                "chunk_id": r.chunk_id,
                "source": r.source,
                "score": round(r.score, 4),
                "jawaban_sistem": result.answer[:200].replace("\n", " "),
                "mode": result.mode,
                "model": result.model,
                # Skor kualitatif diisi manual setelah evaluasi
                "relevance": "",
                "faithfulness": "",
                "completeness": "",
                "citation": "",
                "hallucination": "",
                "catatan": "",
            })

    # Simpan ke CSV
    os.makedirs(EVAL_DIR, exist_ok=True)
    with open(RESULTS_PATH, "w", newline="", encoding="utf-8-sig") as f:
        fieldnames = list(result_rows[0].keys())
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(result_rows)

    print(f"\n{'='*60}")
    print(f"Hasil evaluasi disimpan: {RESULTS_PATH}")
    print(f"Total pertanyaan: {len(questions)}")
    print(f"Total baris (pertanyaan × top-k): {len(result_rows)}")
    print("\nSilakan isi kolom relevance/faithfulness/completeness/citation/hallucination secara manual.")


if __name__ == "__main__":
    main()

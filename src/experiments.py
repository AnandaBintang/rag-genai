"""
Eksperimen RAG: variasi chunk_size dan top_k.
Menyimpan hasil ke eval/experiment_results.csv
"""

from __future__ import annotations

import csv
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from chunker import chunk_documents
from embedder import embed_chunks, load_model
from loader import load_corpus
from retriever import retrieve
from store import build_index

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TXT_DIR = os.path.join(BASE_DIR, "data", "processed", "txt")
JSONL_PATH = os.path.join(BASE_DIR, "data", "processed", "documents.jsonl")
EVAL_DIR = os.path.join(BASE_DIR, "eval")

EXPERIMENT_QUESTIONS = [
    "Apa itu for-loop di Go dan bagaimana sintaksnya?",
    "Jelaskan algoritma selection sort",
    "Bagaimana cara mendeklarasikan variabel di Go?",
    "Apa itu rekursi dalam pemrograman?",
    "Bagaimana cara menggunakan array di Go?",
]


def run_experiment_chunk_size(docs, embed_model) -> list[dict]:
    """Eksperimen 1: variasi chunk_size (300, 500, 600) dengan top_k=3."""
    configs = [
        {"chunk_size": 300, "chunk_overlap": 50,  "label": "small"},
        {"chunk_size": 500, "chunk_overlap": 100, "label": "medium"},
        {"chunk_size": 600, "chunk_overlap": 100, "label": "large"},
    ]
    rows = []
    for cfg in configs:
        print(f"\n  chunk_size={cfg['chunk_size']}, overlap={cfg['chunk_overlap']}...")
        c_chunks = chunk_documents(docs, cfg["chunk_size"], cfg["chunk_overlap"])
        c_emb = embed_chunks(c_chunks, embed_model, show_progress=False)
        c_idx = build_index(c_emb)
        for q in EXPERIMENT_QUESTIONS:
            results = retrieve(q, c_idx, c_chunks, embed_model, top_k=3)
            for r in results:
                rows.append({
                    "experiment": "chunk_size",
                    "config_label": cfg["label"],
                    "chunk_size": cfg["chunk_size"],
                    "chunk_overlap": cfg["chunk_overlap"],
                    "top_k": 3,
                    "n_chunks_total": len(c_chunks),
                    "question": q,
                    "rank": r.rank,
                    "chunk_id": r.chunk_id,
                    "source": r.source,
                    "score": round(r.score, 4),
                    "content_preview": r.content[:80].replace("\n", " "),
                })
    return rows


def run_experiment_topk(docs, embed_model) -> list[dict]:
    """Eksperimen 2: variasi top_k (1, 3, 5) dengan chunk_size=500."""
    chunks = chunk_documents(docs, 500, 100)
    embeddings = embed_chunks(chunks, embed_model, show_progress=False)
    index = build_index(embeddings)

    rows = []
    for k in [1, 3, 5]:
        print(f"\n  top_k={k}...")
        for q in EXPERIMENT_QUESTIONS:
            results = retrieve(q, index, chunks, embed_model, top_k=k)
            avg_score = sum(r.score for r in results) / len(results) if results else 0
            top1_score = results[0].score if results else 0
            rows.append({
                "experiment": "top_k",
                "config_label": f"top_k={k}",
                "chunk_size": 500,
                "chunk_overlap": 100,
                "top_k": k,
                "n_retrieved": len(results),
                "question": q,
                "top1_score": round(top1_score, 4),
                "avg_score": round(avg_score, 4),
                "top1_chunk_id": results[0].chunk_id if results else "-",
            })
    return rows


def save_csv(rows: list[dict], filepath: str):
    if not rows:
        return
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSimpan -> {filepath} ({len(rows)} rows)")


def main():
    print("=== Loading corpus & model ===")
    docs = load_corpus(TXT_DIR, JSONL_PATH)
    embed_model = load_model()

    print("\n=== Eksperimen 1: Variasi chunk_size ===")
    exp1_rows = run_experiment_chunk_size(docs, embed_model)
    save_csv(exp1_rows, os.path.join(EVAL_DIR, "exp1_chunk_size.csv"))

    print("\n=== Eksperimen 2: Variasi top_k ===")
    exp2_rows = run_experiment_topk(docs, embed_model)
    save_csv(exp2_rows, os.path.join(EVAL_DIR, "exp2_topk.csv"))

    print("\n=== Selesai ===")
    print(f"Hasil ekspperimen: {EVAL_DIR}/exp1_chunk_size.csv, exp2_topk.csv")


if __name__ == "__main__":
    main()

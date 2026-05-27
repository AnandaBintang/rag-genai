"""
Retrieval: similarity search top-k menggunakan FAISS.
"""

from __future__ import annotations

from dataclasses import dataclass

import faiss
import numpy as np

from chunker import Chunk
from embedder import embed_texts


@dataclass
class RetrievedChunk:
    chunk_id: str
    content: str
    source: str
    title: str
    score: float  # cosine similarity (0-1, higher = lebih relevan)
    rank: int


def retrieve(
    query: str,
    index: faiss.Index,
    chunks: list[Chunk],
    model,
    top_k: int = 3,
    score_threshold: float = 0.0,
) -> list[RetrievedChunk]:
    """
    Cari top-k chunk paling relevan untuk query.

    Parameters
    ----------
    query          : pertanyaan pengguna
    index          : FAISS index (IndexFlatIP, vektor ternormalisasi)
    chunks         : metadata chunk parallel dengan index
    model          : SentenceTransformer model
    top_k          : jumlah chunk yang dikembalikan
    score_threshold: threshold minimum cosine similarity (0 = tidak ada threshold)
    """
    query_emb = embed_texts([query], model, show_progress=False)  # shape (1, dim)

    k = min(top_k, index.ntotal)
    scores, indices = index.search(query_emb, k)

    results: list[RetrievedChunk] = []
    for rank, (idx, score) in enumerate(zip(indices[0], scores[0])):
        if idx < 0:  # padding FAISS
            continue
        if score < score_threshold:
            continue
        chunk = chunks[idx]
        results.append(RetrievedChunk(
            chunk_id=chunk.chunk_id,
            content=chunk.content,
            source=chunk.source,
            title=chunk.title,
            score=float(score),
            rank=rank + 1,
        ))

    return results


def format_context(retrieved: list[RetrievedChunk]) -> str:
    """Format retrieved chunks menjadi string konteks untuk prompt RAG."""
    parts = []
    for r in retrieved:
        parts.append(
            f"[{r.rank}] Sumber: {r.source} | ID: {r.chunk_id} | Score: {r.score:.4f}\n"
            f"{r.content}"
        )
    return "\n\n---\n\n".join(parts)


if __name__ == "__main__":
    import os, sys
    sys.path.insert(0, os.path.dirname(__file__))
    from store import load_index
    from embedder import load_model

    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    index_dir = os.path.join(base, "data", "index")

    model = load_model()
    index, chunks = load_index(index_dir)

    test_queries = [
        "Apa itu for-loop di Go?",
        "Bagaimana cara mendeklarasikan variabel di Go?",
        "Jelaskan algoritma selection sort",
    ]
    for q in test_queries:
        print(f"\nQ: {q}")
        results = retrieve(q, index, chunks, model, top_k=3)
        for r in results:
            print(f"  [{r.rank}] score={r.score:.4f} | {r.chunk_id} | {r.content[:80]}...")

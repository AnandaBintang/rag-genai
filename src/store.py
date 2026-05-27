"""
FAISS Vector Store: build, persist, dan load index.

Menggunakan IndexFlatIP (inner product) pada vektor yang telah di-normalize L2,
sehingga secara efektif melakukan cosine similarity search.
"""

from __future__ import annotations

import os
import pickle

import faiss
import numpy as np

from chunker import Chunk

INDEX_FILE = "faiss.index"
META_FILE = "meta.pkl"


def build_index(embeddings: np.ndarray) -> faiss.IndexFlatIP:
    """
    Buat FAISS IndexFlatIP dari array embeddings (float32, L2-normalized).
    Inner product pada vektor ternormalisasi == cosine similarity.
    """
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    return index


def save_index(index: faiss.Index, chunks: list[Chunk], index_dir: str):
    """Persist FAISS index dan metadata chunk ke disk."""
    os.makedirs(index_dir, exist_ok=True)
    faiss.write_index(index, os.path.join(index_dir, INDEX_FILE))
    with open(os.path.join(index_dir, META_FILE), "wb") as f:
        pickle.dump(chunks, f)
    print(f"Index saved: {index_dir}/ ({index.ntotal} vectors)")


def load_index(index_dir: str) -> tuple[faiss.Index, list[Chunk]]:
    """Load FAISS index dan metadata dari disk."""
    idx_path = os.path.join(index_dir, INDEX_FILE)
    meta_path = os.path.join(index_dir, META_FILE)
    if not os.path.exists(idx_path) or not os.path.exists(meta_path):
        raise FileNotFoundError(
            f"Index tidak ditemukan di {index_dir}. "
            "Jalankan store.py terlebih dahulu untuk build index."
        )
    index = faiss.read_index(idx_path)
    with open(meta_path, "rb") as f:
        chunks = pickle.load(f)
    print(f"Index loaded: {index.ntotal} vectors, {len(chunks)} chunks")
    return index, chunks


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    from loader import load_corpus
    from chunker import chunk_documents
    from embedder import load_model, embed_chunks

    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    txt_dir = os.path.join(base, "data", "processed", "txt")
    jsonl_path = os.path.join(base, "data", "processed", "documents.jsonl")
    index_dir = os.path.join(base, "data", "index")

    print("=== Building FAISS Index ===")
    docs = load_corpus(txt_dir, jsonl_path)
    chunks = chunk_documents(docs, chunk_size=500, chunk_overlap=100)
    model = load_model()
    embeddings = embed_chunks(chunks, model)
    index = build_index(embeddings)
    save_index(index, chunks, index_dir)

    # Verify reload
    idx2, meta2 = load_index(index_dir)
    print(f"Reload OK: {idx2.ntotal} vectors, {len(meta2)} chunks")

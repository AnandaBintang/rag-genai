"""
Embedding chunks menggunakan sentence-transformers.
Model: paraphrase-multilingual-MiniLM-L12-v2 (384 dim)
  - Mendukung Bahasa Indonesia
  - Ringan (117MB) dan cepat di CPU
"""

from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

DEFAULT_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
EMBED_DIM = 384


def load_model(model_name: str = DEFAULT_MODEL) -> SentenceTransformer:
    """Load dan return model embedding."""
    print(f"Loading embedding model: {model_name}")
    return SentenceTransformer(model_name)


def embed_texts(
    texts: list[str],
    model: SentenceTransformer,
    batch_size: int = 32,
    show_progress: bool = True,
) -> np.ndarray:
    """
    Embed list[str] -> np.ndarray shape (N, dim), dtype float32.
    Vektor di-normalize (L2) agar siap untuk cosine similarity via dot product.
    """
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=show_progress,
        convert_to_numpy=True,
        normalize_embeddings=True,  # L2 normalize -> cosine sim == dot product
    )
    return embeddings.astype(np.float32)


def embed_chunks(chunks: list, model: SentenceTransformer, show_progress: bool = True) -> np.ndarray:
    """Convenience: embed list[Chunk] objects."""
    texts = [c.content for c in chunks]
    return embed_texts(texts, model, show_progress=show_progress)


if __name__ == "__main__":
    import os, sys
    sys.path.insert(0, os.path.dirname(__file__))
    from loader import load_corpus
    from chunker import chunk_documents

    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    txt_dir = os.path.join(base, "data", "processed", "txt")
    jsonl_path = os.path.join(base, "data", "processed", "documents.jsonl")

    docs = load_corpus(txt_dir, jsonl_path)
    chunks = chunk_documents(docs)
    model = load_model()
    embeddings = embed_chunks(chunks, model)
    print(f"Embeddings shape: {embeddings.shape}")
    print(f"Sample norms: {np.linalg.norm(embeddings[:3], axis=1)}")

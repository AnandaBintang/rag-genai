"""
Chunking dokumen dengan parameter chunk_size dan chunk_overlap.
Menggunakan word-level splitting untuk kontrol presisi.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from cleaner import clean_text

if TYPE_CHECKING:
    from loader import Document


@dataclass
class Chunk:
    chunk_id: str
    content: str
    source: str
    title: str
    word_count: int
    char_count: int
    metadata: dict


def split_into_chunks(
    text: str,
    chunk_size: int = 500,
    chunk_overlap: int = 100,
) -> list[str]:
    """
    Bagi teks menjadi chunks berdasarkan jumlah kata.
    chunk_size  : jumlah kata per chunk
    chunk_overlap: jumlah kata yang tumpang-tindih antar chunk
    """
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap harus lebih kecil dari chunk_size")

    words = text.split()
    if not words:
        return []

    step = chunk_size - chunk_overlap
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk_words = words[start:end]
        chunks.append(" ".join(chunk_words))
        if end == len(words):
            break
        start += step

    return chunks


def chunk_documents(
    documents: list,
    chunk_size: int = 500,
    chunk_overlap: int = 100,
) -> list[Chunk]:
    """
    Proses list[Document] -> list[Chunk].
    Setiap chunk memiliki ID unik: <doc_id>_chunk<N>.
    """
    all_chunks: list[Chunk] = []

    for doc in documents:
        cleaned = clean_text(doc.content)
        raw_chunks = split_into_chunks(cleaned, chunk_size, chunk_overlap)

        for i, chunk_text in enumerate(raw_chunks):
            chunk_id = f"{doc.doc_id}_chunk{i:04d}"
            all_chunks.append(Chunk(
                chunk_id=chunk_id,
                content=chunk_text,
                source=doc.source,
                title=doc.title,
                word_count=len(chunk_text.split()),
                char_count=len(chunk_text),
                metadata={**doc.metadata, "chunk_index": i, "total_chunks": len(raw_chunks)},
            ))

    return all_chunks


if __name__ == "__main__":
    import os, sys
    sys.path.insert(0, os.path.dirname(__file__))
    from loader import load_corpus

    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    txt_dir = os.path.join(base, "data", "processed", "txt")
    jsonl_path = os.path.join(base, "data", "processed", "documents.jsonl")

    docs = load_corpus(txt_dir, jsonl_path)
    chunks = chunk_documents(docs, chunk_size=500, chunk_overlap=100)

    print(f"Docs: {len(docs)} -> Chunks: {len(chunks)}")
    for c in chunks[:3]:
        print(f"  [{c.chunk_id}] words={c.word_count} | {c.content[:80]}...")

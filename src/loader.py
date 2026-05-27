"""
Loader pipeline RAG: membaca korpus dari format TXT dan JSONL.
Tidak menyentuh file HTML mentah.
"""

import json
import os
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Document:
    content: str
    title: str
    source: str
    doc_id: Optional[str] = None
    metadata: dict = field(default_factory=dict)


def load_txt_dir(txt_dir: str) -> list[Document]:
    """Load semua file .txt dari direktori, satu Document per file."""
    docs = []
    if not os.path.isdir(txt_dir):
        raise FileNotFoundError(f"TXT directory tidak ditemukan: {txt_dir}")

    for fname in sorted(os.listdir(txt_dir)):
        if not fname.endswith(".txt"):
            continue
        fpath = os.path.join(txt_dir, fname)
        with open(fpath, encoding="utf-8") as f:
            content = f.read().strip()
        if not content:
            continue
        module_id = fname[:-4]  # hapus .txt
        docs.append(Document(
            content=content,
            title=module_id,
            source=fpath,
            doc_id=module_id,
        ))
    return docs


def load_jsonl(jsonl_path: str) -> list[Document]:
    """
    Load knowledge base dari JSONL.
    Setiap baris: {"title": ..., "source": ..., "content": ...}
    """
    docs = []
    if not os.path.isfile(jsonl_path):
        raise FileNotFoundError(f"JSONL tidak ditemukan: {jsonl_path}")

    with open(jsonl_path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            content = rec.get("content", "").strip()
            if not content:
                continue
            docs.append(Document(
                content=content,
                title=rec.get("title", f"doc_{i}"),
                source=rec.get("source", f"jsonl:{i}"),
                doc_id=f"jsonl_{i}",
                metadata={k: v for k, v in rec.items() if k not in ("content", "title", "source")},
            ))
    return docs


def load_corpus(
    txt_dir: str,
    jsonl_path: str,
    mode: str = "jsonl",
) -> list[Document]:
    """
    Load korpus dokumen.

    mode:
      "jsonl"  — hanya JSONL (direkomendasikan; terstruktur + metadata)
      "txt"    — hanya TXT per modul
      "both"   — gabungkan TXT + JSONL dengan deduplikasi berbasis source

    JSONL adalah default karena memiliki metadata eksplisit (title, source, content)
    yang sesuai format tugas dan menghindari duplikasi konten.
    """
    if mode == "jsonl":
        return load_jsonl(jsonl_path)
    if mode == "txt":
        return load_txt_dir(txt_dir)

    # mode == "both": gabungkan, deduplikasi content hash
    txt_docs = load_txt_dir(txt_dir)
    jsonl_docs = load_jsonl(jsonl_path)

    seen_hashes: set[int] = set()
    result = []
    for doc in jsonl_docs + txt_docs:  # jsonl lebih prioritas
        h = hash(doc.content.strip())
        if h not in seen_hashes:
            seen_hashes.add(h)
            result.append(doc)
    return result


if __name__ == "__main__":
    import sys
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    txt_dir = os.path.join(base, "data", "processed", "txt")
    jsonl_path = os.path.join(base, "data", "processed", "documents.jsonl")

    docs = load_corpus(txt_dir, jsonl_path)
    print(f"Loaded {len(docs)} documents")
    for d in docs:
        print(f"  [{d.doc_id}] {d.title[:60]} — {len(d.content):,} chars")

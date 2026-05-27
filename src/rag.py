"""
Pipeline RAG end-to-end.
Bisa dijalankan sebagai script CLI atau diimpor sebagai modul.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from chunker import chunk_documents
from embedder import embed_chunks, load_model
from generator import DEFAULT_LLM_MODEL, RAGAnswer, generate_with_llm, print_answer
from loader import load_corpus
from retriever import retrieve
from store import build_index, load_index, save_index

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TXT_DIR = os.path.join(BASE_DIR, "data", "processed", "txt")
JSONL_PATH = os.path.join(BASE_DIR, "data", "processed", "documents.jsonl")
INDEX_DIR = os.path.join(BASE_DIR, "data", "index")


class RAGPipeline:
    """
    Pipeline RAG yang dapat dikonfigurasi.
    Memuat index dari disk jika sudah ada; membangun jika belum.
    """

    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 100,
        top_k: int = 3,
        llm_model: str = DEFAULT_LLM_MODEL,
        embedding_model: str = "paraphrase-multilingual-MiniLM-L12-v2",
        score_threshold: float = 0.0,
        index_dir: str = INDEX_DIR,
        txt_dir: str = TXT_DIR,
        jsonl_path: str = JSONL_PATH,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.top_k = top_k
        self.llm_model = llm_model
        self.embedding_model_name = embedding_model
        self.score_threshold = score_threshold
        self.index_dir = index_dir
        self.txt_dir = txt_dir
        self.jsonl_path = jsonl_path

        self._model = None
        self._index = None
        self._chunks = None

    def build(self, force_rebuild: bool = False):
        """Build index dari korpus. Jika sudah ada dan force_rebuild=False, skip."""
        self._model = load_model(self.embedding_model_name)

        index_exists = os.path.exists(os.path.join(self.index_dir, "faiss.index"))
        if index_exists and not force_rebuild:
            print("Index sudah ada, memuat dari disk...")
            self._index, self._chunks = load_index(self.index_dir)
            return self

        print("Membangun index baru...")
        docs = load_corpus(self.txt_dir, self.jsonl_path)
        self._chunks = chunk_documents(docs, self.chunk_size, self.chunk_overlap)
        embeddings = embed_chunks(self._chunks, self._model)
        self._index = build_index(embeddings)
        save_index(self._index, self._chunks, self.index_dir)
        return self

    def ask(self, question: str) -> RAGAnswer:
        """Jawab pertanyaan menggunakan pipeline RAG."""
        if self._index is None or self._model is None:
            raise RuntimeError("Pipeline belum di-build. Panggil .build() terlebih dahulu.")

        retrieved = retrieve(
            question,
            self._index,
            self._chunks,
            self._model,
            top_k=self.top_k,
            score_threshold=self.score_threshold,
        )
        return generate_with_llm(question, retrieved, model_name=self.llm_model)

    def config_summary(self) -> dict:
        return {
            "embedding_model": self.embedding_model_name,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "top_k": self.top_k,
            "llm_model": self.llm_model,
            "score_threshold": self.score_threshold,
            "total_chunks": len(self._chunks) if self._chunks else None,
        }


def main():
    parser = argparse.ArgumentParser(description="RAG Modul Alpro IF Telkom University")
    parser.add_argument("--question", "-q", type=str, required=True, help="Pertanyaan")
    parser.add_argument("--top-k", type=int, default=3, help="Jumlah chunk yang diambil")
    parser.add_argument("--chunk-size", type=int, default=500)
    parser.add_argument("--chunk-overlap", type=int, default=100)
    parser.add_argument("--model", type=str, default=DEFAULT_LLM_MODEL, help="Groq model name")
    parser.add_argument("--rebuild", action="store_true", help="Paksa rebuild index")
    args = parser.parse_args()

    pipeline = RAGPipeline(
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        top_k=args.top_k,
        llm_model=args.model,
    ).build(force_rebuild=args.rebuild)

    result = pipeline.ask(args.question)
    print_answer(result)


if __name__ == "__main__":
    main()

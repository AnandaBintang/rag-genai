"""
Generator: Prompt RAG + Groq LLM.
Fallback ke mode retrieval-only jika tidak ada API key.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

from retriever import RetrievedChunk, format_context

load_dotenv()

DEFAULT_LLM_MODEL = "llama-3.3-70b-versatile"
FAST_LLM_MODEL = "llama-3.1-8b-instant"

RAG_PROMPT_TEMPLATE = """\
Anda adalah asisten akademik yang membantu mahasiswa memahami materi \
Algoritma dan Pemrograman (Go/Golang).

Jawab pertanyaan HANYA berdasarkan KONTEKS di bawah ini.
Jika informasi tidak tersedia di konteks, jawab dengan tepat: \
"Informasi tidak ditemukan dalam dokumen."
Jangan mengarang atau menambahkan informasi di luar konteks.
Sertakan sitasi [source: <chunk_id>] setelah setiap klaim yang bersumber dari konteks.

KONTEKS:
{context}

PERTANYAAN: {question}

JAWABAN:"""


@dataclass
class RAGAnswer:
    question: str
    answer: str
    sources: list[dict]  # [{chunk_id, source, score, rank}]
    model: str
    mode: str  # "llm" atau "retrieval_only"
    context_used: str


def build_prompt(question: str, retrieved: list[RetrievedChunk]) -> str:
    context = format_context(retrieved)
    return RAG_PROMPT_TEMPLATE.format(context=context, question=question)


def generate_retrieval_only(question: str, retrieved: list[RetrievedChunk]) -> RAGAnswer:
    """
    Mode tanpa LLM: gabungkan chunk relevan sebagai jawaban langsung.
    Berguna jika GROQ_API_KEY tidak tersedia atau resource terbatas.
    """
    if not retrieved:
        answer = "Tidak ada chunk relevan yang ditemukan untuk pertanyaan ini."
    else:
        parts = [f"[source: {r.chunk_id}]\n{r.content}" for r in retrieved]
        answer = "\n\n---\n\n".join(parts)

    return RAGAnswer(
        question=question,
        answer=answer,
        sources=[{"chunk_id": r.chunk_id, "source": r.source, "score": r.score, "rank": r.rank} for r in retrieved],
        model="retrieval-only",
        mode="retrieval_only",
        context_used=format_context(retrieved),
    )


def generate_with_llm(
    question: str,
    retrieved: list[RetrievedChunk],
    model_name: str = DEFAULT_LLM_MODEL,
    temperature: float = 0.1,
    max_tokens: int = 1024,
) -> RAGAnswer:
    """
    Generate jawaban menggunakan Groq LLM dengan konteks RAG.
    Fallback ke retrieval-only jika GROQ_API_KEY tidak ditemukan.
    """
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        print("GROQ_API_KEY tidak ditemukan. Fallback ke mode retrieval-only.")
        return generate_retrieval_only(question, retrieved)

    try:
        from groq import Groq
        client = Groq(api_key=api_key)

        prompt = build_prompt(question, retrieved)
        response = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        answer = response.choices[0].message.content.strip()

        return RAGAnswer(
            question=question,
            answer=answer,
            sources=[{"chunk_id": r.chunk_id, "source": r.source, "score": r.score, "rank": r.rank} for r in retrieved],
            model=model_name,
            mode="llm",
            context_used=format_context(retrieved),
        )

    except Exception as e:
        print(f"Error memanggil Groq API: {e}. Fallback ke retrieval-only.")
        return generate_retrieval_only(question, retrieved)


def print_answer(result: RAGAnswer):
    """Pretty-print hasil RAG untuk terminal/notebook."""
    print(f"\n{'='*60}")
    print(f"PERTANYAAN: {result.question}")
    print(f"MODEL     : {result.model} ({result.mode})")
    print(f"{'='*60}")
    print(f"\nJAWABAN:\n{result.answer}")
    print(f"\n{'─'*60}")
    print("SUMBER CHUNK YANG DIGUNAKAN:")
    for s in result.sources:
        print(f"  [{s['rank']}] {s['chunk_id']} | score={s['score']:.4f} | {s['source']}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    from store import load_index
    from embedder import load_model
    from retriever import retrieve

    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    index_dir = os.path.join(base, "data", "index")

    model = load_model()
    index, chunks = load_index(index_dir)

    question = "Apa itu for-loop di Go dan bagaimana sintaksnya?"
    retrieved = retrieve(question, index, chunks, model, top_k=3)
    result = generate_with_llm(question, retrieved)
    print_answer(result)

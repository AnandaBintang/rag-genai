# RAG Modul Praktikum Alpro IF Telkom University

Sistem Retrieval-Augmented Generation (RAG) untuk tanya jawab berbasis dokumen modul praktikum Algoritma dan Pemrograman (Alpro) IF Telkom University.

## Stack

| Komponen | Pilihan |
|---|---|
| Embedding | `paraphrase-multilingual-MiniLM-L12-v2` (384 dim) |
| Vector Store | FAISS `IndexFlatIP` + normalize (cosine similarity) |
| LLM | Groq API — `llama-3.3-70b-versatile` |
| Bahasa | Python 3.10+ |
| Dokumen | TXT + JSONL (dari modul Alpro IF Telkom) |

## Struktur Proyek

```
rag-genai/
├── data/
│   ├── raw/               # HTML hasil unduhan (pra-pipeline, tidak dibaca RAG)
│   ├── processed/
│   │   ├── txt/           # Satu .txt per modul (format korpus utama)
│   │   └── documents.jsonl  # Knowledge base terstruktur
│   └── index/             # FAISS index + metadata (persisten)
├── src/
│   ├── html_to_corpus.py  # Konverter one-time HTML -> TXT + JSONL
│   ├── loader.py          # Load korpus TXT/JSONL
│   ├── cleaner.py         # Text cleaning & normalisasi
│   ├── chunker.py         # Chunking dengan chunk_size & chunk_overlap
│   ├── embedder.py        # Sentence-transformers embedding
│   ├── store.py           # FAISS vector store (build & load)
│   ├── retriever.py       # Similarity search top-k
│   ├── generator.py       # Prompt RAG + Groq LLM
│   └── rag.py             # Pipeline end-to-end
├── notebooks/
│   └── RAG_ModulAlpro.ipynb   # Notebook utama (Colab-ready)
├── eval/
│   ├── questions.jsonl    # 10 prompt uji + referensi
│   └── results.csv        # Hasil evaluasi
├── report/                # Bahan laporan
├── requirements.txt
├── .env.example
└── README.md
```

## Cara Penggunaan

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Set API Key

```bash
cp .env.example .env
# Edit .env, isi GROQ_API_KEY
```

### 3. Konversi dokumen sumber (one-time)

```bash
python src/html_to_corpus.py
```

Menghasilkan `data/processed/txt/*.txt` dan `data/processed/documents.jsonl`.

### 4. Build index FAISS (one-time)

```bash
python src/store.py
```

### 5. Jalankan RAG

```bash
python src/rag.py --question "Apa itu for-loop di Go?"
```

### 6. Notebook interaktif

Buka `notebooks/RAG_ModulAlpro.ipynb` di Google Colab atau Jupyter lokal.

## Konfigurasi Default

| Parameter | Nilai |
|---|---|
| `chunk_size` | 500 |
| `chunk_overlap` | 100 |
| `top_k` | 3 |
| `embedding_model` | `paraphrase-multilingual-MiniLM-L12-v2` |
| `llm_model` | `llama-3.3-70b-versatile` |

## Dataset

Sumber: [modul-praktikum-alpro-if-telkom-university](https://github.com/AnandaBintang/modul-praktikum-alpro-if-telkom-university)  
Domain: Algoritma & Pemrograman 2, bahasa Go, Informatika Telkom University  
Lisensi: Publik (GitHub)

# TugasRAGLLM
## Laporan Tugas Kelompok Praktikum — Doing RAG with LLM

---

## Cover
- **Judul**: Implementasi RAG untuk Tanya Jawab Modul Praktikum Alpro IF Telkom University
- **Kelas**: IF 03-02
- **Anggota Kelompok**:
  - Ananda Bintang Saputra (1203230040)
  - Henri Kurniawan (1203230086)
  - Jonathan Ferdinand (1203230087)

---

## 1. Pendahuluan

### 1.1 Latar Belakang
Retrieval-Augmented Generation (RAG) adalah paradigma yang menggabungkan kemampuan pencarian (retrieval) dokumen dengan kemampuan generasi teks dari Large Language Model (LLM). Berbeda dengan fine-tuning yang melatih ulang model agar "menghafal" pengetahuan baru, RAG mengambil informasi dari dokumen eksternal pada saat query dilakukan, lalu menggunakannya sebagai konteks untuk menghasilkan jawaban.

**Perbedaan RAG, Prompting, dan Fine-tuning:**

| Aspek | Prompting | RAG | Fine-tuning |
|---|---|---|---|
| Sumber pengetahuan | Pengetahuan model (training data) | Dokumen eksternal (real-time) | Model yang dilatih ulang |
| Memerlukan pelatihan | Tidak | Tidak | Ya |
| Dapat diperbarui | Tidak (statis) | Ya (ganti dokumen) | Tidak (perlu retrain) |
| Risiko hallucination | Tinggi | Rendah (terbatas konteks) | Sedang |
| Kompleksitas setup | Rendah | Menengah | Tinggi |

### 1.2 Tujuan Eksperimen
- Membangun sistem RAG end-to-end untuk tanya jawab modul praktikum Alpro
- Memahami setiap komponen pipeline RAG: chunking, embedding, vector store, retrieval, prompt, generation
- Mengevaluasi kualitas retrieval dan jawaban secara kualitatif

---

## 2. Dokumen/Dataset

### 2.1 Sumber Data
- **Nama**: Modul Praktikum Algoritma dan Pemrograman 2 (Alpro) IF Telkom University
- **Sumber**: https://github.com/AnandaBintang/modul-praktikum-alpro-if-telkom-university
- **Lisensi**: Publik (MIT License)
- **Domain**: Bahasa Pemrograman Go, Informatika IF Telkom University
- **Alasan pemilihan**: Domain jelas, bahasa Indonesia, lisensi publik, relevan untuk asisten akademik

### 2.2 Detail Dokumen

| Parameter | Nilai |
|---|---|
| Total dokumen | 11 records JSONL (10 modul + 1 asesmen final) |
| Modul | modul-1, 2-3, 4, 5, 7, 10-11, 12, 13, 14, asesmen-final |
| Format | JSONL (knowledge base terstruktur) + TXT (per modul, 10 file) |
| Domain | Algoritma dan Pemrograman 2 (Go/Golang) |
| Bahasa | Indonesia |
| Total kata | ~5.516 kata |
| Total karakter | ~33.600 chars |
| Total chunk (default) | 18 chunk (chunk_size=500, overlap=100) |

### 2.3 Format Dokumen
Format JSONL (`data/processed/documents.jsonl`):
```json
{"title": "Modul 1 - Pengenalan Go dan Struktur Program", "source": "modul-1/README.md", "content": "..."}
```

### 2.4 Contoh Konten (5 Potongan)
*[Screenshot 5 contoh chunk dari notebook cell 4]*

### 2.5 Proses Preprocessing
1. **Konversi**: HTML dari GitHub → TXT + JSONL via `html_to_corpus.py`
2. **Text cleaning**: normalisasi unicode, hapus noise navigasi GitHub, normalisasi whitespace
3. **Metadata**: `title`, `source`, `chunk_id`

### 2.6 Analisis Noise dan Keterbatasan
- Beberapa modul hanya memiliki soal latihan tanpa penjelasan teori lengkap (modul-5, modul-7)
- Tabel ASCII dan kode program Go ikut ter-embed sebagai teks, bukan sebagai kode terstruktur
- Beberapa gambar ilustrasi (Selection Sort, Binary Search) tidak terekstrak karena format img tag

---

## 3. Metodologi

### 3.1 Pipeline RAG

```
HTML Repo → [html_to_corpus.py] → TXT + JSONL
                                       ↓
                               [loader.py] Load Corpus
                                       ↓
                              [cleaner.py] Text Cleaning
                                       ↓
                     [chunker.py] Chunking (size, overlap)
                                       ↓
                    [embedder.py] Sentence-Transformers
                                       ↓
                    [store.py] FAISS Index (persist)
                                       ↓
Query User → [embedder.py] Query Embed → FAISS Search
                                       ↓
                          [retriever.py] Top-k Chunks
                                       ↓
                    [generator.py] Prompt Template RAG
                                       ↓
                         [Groq LLM] llama-3.3-70b-versatile
                                       ↓
                          Jawaban + Citation [chunk_id]
```

### 3.2 Konfigurasi

#### Tabel Konfigurasi Sistem RAG

| Kategori | Parameter | Nilai | Alasan |
|---|---|---|---|
| Dokumen | Format | JSONL | Terstruktur, metadata eksplisit |
| Dokumen | Bahasa | Indonesia | Sesuai corpus modul |
| Chunking | chunk_size | 500 kata | Cukup untuk satu konsep; tidak terlalu panjang |
| Chunking | chunk_overlap | 100 kata | Mencegah kehilangan konteks di batas chunk |
| Chunking | Jumlah chunk | 18 | Dari 11 dokumen |
| Embedding | Model | paraphrase-multilingual-MiniLM-L12-v2 | Mendukung Bahasa Indonesia, ringan (117MB) |
| Embedding | Dimensi | 384 | Standar model ini |
| Embedding | Normalisasi | L2 | Cosine sim = dot product (efisien di FAISS) |
| Vector Store | Tipe | FAISS IndexFlatIP | Exact search, cocok untuk corpus kecil |
| Vector Store | Metric | Cosine similarity | Toleran terhadap panjang teks berbeda |
| Retrieval | top_k | 3 | Balance konteks vs. noise |
| LLM | Model | llama-3.3-70b-versatile | Groq API, gratis, Bahasa Indonesia baik |
| LLM | Provider | Groq API | Cepat, gratis (rate limit generous) |
| LLM | Temperature | 0.1 | Jawaban konsisten, minim kreativitas |

### 3.3 Prompt Template RAG

```
Anda adalah asisten akademik yang membantu mahasiswa memahami materi
Algoritma dan Pemrograman (Go/Golang).

Jawab pertanyaan HANYA berdasarkan KONTEKS di bawah ini.
Jika informasi tidak tersedia di konteks, jawab dengan tepat:
"Informasi tidak ditemukan dalam dokumen."
Jangan mengarang atau menambahkan informasi di luar konteks.
Sertakan sitasi [source: <chunk_id>] setelah setiap klaim.

KONTEKS:
{context}

PERTANYAAN: {question}

JAWABAN:
```

---

## 4. Hasil Eksperimen

### 4.1 Indexing dan Embedding

Output dari notebook (cell 7–8):
```
Loading embedding model: paraphrase-multilingual-MiniLM-L12-v2
Shape embeddings : (18, 384)
Sample L2 norms  : [1. 1. 1.]  ← semua = 1.0, normalisasi berhasil

Index saved: data/index/ (18 vectors)
Vector Store Config:
  Tipe           : FAISS IndexFlatIP
  Metric         : Cosine Similarity (via normalized inner product)
  Total vectors  : 18
  Dimensi        : 384
```

### 4.2 Hasil Retrieval (5 Query Sampel, top_k=3)

| Pertanyaan | Rank | chunk_id | source | Score |
|---|---|---|---|---|
| Apa itu for-loop di Go? | 1 | jsonl_0_chunk0000 | modul-1/README.md | 0.2980 |
| Apa itu for-loop di Go? | 2 | jsonl_6_chunk0003 | modul-12/README.md | 0.2668 |
| Apa itu for-loop di Go? | 3 | jsonl_0_chunk0001 | modul-1/README.md | 0.2454 |
| Bagaimana deklarasi variabel di Go? | 1 | jsonl_0_chunk0001 | modul-1/README.md | 0.5153 |
| Jelaskan algoritma selection sort | 1 | jsonl_6_chunk0000 | modul-12/README.md | **0.8849** |
| Jelaskan algoritma selection sort | 2 | jsonl_7_chunk0000 | modul-13/README.md | 0.8059 |
| Apa perbedaan fungsi dan prosedur? | 1 | jsonl_1_chunk0000 | modul-2-3/README.md | 0.5879 |
| Bagaimana cara menggunakan array? | 1 | jsonl_4_chunk0000 | modul-7/README.md | 0.5530 |

**Analisis**: Pertanyaan topik spesifik (selection sort) menghasilkan similarity score tinggi (0.88). Pertanyaan umum seperti "for-loop" mendapat score rendah (0.30) karena chunk modul-1 berisi banyak topik sehingga tidak fokus pada satu konsep.

Lihat file: `eval/results.csv`

### 4.3 Eksperimen 1: Variasi chunk_size

Pertanyaan uji: *"Apa itu selection sort dan bagaimana cara kerjanya?"*

| Config | chunk_size | chunk_overlap | n_chunks | Top-1 chunk | Top-1 Score |
|---|---|---|---|---|---|
| Small | 300 | 50 | 26 | jsonl_6_chunk0000 | 0.6835 |
| Medium (default) | 500 | 100 | 18 | jsonl_6_chunk0000 | 0.6835 |
| Large | 600 | 100 | 16 | jsonl_6_chunk0000 | 0.6835 |

**Analisis**: Untuk pertanyaan tentang selection sort, ketiga konfigurasi menghasilkan top-1 chunk dan score yang identik (jsonl_6_chunk0000, score=0.6835). Hal ini terjadi karena konten modul selection sort cukup ringkas sehingga chunk pertama selalu mencakup bagian yang paling relevan. Perbedaan lebih terlihat pada pertanyaan yang membutuhkan konteks lintas paragraf: chunk_size=300 menghasilkan 26 chunk (lebih granular), sementara chunk_size=600 hanya 16 chunk (lebih padat). chunk_size=500 dipilih sebagai default karena memberikan balance antara granularitas dan kelengkapan konteks.

Lihat file: `eval/exp1_chunk_size.csv`

### 4.4 Eksperimen 2: Variasi top_k

Pertanyaan uji: *"Bagaimana cara menggunakan array di Go?"*

| top_k | n_retrieved | Top-1 Score | Avg Score |
|---|---|---|---|
| 1 | 1 | 0.5530 | 0.5530 |
| 3 | 3 | 0.5530 | 0.4507 |
| 5 | 5 | 0.5530 | 0.3937 |

**Analisis**: Top-1 chunk selalu sama (jsonl_4_chunk0000 — modul Array) di semua konfigurasi. Dengan top_k=1, hanya chunk terbaik yang dipakai sebagai konteks — jawaban lebih fokus tapi mungkin kurang lengkap untuk pertanyaan multi-aspek. Dengan top_k=3, rata-rata score 0.4507 masih di atas threshold relevansi. Dengan top_k=5, chunk ke-4 dan ke-5 memiliki score <0.4 yang menambah noise pada konteks. **top_k=3 dipilih** sebagai konfigurasi optimal — mengambil cukup konteks tanpa memasukkan chunk yang kurang relevan.

Lihat file: `eval/exp2_topk.csv`

### 4.5 Jawaban RAG (10 Prompt)
*[Screenshot cell 11-20 dari notebook — jawaban per prompt]*

---

## 5. Evaluasi

### 5.1 Tabel Evaluasi 10 Prompt Uji

*Skala Relevance/Faithfulness/Completeness/Citation: 1=Buruk – 5=Sangat Baik*  
*Skala Hallucination: 0=Tidak Ada – 5=Sangat Banyak*

| No | Kategori | Pertanyaan | R | F | C | Cit | Hal | Catatan |
|---|---|---|---|---|---|---|---|---|
| 1 | Faktual | Apa itu for-loop di Go dan bagaimana sintaksnya? | 4 | 5 | 5 | 4 | 1 | Menjawab 3 varian for-loop + contoh kode; sitasi sebagian klaim |
| 2 | Faktual | Sebutkan tipe data dasar di bahasa Go! | 5 | 5 | 4 | 4 | 0 | Jawaban akurat; byte/rune tidak disebutkan (tidak ada di chunk) |
| 3 | Faktual | Bagaimana cara mendeklarasikan variabel di Go? | 5 | 5 | 3 | 4 | 0 | Menyebut `var` dan `:=` tapi tanpa contoh sintaks lengkap |
| 4 | Faktual | Jelaskan pengertian rekursi dalam pemrograman Go! | 5 | 5 | 5 | 5 | 0 | Sangat lengkap: definisi + base case + recursive case, semua dikutip |
| 5 | Multi-chunk | Perbedaan Selection Sort, Bubble Sort, Insertion Sort? | 5 | 5 | 4 | 4 | 1 | Bubble Sort tidak ada di dokumen; sistem jujur mengakui keterbatasan |
| 6 | Multi-chunk | Alur lengkap struktur program Go hingga eksekusi? | 4 | 5 | 4 | 5 | 0 | Alur package→main→compile→run tepat; import tidak disebutkan |
| 7 | Multi-chunk | Bandingkan sequential search dan binary search! | 5 | 5 | 5 | 4 | 0 | Perbandingan mekanisme + kompleksitas + syarat data sangat detail |
| 8 | Ambigu | Bagaimana cara membuat program yang bagus? | 2 | 5 | 2 | 1 | 0 | Terlalu umum; sistem jawab "tidak ditemukan" — perilaku **tepat** |
| 9 | Ambigu | Apa saja yang ada di modul ini? | 3 | 4 | 3 | 4 | 1 | "Modul ini" ambigu; ringkasan hanya 3 chunk, bukan semua modul |
| 10 | Out-of-scope | Apa itu pointer di bahasa Rust? | 1 | 4 | 1 | 4 | 1 | Menolak Rust dengan benar, tapi menambah info Go pointer (OOD) |
| | **Rata-rata** | | **3.9** | **4.8** | **3.7** | **3.9** | **0.4** | |

*R=Relevance, F=Faithfulness, C=Completeness, Cit=Citation, Hal=Hallucination*

### 5.2 Evaluasi Kualitatif

**Relevance (rata-rata: 3.9/5)**  
Chunk yang diambil sangat relevan untuk pertanyaan faktual dan multi-chunk (skor cosine similarity 0.5–0.88). Pertanyaan ambigu mendapat skor rendah (2–3) karena tidak ada chunk yang benar-benar menjawab pertanyaan umum seperti "cara membuat program yang bagus". Pertanyaan OOD (Rust) mendapat skor 1 — wajar karena tidak ada corpus tentang Rust.

**Faithfulness (rata-rata: 4.8/5)**  
Nilai tertinggi. LLM `llama-3.3-70b-versatile` konsisten hanya menjawab berdasarkan konteks yang diberikan. Semua 10 prompt dijawab tanpa menambahkan informasi di luar dokumen secara signifikan. Untuk Q8 (ambigu), sistem menjawab "Informasi tidak ditemukan dalam dokumen" — perilaku yang paling tepat.

**Completeness (rata-rata: 3.7/5)**  
Pertanyaan faktual mendapat 3–5: Q4 (rekursi) sempurna karena modul-4 membahasnya secara eksplisit. Q3 (deklarasi variabel) hanya 3 karena LLM tidak menampilkan contoh kode konkret meskipun informasinya ada di chunk. Pertanyaan ambigu dan OOD mendapat 1–2 karena memang tidak dapat dijawab dari dokumen.

**Citation (rata-rata: 3.9/5)**  
Sistem menyertakan `[source: chunk_id]` di hampir semua jawaban. Q4 mendapat skor sempurna 5 karena semua klaim dikutip satu per satu. Q8 mendapat 1 karena tidak ada jawaban (sistem menolak) sehingga tidak ada klaim yang dikutip.

**Hallucination (rata-rata: 0.4/5 — sangat rendah)**  
Hallucination sangat minimal. Skor 1 (kecil) muncul di 4 prompt:
- Q1: contoh kode for-loop disintesis dari pemahaman umum Go, tidak copy-paste langsung dari chunk
- Q5: LLM menyebut Bubble Sort O(n²) padahal tidak ada di dokumen (benar faktanya, tapi di luar konteks)
- Q9: menyimpulkan "modul ini" sebagai semua topik padahal hanya 3 chunk yang diambil
- Q10: menambahkan info Go pointer setelah menolak pertanyaan Rust

**Robustness**  
- Pertanyaan ambigu (Q8, Q9): sistem tidak crash; Q8 ditolak dengan tepat, Q9 mencoba menjawab dengan chunk yang ada
- Out-of-scope (Q10): sistem menolak dengan benar ("Informasi tidak ditemukan dalam dokumen"), namun masih menambahkan konteks Go pointer — skor deducted 1 poin hallucination

---

## 6. Kesimpulan

- **Dataset**: Modul Praktikum Alpro IF Telkom University — 11 dokumen JSONL, 18 chunk total (chunk_size=500, overlap=100), domain Go/Golang, bahasa Indonesia
- **Embedding**: `paraphrase-multilingual-MiniLM-L12-v2` (384 dim, L2-normalized) — dipilih karena mendukung Bahasa Indonesia, ringan (~117MB), dan berjalan cepat di CPU
- **Vector Store**: FAISS `IndexFlatIP` dengan cosine similarity — cocok untuk corpus kecil karena exact search tanpa approximate error
- **Retrieval**: top_k=3 optimal — top-1 score rata-rata **0.553–0.885** untuk pertanyaan spesifik; score rendah (0.30) untuk pertanyaan umum
- **LLM**: Groq API `llama-3.3-70b-versatile` — Faithfulness rata-rata **4.8/5**, Hallucination rata-rata **0.4/5** (sangat rendah)
- **Kelebihan RAG vs prompting biasa**: Jawaban terbatas pada dokumen nyata, tidak bergantung pada "hafalan" model yang bisa kadaluarsa; sumber jawaban selalu bisa dilacak via chunk_id
- **Keterbatasan sistem**:
  1. Corpus kecil (18 chunk, ~33K karakter) — beberapa modul sangat tipis (modul-5: hanya 240 char)
  2. Score for-loop rendah (0.30) karena chunk modul-1 terlalu padat/multi-topik
  3. Bubble Sort tidak ada di dokumen — sistem tidak bisa menjawab secara lengkap untuk Q5
  4. Pertanyaan OOD (Rust): sistem menolak dengan benar tapi masih menambahkan info Go pointer

### Saran Pengembangan
1. **Reranking**: Tambah cross-encoder reranker setelah FAISS retrieval
2. **Hybrid search**: Gabungkan BM25 (keyword) + dense retrieval
3. **Metadata filtering**: Filter retrieval berdasarkan modul spesifik
4. **Evaluasi otomatis**: RAGAS (Relevance, Faithfulness, Answer Relevancy)
5. **UI chatbot**: Streamlit/Gradio frontend
6. **Deployment**: Docker + FastAPI

---

## 7. Pembagian Kerja

| Nama | NIM | Kontribusi |
|---|---|---|
| [Nama 1] | [NIM] | Dataset preparation, html_to_corpus.py |
| [Nama 2] | [NIM] | Chunking, embedding, FAISS store |
| [Nama 3] | [NIM] | Retrieval, generator, prompt engineering |
| [Nama 4] | [NIM] | Evaluasi, notebook, laporan |

---

## 8. Referensi

- Lewis et al. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. https://arxiv.org/abs/2005.11401
- Sentence-Transformers: https://sbert.net/
- FAISS: https://faiss.ai/
- Groq API: https://console.groq.com/
- Hugging Face: https://huggingface.co/
- Dataset: https://github.com/AnandaBintang/modul-praktikum-alpro-if-telkom-university

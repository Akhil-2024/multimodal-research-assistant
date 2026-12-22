# Multimodal Information Retrieval Using Deep Learning and RAG

**Graduate-level AI/ML information-retrieval project** integrating pretrained neural embeddings, lexical retrieval, rank fusion, neural reranking, cross-modal search, and evidence-grounded question answering.

[![Tests](https://github.com/Akhil-2024/multimodal-research-assistant/actions/workflows/tests.yml/badge.svg)](https://github.com/Akhil-2024/multimodal-research-assistant/actions/workflows/tests.yml)

**Stack:** Python, PyTorch, Sentence Transformers, CLIP, FAISS, BM25, cross-encoder, FastAPI, Streamlit, SQLite, optional OpenAI-compatible generation (OpenAI SDK), Docker.

## Problem statement and contribution

Keyword search misses paraphrases; dense search may miss exact terminology, measurements and identifiers. Image-only or PDF-only systems also cannot retrieve across modalities. This work combines separate lexical and neural retrieval channels, merges comparable ranks instead of incomparable raw scores, and optionally reranks text passages using a jointly encoded query-document pair. The retrieved evidence is then provided to a grounded answer-generation workflow with source provenance and bounded conversation context.

The original project already supported CLIP cross-modal retrieval, MiniLM semantic PDF search, FAISS, recommendations and SQLite conversations. **Version 2 upgrades that implementation in place:** no legacy source files or original screenshots are removed.

## Architecture

```mermaid
flowchart TD
    A[PDF / CSV / Image] --> B[Parse PDF pages / serialize CSV rows / decode RGB images]
    B --> C[Text chunks and table rows]
    B --> D[Images and optional captions]
    C --> E[MiniLM text embeddings]
    C --> F[CLIP text embeddings]
    D --> G[CLIP image embeddings]
    C --> H[BM25 text index]
    D --> I[BM25 caption index]
    E --> J[Text FAISS exact index]
    F --> K[Shared CLIP FAISS index]
    G --> K
    Q[Text query] --> L[Dense and sparse candidate retrieval]
    H --> L
    I --> L
    J --> L
    K --> L
    L --> M[Reciprocal Rank Fusion]
    M --> N[Optional cross-encoder rerank: text only]
    N --> O[Ranked evidence with page or row references]
    X[Image query] --> K
    K --> P[Cross-modal hits / similar-item recommendations]
    S[Recent user question in SQLite] --> Q
    O --> R[Evidence context with numbered references]
    R --> T[Optional LLM / extractive fallback]
    T --> U[Validate citation IDs and return trace]
    U --> V[FastAPI and Streamlit]
    P --> V
```

### Supported functionality

| Component | Implementation |
|---|---|
| Text-to-text semantic retrieval | MiniLM normalized dense vectors in FAISS |
| Text-to-image, image-to-image, image-to-text | CLIP image/text shared embedding space |
| Sparse retrieval | Okapi BM25 for PDF/CSV passages and image captions |
| Hybrid search | Reciprocal Rank Fusion (RRF), with per-channel rank and score |
| Reranking | Optional pretrained MS MARCO MiniLM cross-encoder, text-target candidates only |
| Table retrieval | UTF-8 CSV rows encoded as header=value text with row references |
| RAG | Bounded numbered evidence context; optional LLM or extractive response |
| Citation validation | Reject invalid or absent numbered citations from generation and return computed excerpts |
| Follow-ups | SQLite session history; conservative local expansion for pronoun-dependent questions |
| Observability | Retrieval channels, plan options, request latency and citation checks in response JSON |
| Evaluation | Recall@K, Precision@K, MRR@K, nDCG@K, hit rate, citation-ID validity and latency |
| Persistence | FAISS + JSON + image assets + SQLite; exact NumPy index fallback for tests |
| API/UI | Existing endpoints preserved; CSV ingestion and retrieval controls added |

No full PDF table-structure extraction or OCR is claimed. CSV row retrieval is evidence lookup, **not** a numerical table-analysis engine. Image contents are retrieved, not directly used as visual LLM input; RAG answers use indexed textual evidence only.

## Mathematical methodology

### 1. Neural embeddings and cosine similarity

A pretrained MiniLM encoder maps text to a dense vector. CLIP uses contrastive pretraining to map images and texts into a common representation. We use pretrained models, **not** custom fine-tuned weights.

`cosine(q,d) = (q · d) / (||q|| ||d||)`

With L2 normalization, the inner product equals cosine similarity. FAISS IndexFlatIP is exact exhaustive search; the NumPy fallback also computes exact dot products. Raw scores from MiniLM, CLIP and BM25 have different meaning and are never directly averaged.

### 2. BM25 lexical retrieval

`BM25(q,d) = Σ IDF(t) × [f(t,d)(k1+1)] / [f(t,d)+k1(1-b+b|d|/avgdl)]`

Parameters: k1 = 1.5, b = 0.75. Positive IDF uses log(1 + (N-df+0.5)/(df+0.5)). The method rewards rare matching terms, saturates repeated tokens and normalizes document length. Image captions can provide lexical matches; uncaptained images rely on CLIP.

### 3. Rank fusion

`RRF(d) = Σ 1 / (60 + rank_channel(d))`

Retrieve a candidate pool from each enabled channel, fuse item IDs, then take top results. A channel's rank and raw score are preserved for inspection. Hybrid retrieval is not guaranteed to outperform every component.

### 4. Cross-encoder reranking

A bi-encoder independently embeds query and document, enabling reusable indexes. A cross-encoder jointly processes (query, passage) and scores alignment; this is more expensive, so it reranks only a bounded text candidate pool (max 100). It is optional and never applied to image pixels.

### 5. RAG and citation handling

The reporter constructs a capped context from numbered retrieved passages. The optional LLM must cite bracketed source IDs. Invalid or missing references trigger an extractive fallback with actual excerpts. Citation-ID validity verifies references exist, **not** factual entailment or answer faithfulness. Similarity scores are not calibrated confidence. No key is needed for retrieval-only responses.

## Run locally (Windows CMD)

Python 3.11 recommended. In the existing checkout, run `git pull origin main`; otherwise:

```bat
git clone https://github.com/Akhil-2024/multimodal-research-assistant.git
cd multimodal-research-assistant
py -3.11 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt
python -m uvicorn backend.api:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000/docs**. In another terminal from the same checkout:

```bat
.venv\Scripts\activate.bat
python -m streamlit run frontend\multimodal_app.py
```

Open **http://localhost:8501**. First neural indexing/query downloads MiniLM and CLIP weights; optional reranking downloads the cross-encoder. A CPU works for small demos.

Optional generated RAG answers: set the key in the **backend** terminal before starting Uvicorn. Never commit secrets.

```bat
set "OPENAI_API_KEY=YOUR_KEY"
set "OPENAI_MODEL=gpt-4.1-mini"
set "RERANK_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2"
```

Use trusted local data. A remote LLM receives the question and retrieved passages, which may contain sensitive information. Existing FAISS/metadata files with the same default embedding models remain compatible. If changing models or index backends, choose a new DATA_DIR and re-index.

## Demonstration

1. Upload a text-based research PDF and 3+ relevant photos/diagrams. Add useful captions for images.
2. Upload [sample table](experiments/demo_table.csv) via CSV ingestion.
3. Search "magnetic localization" with text target. Compare dense, sparse and hybrid.
4. Enable cross-encoder reranking on a text-target query and inspect scores.
5. Search "wind turbine" against images and upload an image as a reverse-search query.
6. Ask about the CSV (example: "North facility particulate emissions") and inspect its row reference.
7. Ask a PDF question, then a follow-up such as "How does it work?". Inspect retrieval query, numbered sources, trace and citation check.
8. Click similar-item recommendation; original item is excluded.

## API reference

| Method | Route | Details |
|---|---|---|
| GET | /health | Counts, vector backend and LLM configuration |
| POST | /documents/pdf | Multipart PDF, up to 300 pages and 5,000 chunks |
| POST | /documents/csv | Multipart UTF-8 CSV, up to 5,000 data rows |
| POST | /documents/image | Multipart image and optional caption |
| POST | /search/text | query, top_k, modality, method, rerank |
| POST | /search/image | Multipart image, top_k, modality |
| GET | /recommend/{item_id} | Similar CLIP items |
| POST | /chat | question, session_id, top_k, method, rerank |
| GET/DELETE | /sessions/{session_id} | Read/clear session history |
| GET | /assets/{item_id} | Image preview |

Text search body:

```json
{"query":"magnetic localization", "modality":"text",
 "method":"hybrid", "top_k":5, "rerank":true}
```

Methods: dense, sparse, hybrid (default); modalities: text, image, all. Cross-encoder reranking requires text target. Upload cap defaults to 20 MB. Query values undergo request validation. Each result carries its source filename, page/CSV row when available, score and retrieval channel; search and chat return a trace.

## Experiments and reproducibility

### Executed baseline experiment (offline)

The included original authored engineering-text corpus has **12 snippets, 14 labeled queries, top K=3**. The dense proxy uses deterministic character-trigram hashing, **not** MiniLM or CLIP. It compares retrieval logic using real BM25 and rank fusion.

| Method | Recall@3 | MRR@3 | nDCG@3 |
|---|---:|---:|---:|
| Non-neural character-hash dense proxy | 0.9643 | 0.9643 | 0.9562 |
| BM25 | 1.0000 | 1.0000 | 0.9943 |
| Hybrid proxy + BM25 (RRF) | 1.0000 | 1.0000 | 0.9943 |

The synthetic corpus is very easy; BM25 and hybrid tie here. These scores cannot establish real-world quality or neural model performance. [Raw per-query results](experiments/results_offline.json) include precision, hit rate, citation-ID check and median latency. Latency is local to the experiment, not production throughput.

```bash
python -m unittest discover -s tests -p test_upgrade.py -v
python -m experiments.evaluate
# Full pretrained MiniLM and cross-encoder evaluation after installing weights:
python -m experiments.evaluate --real-model --rerank
```

For real CLIP evaluation both directions, provide a labeled image/caption manifest with paths relative to the manifest: `{"items":[{"id":"a","image":"images/a.png","caption":"a wind turbine"},{"id":"b","image":"images/b.png","caption":"a mobile robot"}]}`. Use more independently labeled pairs for meaningful results.

```bash
python -m experiments.evaluate_clip path/to/manifest.json --k 5 --output results_clip.json
```

For independent generated-answer evaluation, the RAG export script records real questions, answer text, retrieved contexts and optional reference answers in JSONL suitable for downstream evaluator preparation (e.g. RAGAS). Start API and index the matching documents first.

```bash
python -m experiments.export_rag --questions path/to/questions.json --output rag_eval.jsonl
```

**Verified locally:** nine new integration tests passed using deterministic test encoders and the NumPy vector backend, including actual PDF parsing, BM25/hybrid search, reranking contract, CSV/row index, image retrieval API, persistence, citation fallback, session expansion and metric math. The old pytest suite is preserved; CI is configured to run both suites with installed FAISS. **Not verified here:** actual pretrained inference (PyTorch/FAISS/model weights unavailable in this execution environment), live LLM calls, independently evaluated faithfulness/RAGAS scores, real-model CLIP benchmark, browser rendering and Docker build. These require a correctly configured local environment. Do not claim they were measured.

## Repository structure

- `backend/platform.py`: orchestration, ingest, retrieval, recommendations, memory, RAG.
- `backend/retrieval.py`: BM25, RRF, reranking, follow-up query expansion.
- `backend/vector_index.py`: FAISS/NumPy exact index backends.
- `backend/evidence.py`: context construction, provenance, citation-ID checks.
- `backend/api.py`, `frontend/multimodal_app.py`: API and UI.
- `experiments/`: original corpus, retrieval and CLIP evaluations, RAG export, measured offline results.
- `tests/`: existing and new integration checks.
- `docs/upgrade_report.md`: academic methodology, experimental interpretation and interview preparation.
- Older PDF-only prototype files remain for history.

## Limitations and future research

Prototype intended for trusted single-process local use. No auth, multi-tenant access isolation, rate limiting, OCR, image-grounded answer generation or robust whole-index transactional persistence. Word-aware character chunks are not tokenizer-aligned; CLIP receives the first 200 characters of text passages. Very large indexes need an ANN index and scalable storage. Stronger evaluation needs a labeled independent multimodal dataset, real model benchmarks, document-level splits, adversarial citation checking and semantic faithfulness evaluation. Optional Docker files are retained but deployment is not claimed.

## Resume-ready description (after reproducing)

**Multimodal Information Retrieval Using Deep Learning and RAG | PyTorch, CLIP, MiniLM, FAISS, BM25, FastAPI**

- Developed a multimodal retrieval framework integrating pretrained CLIP and MiniLM embeddings with BM25 lexical retrieval and reciprocal rank fusion for image, PDF and CSV search.
- Implemented optional cross-encoder reranking, citation-aware RAG, conversational query expansion and a reproducible retrieval evaluation framework using Recall@K, MRR and nDCG.

Do not claim model fine-tuning, real-model accuracy, RAGAS faithfulness scores or cloud deployment without actually running those experiments.

**Author:** Akhilesh Kumar Patel · M.Tech Control & Automation, IIT Delhi

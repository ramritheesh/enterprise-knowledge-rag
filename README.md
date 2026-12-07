# Enterprise Knowledge Intelligence Platform (RAG)

A full-stack Retrieval-Augmented Generation (RAG) prototype for uploading internal `.txt`, `.pdf`, and `.docx` documents, indexing overlapping text chunks in ChromaDB (`all-MiniLM-L6-v2`), retrieving context via hybrid vector + keyword Reciprocal Rank Fusion (`RRF_K = 60`), and generating grounded answers with source citations via local Ollama (`qwen2.5:0.5b`) and deterministic policy-rule handling.

![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector%20Store-purple)
![SentenceTransformers](https://img.shields.io/badge/Embeddings-all--MiniLM--L6--v2-FF9D00)
![Ollama](https://img.shields.io/badge/Ollama-qwen2.5%3A0.5b-111111)
![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)

> **Default Branch Note:** This repository currently uses **`master`** as its default branch.

---

## Problem Statement

Searching across HR handbooks and operational documents manually is slow, while ungrounded LLM prompts easily fabricate leave rules or cite nonexistent sections. This prototype ingests local documents into ChromaDB, combines semantic vector search with keyword overlap via Reciprocal Rank Fusion, applies abstention thresholds when evidence is weak, and returns source snippets alongside generated answers.

---

## Key Features (Verified in Code)

- **Document Ingestion & Validation (`app/main.py`, `app/ingestion/loader.py`):** Accepts `.txt` (UTF-8), `.pdf` (`pypdf`), and `.docx` (`python-docx`, including tables) up to `2 MB` (`MAX_FILE_SIZE`), sanitizes uploaded filenames, blocks duplicate filenames (`409`), and rolls back failed uploads/deletions across disk and ChromaDB.
- **Text Chunking & Embeddings (`app/ingestion/vector_store.py`, `app/ingestion/chunker.py`):** `app/ingestion/vector_store.py` overrides `chunker.py`'s function defaults (`chunk_size=500`, `overlap=50`) with the active runtime configuration `CHUNK_SIZE = 150` characters and `CHUNK_OVERLAP = 30` characters, and embeds chunks via `SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")` in ChromaDB cosine space (`hnsw:space: cosine`).
- **Implemented Hybrid Search with RRF (`app/ingestion/hybrid_search.py`, `vector_store.py`):** Combines top ChromaDB cosine vector results with token-overlap `keyword_search` via `reciprocal_rank_fusion` (`RRF_K = 60`) in `hybrid_search_documents()`, invoked by `answer.py:_retrieve_documents()`.
- **Deterministic Leave-Policy Rules & Ollama Generation (`app/generation/answer.py`):**
  - Intercepts work-from-home allowance queries (`ABSTENTION_ANSWER`) and 8 explicit `Acme_Employee_Leave_Policy` query patterns (`_answer_from_explicit_policy`, `PARENTAL_LEAVE_ANSWER`, `REMOTE_WORK_ANSWER`) deterministically in Python without invoking Ollama.
  - For general queries, filters matches by semantic cosine distance (`MAX_DISTANCE = 0.55`, `MAX_DISTANCE_GAP = 0.20`, up to `MAX_CONTEXT_CHUNKS = 3`) and sends the prompt to local Ollama (`http://localhost:11434/api/chat`, `qwen2.5:0.5b`, `temperature=0`), returning deduplicated source passages.
- **No Cross-Encoder Reranker:** Ranking relies strictly on ChromaDB cosine distances, keyword overlap, and RRF (`RRF_K = 60`); no dedicated reranking model is implemented.
- **React UI (`frontend/src/App.jsx`):** Connects to `http://127.0.0.1:8000` for document upload, listing, deletion, and RAG question answering.

---

## System Architecture

```mermaid
flowchart TD
    UI["React 19 + Vite UI (frontend/)"] -->|REST JSON / Multipart| API["FastAPI Backend (app/main.py)"]
    API -->|Extract TXT / PDF / DOCX| Loader["loader.py + chunker.py (150 chars / 30 overlap)"]
    Loader --> DB[("ChromaDB: data/chroma_db + all-MiniLM-L6-v2")]

    API -->|POST /ask| Ret["hybrid_search_documents()"]
    DB -->|Cosine Search + Keyword Overlap| RRF["Reciprocal Rank Fusion (RRF_K = 60)"]
    RRF --> Rules{"Deterministic Policy & Distance Gate"}
    Rules -->|Explicit Policy Match / Undefined Topic| Direct["Direct Rule Response or Abstention"]
    Rules -->|Best Distance <= 0.55| Ollama["Ollama API (qwen2.5:0.5b @ localhost:11434)"]
    Ollama --> Resp["Answer + Deduplicated Sources"]
```

---

## Screenshots

### Application Dashboard
![Enterprise Knowledge Intelligence Platform Dashboard](screenshots/dashboard.png)

### RAG Question Answering
![RAG Question Answering with Supporting Sources](screenshots/rag-answer.png)

### Knowledge Library
![Knowledge Library and Document Management](screenshots/knowledge-library.png)

### API Documentation
![FastAPI Swagger API Documentation](screenshots/api-docs.png)

---

## Technology Stack & Project Structure

- **Backend & RAG:** Python (`.python-version`), FastAPI, Uvicorn, Pydantic, ChromaDB, `sentence-transformers` (`all-MiniLM-L6-v2`), `pypdf`, `python-docx`, `requests`, Ollama (`qwen2.5:0.5b`)
- **Frontend:** React `19.2`, Vite `8.3`, `oxlint`
- **Testing & Evaluation:** `pytest` (in `tests/`), custom retrieval & answer evaluation scripts (`evaluate_retrieval.py`, `evaluate_answers.py`, `run_evaluation.py`)

```text
enterprise-knowledge-rag/
├── app/
│   ├── main.py                              # FastAPI app (/health, /ask, /documents, /upload)
│   ├── generation/
│   │   └── answer.py                        # Hybrid retrieval dispatch, policy rules, Ollama client
│   └── ingestion/
│       ├── loader.py                        # TXT, PDF, DOCX extraction
│       ├── chunker.py                       # Paragraph/sentence overlap chunker
│       ├── hybrid_search.py                 # Keyword search & RRF (RRF_K = 60)
│       ├── vector_store.py                  # ChromaDB setup (150/30 chunking) & hybrid search
│       └── vector_store_backup.py           # Older backup copy
├── data/documents/                          # Sample policy & upload test documents
├── frontend/                                # React 19 + Vite UI
├── reports/                                 # Saved JSON evaluation outputs
├── screenshots/                             # Captured UI & Swagger screenshots
├── tests/                                   # 4 pytest modules (30 test functions total)
├── evaluate_retrieval.py                    # Hit@5 & MRR evaluator
├── evaluate_answers.py                      # Fact-group & abstention evaluator
├── run_evaluation.py                        # Combined evaluation runner
└── README.md
```

---

## Setup & Installation

> **Dependency File Limitation:** Neither `requirements.txt` nor `pyproject.toml` is committed in this repository; Python dependencies must be installed manually.

### Prerequisites
- Python `3.12+` (`.python-version` committed in repo)
- Node.js and `npm`
- [Ollama](https://ollama.com/download) with `qwen2.5:0.5b` pulled

### 1. Backend Environment Setup
```bash
git clone https://github.com/ramritheesh/enterprise-knowledge-rag.git
cd enterprise-knowledge-rag

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install fastapi uvicorn python-multipart pypdf python-docx chromadb sentence-transformers requests pytest
```

### 2. Start Local Ollama (Terminal 1)
Pull the local LLM and start Ollama in its own terminal (keep running at `http://localhost:11434`):
```bash
ollama pull qwen2.5:0.5b
ollama serve
```

### 3. Start the FastAPI Backend (Terminal 2)
From the repository root:
```bash
source .venv/bin/activate
python -m uvicorn app.main:app --reload
```
- Backend URL: `http://127.0.0.1:8000` (Swagger UI at `http://127.0.0.1:8000/docs`)

### 4. Start the Frontend (Terminal 3 — `enterprise-knowledge-rag/frontend`)
```bash
cd frontend
npm install
npm run dev
```
- Frontend dev server runs at `http://localhost:5173` (allowed in `app/main.py` CORS config).

---

## API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Service health status |
| `POST` | `/ask` | Run retrieval + answer pipeline (`question`, `top_k` in `1..5`) |
| `GET` | `/documents` | List files in `data/documents/` and ChromaDB indexing state |
| `POST` | `/upload` | Upload `.txt`, `.pdf`, or `.docx` (`<= 2 MB`) and index into ChromaDB |
| `DELETE` | `/documents/{filename}` | Remove document from disk and delete its chunks from ChromaDB |

*Example query:*
```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "How many annual leave days do employees receive?", "top_k": 3}'
```

---

## Testing & Evaluation

### Automated Test Suite
The `tests/` directory contains **30 test functions** across four modules (`test_answer.py`: 6, `test_api.py`: 19, `test_hybrid_search.py`: 2, `test_vector_store_reliability.py`: 3), alongside two standalone legacy scripts (`test_ingestion.py`, `test_vector_search.py`).

```bash
pytest -v
```
*(Note: GitHub Actions CI is not configured, and the `pytest` suite was not executed locally during documentation review due to missing offline test dependencies; run locally after installing packages.)*

### Saved Evaluation Reports (`reports/combined_evaluation_20261013T144421Z.json`)
Committed evaluation outputs run against `Acme_Employee_Leave_Policy.docx` record:

| Check Suite | Recorded Result |
|---|---|
| Retrieval Hit Rate@5 | `18 / 18` (`1.0`) |
| Retrieval MRR@5 | `0.8426` |
| Answer Quality | `13 / 13` (`1.0`) |
| Abstention Checks | `2 / 2` (`1.0`) |
| Combined Distinct Checks | `33 / 33` (`1.0`) |

Run evaluators locally after indexing documents and starting Ollama:
```bash
python evaluate_retrieval.py
python evaluate_answers.py
python run_evaluation.py
```

---

## Limitations & Known Issues

- **Hardcoded Domain Rules:** `app/generation/answer.py` includes deterministic Python shortcuts tailored to `Acme_Employee_Leave_Policy.docx` (`_answer_from_explicit_policy`, `PARENTAL_LEAVE_ANSWER`, `REMOTE_WORK_ANSWER`), meaning evaluation metrics reflect those rule-assisted paths on the sample leave policy rather than zero-shot generalization across arbitrary enterprise corpora.
- **No Dependency Lockfile:** No `requirements.txt` or `pyproject.toml` is present; package versions are unpinned.
- **No Reranker:** Uses RRF fusion and distance thresholds without a cross-encoder reranker.
- **Local Prototype Security:** No authentication, authorization, rate limiting, or OCR for scanned PDFs; CORS allows only `localhost:5173` / `127.0.0.1:5173`.
- **Unreconciled Scratch Files & Branch Naming:** Backup/debug artifacts (`vector_store_backup.py`, `answer_test_backup.txt`, `debug_retrieval.py`, `debug_search.py`, `diagnose_retrieval.py`, `RAG_Second_Test.txt`, root `Acme_Employee_Leave_Policy.pdf`) remain committed, and the default branch is `master`.
- **License:** No standard `LICENSE` file is committed (`README` footer previously included a copyright line only).

---

## Author

**Ram Ritheesh**
- GitHub: [github.com/ramritheesh](https://github.com/ramritheesh)

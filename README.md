# 🤖 TICT Socratic Knowledge Assistant

A local FastAPI application that uses MongoDB, Qdrant Local Mode, Ollama, BGE-M3 or manual TF-IDF feature-hashing vectors, and Granite 4.2 3B to provide guided TICT knowledge conversations over a curated knowledge base — with full vector versioning.

## 🚀 Quick start

Create a `.env` at the project root:

```dotenv
OLLAMA_BASE_URL=http://127.0.0.1:11434
OLLAMA_EMBEDDING_MODEL=bge-m3:latest
EMBEDDING_MODE=manual
MANUAL_VECTORIZER_PATH=./data/vector_db/manual_models/tict_knowledge_v3.json
MANUAL_EMBEDDING_VERSION=manual-hashing-tfidf:token-ngram-v1
MANUAL_TRAINING_ARCHIVE=./KnowledgeBase/knowledge-database-V3.zip
QDRANT_COLLECTION=tict_knowledge_v3
OLLAMA_CHAT_MODEL=granite4.2:3b
OLLAMA_ANALYSIS_MODEL=granite4.2:3b
OLLAMA_CONTEXT_LENGTH=4096
OLLAMA_THINK=false
QDRANT_PATH=./data/vector_db
MONGODB_URI=mongodb://localhost:27017
MONGODB_DATABASE=tict_poc
KNOWLEDGE_BASE_DIR=./data/knowledge_base_v3
EMBEDDING_DIMENSION=1024
RETRIEVAL_TOP_K=250
RAG_PROMPT_CHAR_LIMIT=7000
RAG_HISTORY_CHAR_LIMIT=1200
CHUNK_SIZE=700
CHUNK_OVERLAP=100
EMBEDDING_BATCH_SIZE=128
MAX_INPUT_LENGTH=4000
MAX_OUTPUT_LENGTH=800
GENERATION_TIMEOUT=300
EMBEDDING_TIMEOUT=60
RATE_LIMIT_PER_MINUTE=30
```

Configure `MONGODB_URI` in `.env` for your MongoDB server and credentials. Use a least-privilege account: read-only access to the six canonical TICT collections and write access only to `conversations`, `messages`, and `knowledge_ingestion_runs`.

Install and run:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
Copy-Item .env.example .env
Set-Location backend
..\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open the UI at <http://127.0.0.1:8000> and API docs at `/docs`. Stop with `Ctrl+C`.

## 🛠️ Ollama models

Install the two models once Ollama is running:

```powershell
ollama pull bge-m3:latest
ollama pull granite4.2:3b
```

`bge-m3:latest` is used for embeddings. `granite4.2:3b` handles chat replies, reflection follow-ups, and the initial project analysis. Check installed models with `ollama list`.

## 🧱 Structure

```
.
├── .env              # Local environment config (gitignored)
├── .env.example      # Example environment config
├── README.md
├── backend/
│   ├── app/
│   │   ├── main.py       # FastAPI app, routes, static/frontend serving, startup checks
│   │   ├── api/          # chat, conversations, health routes
│   │   ├── ai/           # Ollama chat and embedding clients
│   │   ├── database/     # MongoDB repository
│   │   ├── ingestion/    # archive validation, HTML parsing, chunking, vector DB builder
│   │   ├── rag/          # RAG service, reference sanitization
│   │   └── vectorstore/  # Qdrant knowledge store, manual vectorizer, schema
│   └── requirements.txt
├── backend/tests/      # pytest suite (local doubles, no MongoDB needed)
├── data/               # Qdrant vector store and extracted knowledge base versions
├── frontend/           # Static UI (index.html, js/app.js, css/style.css)
├── ingestion*.log      # Ingestion run logs
├── KnowledgeBase/      # Supplied knowledge ZIP (knowledge-database-V3.zip)
└── .gitignore
```

## ⚙️ Workflow

- **Ingest knowledge** — validate and ingest the supplied ZIP into MongoDB and build vectors in Qdrant:

  ```powershell
  Set-Location backend
  ..\.venv\Scripts\python.exe -m app.ingestion.cli validate
  ..\.venv\Scripts\python.exe -m app.ingestion.cli ingest
  ```

- **Start the backend** — run `uvicorn app.main:app` from `backend`. Startup verifies the selected vectorizer version and schema/chunking versions match the Qdrant collection; mismatched vector spaces are rejected.

- **Chat** — open the UI at <http://127.0.0.1:8000>. Messages are streamed from Ollama, grounded in the retrieved TICT knowledge base, with sources shown separately. Conversations and messages are stored in MongoDB.

- **Build a new versioned vector DB** (optional):

  ```powershell
  ..\.venv\Scripts\python.exe -m app.ingestion.vector_db_builder --archive ..\KnowledgeBase\knowledge-database-V3.zip --version v3
  ```

## 🧪 Testing

Run from the project root:

```powershell
.\.venv\Scripts\python.exe -m pytest backend\tests -q
```

Tests use local doubles — no running MongoDB or external network needed.

## 📝 Notes

- MongoDB must be reachable at startup; the app does not fall back to temporary storage.
- The active RAG collection is the manual V3 collection `tict_knowledge_v3`. The older V2 Ollama/BGE-M3 collection is retained but not selected by default.
- Manual vectors are a different vector space from BGE-M3 vectors — do not mix them in one collection.
- Chat retrieval uses the four highest-ranked passages, bounds the complete prompt to 7,000 characters, and sets Ollama's context length to 4,096 tokens.
- Qdrant is embedded in the backend, not exposed to the browser or a network. Only curated TICT knowledge is indexed; private conversations are not.
- ZIP paths are validated and HTML scripts/active content are removed before indexing. Retrieved payloads are treated as untrusted reference data.
- Scan future uploads for secrets before indexing them; payload text and credentials must never be logged.

# TICT Socratic Knowledge Assistant

A local FastAPI application that uses MongoDB, Qdrant Local Mode, Ollama, BGE-M3 and Granite 4.2 3B to provide guided TICT knowledge conversations.

## Vector database design

- Qdrant Local persists under `data/vector_db`; `QDRANT_COLLECTION` is the single setting for selecting its collection. `EMBEDDING_MODE` chooses how queries are vectorized (`ollama` or `manual`); set that vector mode to match the chosen collection's stored embedding version.
- Each MongoDB record is a logical document. Long source documents are chunked at headings, articles, sections, and paragraph boundaries, with bounded overlap and word-window splitting only for oversized paragraphs.
- `content` is the exact passage retrieved for Granite. The vector input is deterministically enriched with scope, source file/type, record ID, title, relationships, and heading path; its checksum is stored for audit without duplicating the passage in the payload.
- Ollama mode uses BGE-M3 embeddings; manual mode uses 1024-dimensional, L2-normalized TF-IDF feature-hashed vectors and the matching V3-trained lexical model stored at `data/vector_db/manual_models/tict_knowledge_v3.json`. The V3 model maps a query to its nearest knowledge terms before Qdrant retrieval. Keep the selected query vectorizer and collection in the same vector space.
- Each point has a deterministic UUID derived from SHA-256 over scope, source file, entity, chunk index, content checksum, enriched-input checksum, and chunking version. Unchanged points are upserted without recomputing their vectors.
- Payload metadata includes source and MongoDB record references, document/source type, title, heading path, category/branch/course, URL, checksums, dataset version, embedding/vectorizer tag, schema/chunking versions, ingestion timestamp, scope, project ID, and enabled state.
- Dense 1024-dimensional embeddings are L2-normalized and searched with cosine similarity. Qdrant HNSW is configured for ANN; retrieval always applies server-controlled `scope=tict_kb`, `project_id=global:tict`, and `enabled=true` filters. Optional framework/category/branch/type filters are allow-listed in the vector-store layer.
- Chat retrieval uses the four highest-ranked passages, bounds the complete prompt to 7,000 characters (including up to 1,200 characters of history), and sets Ollama's context length to 4,096 tokens. Passage text is shortened as needed to fit the prompt budget. Chunks from the same source are combined and cited once; repeated inline citations are removed.
- The selected vectorizer version and schema/chunking versions are checked before application startup. Ollama model digests are checked during Ollama ingestion; incompatible versions are rejected, and different vector spaces are stored in separate versioned collections.
- Retrieval is dense-only today. The vector-store abstraction and filterable metadata leave room for lexical/hybrid retrieval for exact standards, codes, and IDs. Qdrant Local does not accelerate filters with payload indexes, so this remains appropriate for the current knowledge-base scale.
- Qdrant is embedded in the backend, not exposed to the browser or a network. Only curated TICT knowledge is indexed; private conversations are not. ZIP paths are validated and HTML scripts/active content are removed before indexing. Retrieved payloads are treated as untrusted reference data, and project/workspace filters must remain server-controlled when future uploads are added. Scan future uploads for secrets before indexing them; payload text and credentials must never be logged.

## Prerequisites

- Windows
- Python 3.13 or newer
- Ollama with `bge-m3:latest` and `granite4.2:3b`
- MongoDB with the existing `tict_poc` database, available locally or through a private MongoDB URI
- The supplied knowledge ZIP

## Setup

```powershell
py -3.13 -m venv .venv
.\\.venv\\Scripts\\python.exe -m pip install -r backend\\requirements.txt
Copy-Item .env.example .env
```

Configure `MONGODB_URI` in `.env` for your MongoDB server and credentials. Use a least-privilege account: read-only access to the six canonical TICT collections and write access only to `conversations`, `messages`, and `knowledge_ingestion_runs`. Do not expose MongoDB to the browser or a public network.

The active RAG collection is the manual V3 collection `tict_knowledge_v3`, backed by `data/vector_db/manual_models/tict_knowledge_v3.json`. The older Ollama/BGE-M3 V2 collection `tict_knowledge_v2` is retained but is not selected by the default configuration. Extracted knowledge-base files are versioned under `data/knowledge_base_<version>/`.

Choose the matching embedding/vector mode in `.env`:

```dotenv
EMBEDDING_MODE=manual
```

The default configuration uses `QDRANT_COLLECTION=tict_knowledge_v3`, `EMBEDDING_MODE=manual`, and `MANUAL_VECTORIZER_PATH=./data/vector_db/manual_models/tict_knowledge_v3.json`. This ensures query vectors and stored V3 vectors use the same vector space, and RAG retrieval uses the V3 knowledge. The older V2 Ollama configuration is not selected by default. Startup checks the selected collection's vectorizer tag and rejects mismatched combinations. Chat generation still uses the configured Ollama chat model.

## Verify local Ollama models

```powershell
ollama list
```

If either model is missing, install it with:

```powershell
ollama pull bge-m3:latest
ollama pull granite4.2:3b
```

## Ingest knowledge

```powershell
Set-Location backend
..\\.venv\\Scripts\\python.exe -m app.ingestion.cli validate
..\\.venv\\Scripts\\python.exe -m app.ingestion.cli ingest
```

Other commands: `status` shows MongoDB counts, Qdrant collection details, and the latest recorded run; `sync-metadata` links existing Qdrant vectors to canonical MongoDB record IDs without generating embeddings; `rebuild --confirm-rebuild` recreates the selected collection and regenerates embeddings. Stop FastAPI before status, metadata sync, ingestion, or rebuild. Qdrant Local Mode allows only one process to open its storage path. Normal ingestion reads MongoDB as canonical; the supplied ZIP is used only when collections are empty or unavailable. Ingestion writes derived vectors to Qdrant and records run history; it does not modify the original TICT collections.

### Run ingestion in the background (Windows PowerShell)

Stop FastAPI before starting ingestion because Qdrant Local can only be opened by one process at a time. From PowerShell, start the ingestion process with output redirected to log files:

```powershell
$projectRoot = "C:\Users\<you>\path\to\TICT Secure AI RAG application"
$proc = Start-Process `
  -FilePath "$projectRoot\.venv\Scripts\python.exe" `
  -ArgumentList "-u -m app.ingestion.cli ingest" `
  -WorkingDirectory "$projectRoot\backend" `
  -RedirectStandardOutput "$projectRoot\ingestion.log" `
  -RedirectStandardError "$projectRoot\ingestion-error.log" `
  -WindowStyle Hidden `
  -PassThru
"Started with process ID $($proc.Id)"
```

Replace the example `$projectRoot` with the actual project folder. Check whether an ingestion process is still running with:

```powershell
Get-CimInstance Win32_Process |
  Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -match 'app\.ingestion\.cli ingest' } |
  Select-Object ProcessId, CreationDate
```

A result means the process is still running; no result means it has exited. Check `ingestion.log` for the final report and `ingestion-error.log` for errors. You can follow output while it is written with `Get-Content "$projectRoot\ingestion.log" -Wait`. While ingestion is running, do not open the Qdrant Local storage with another client (including `status`): Local Mode locks the storage to a single process. The exact number of stored points is available after ingestion finishes by running `..\.venv\Scripts\python.exe -m app.ingestion.cli status` from `backend`; its `vector_store.points` value is the count. Keep the computer awake until the process finishes. If you need to restart ingestion, deterministic chunk IDs and Qdrant upserts mean existing chunks are updated rather than duplicated; restarting may reprocess earlier input instead of resuming at the exact last chunk. Do not start a second ingestion or FastAPI while one is running.

For a run started earlier without redirected output, use the process check above; there is no log file to follow.

### Build a new versioned vector database manually

The reusable builder lives in the ingestion package at `backend/app/ingestion/vector_db_builder.py`. It builds a separate versioned collection directly from a ZIP using local TF-IDF feature hashing; it does not call an embedding model. It also saves the matching manual query-vectorizer at `data/vector_db/manual_models/`. The first build of a version also writes the vectors and can take some time. Stop FastAPI first because Qdrant Local allows only one process to open `data/vector_db` at a time. From the project root, run:

```powershell
Set-Location backend
..\\.venv\\Scripts\\python.exe -m app.ingestion.vector_db_builder --archive ..\\KnowledgeBase\\knowledge-database-V4.zip --version v4
```

For a future version, change the ZIP path and `--version` (for example, use the V5 ZIP and `--version v5`). Output is added to the shared Qdrant Local database at `data/vector_db/collection/tict_knowledge_<version>/`, with a matching query-vectorizer in `data/vector_db/manual_models/`; the ZIP is extracted to `data/knowledge_base_<version>/`. Select its collection and vectorizer path in `.env` when switching the app to that version. Existing collections are preserved; the builder requires `--confirm-rebuild` before replacing the selected version's collection. Manual vectors are a different vector space from BGE-M3 vectors, so do not mix the two in one collection.

## Back up Qdrant

Stop FastAPI and any ingestion command before copying the complete `data/vector_db/` directory. Restrict its Windows ACLs to the application user. To restore, replace that directory from the backup before starting the application. Never copy or restore Qdrant storage while another process has it open.

## Run

```powershell
Set-Location backend
..\\.venv\\Scripts\\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000>. Stop with `Ctrl+C`.

Qdrant Local Mode data is stored in `data/vector_db`. MongoDB `tict_poc` stores conversations, messages and ingestion run history. The existing TICT source collections remain read-only to this application.


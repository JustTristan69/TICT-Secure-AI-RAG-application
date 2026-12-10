# TICT Socratic Knowledge Assistant

A local FastAPI application that uses MongoDB, Qdrant Local Mode, Ollama, BGE-M3 and Granite 4.2 3B to provide guided TICT knowledge conversations.

## Vector database design

- Qdrant Local persists under `data/vector_db`; the final application collection is `tict_knowledge_v2`. The previous `tict_knowledge_v1` collection is preserved unchanged, but is incomplete and is not used by the application.
- Each MongoDB record is a logical document. Long source documents are chunked at headings, articles, sections, and paragraph boundaries, with bounded overlap and word-window splitting only for oversized paragraphs.
- `content` is the exact passage retrieved for Granite. The embedding input is deterministically enriched with scope, source file/type, record ID, title, relationships, and heading path; its checksum is stored for audit without duplicating the passage in the payload.
- Each point has a deterministic UUID derived from SHA-256 over scope, source file, entity, chunk index, content checksum, enriched-input checksum, and chunking version. Unchanged points are upserted without recomputing their vectors.
- Payload metadata includes source and MongoDB record references, document/source type, title, heading path, category/branch/course, URL, checksum, dataset version, `bge-m3:latest` model tag and Ollama model digest, schema/chunking versions, ingestion timestamp, scope, project ID, and enabled state.
- Dense 1024-dimensional embeddings are L2-normalized and searched with cosine similarity. Qdrant HNSW is configured for ANN; retrieval always applies server-controlled `scope=tict_kb`, `project_id=global:tict`, and `enabled=true` filters. Optional framework/category/branch/type filters are allow-listed in the vector-store layer.
- Chat retrieval uses the four highest-ranked passages, bounds the complete prompt to 7,000 characters (including up to 1,200 characters of history), and sets Ollama's context length to 4,096 tokens. Passage text is shortened as needed to fit the prompt budget. Chunks from the same source are combined and cited once; repeated inline citations are removed.
- Ollama’s model digest and the schema/chunking versions are checked before ingestion and application startup. Incompatible versions are rejected; changing embedding models or chunking requires a new collection version rather than mixing vector spaces.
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

The final knowledge base is the v2 export `KnowledgeBase/knowledge-database-20261204-114624.zip`; its extracted fallback dataset is under `data/knowledge_base/extracted/`.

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

## Back up Qdrant

Stop FastAPI and any ingestion command before copying the complete `data/vector_db/` directory. Restrict its Windows ACLs to the application user. To restore, replace that directory from the backup before starting the application. Never copy or restore Qdrant storage while another process has it open.

## Run

```powershell
Set-Location backend
..\\.venv\\Scripts\\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000>. Stop with `Ctrl+C`.

Qdrant Local Mode data is stored in `data/vector_db`. MongoDB `tict_poc` stores conversations, messages and ingestion run history. The existing TICT source collections remain read-only to this application.


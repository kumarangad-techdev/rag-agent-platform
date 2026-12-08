# RAG Agent Platform · Document Q&A + Tool Agent

A personal project by **Angad Kumar**: ask questions about your own PDF, TXT and Markdown files
with cited answers, or hand a task to a LangGraph agent that can search the web, calculate and
query a database.

**Try it without an API key.** The offline demo includes sample documents, real embeddings and
retrieval, and the real LangGraph agent graph with a transparent rule-based planner. Optional
OpenAI or Anthropic mode adds generated, cited answers and free-form tool use.

This repository contains an independent application with fictional sample data. It does not
contain employer source code or customer data. It is a single-node deployment: the production
profile adds shared-token authentication and container hardening, but does not provide user
accounts, multi-node storage or a managed high-availability setup.

| Document Q&A | Tool agent |
| --- | --- |
| ![Document Q&A screenshot](./docs/screenshots/document-qa.png) | ![Tool agent screenshot](./docs/screenshots/tool-agent.png) |

## Start here

Use Python 3.12 and Node 22. The first run needs internet access to install packages and to
download the embedding model (~90 MB) from Hugging Face.

From this repository's root folder:

```bash
python -m venv .venv
```

Activate the environment:

* macOS / Linux: `source .venv/bin/activate`
* Windows PowerShell: `.venv\Scripts\Activate.ps1`
* Windows Command Prompt: `.venv\Scripts\activate.bat`

Then:

```bash
# CPU-only PyTorch first: a much smaller download than the default GPU build
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e .

cd frontend && npm ci && npm run build && cd ..
python -m rag_agent_platform
```

Open <http://127.0.0.1:8000>. No Docker, database server, account or API key is needed for the
demo. If the port is busy, run with `--port 8001` and open the matching address.

For UI development with hot reload, keep the API running and start `npm run dev` in `frontend/`,
then open <http://localhost:5173>.

## A two-minute walkthrough

1. On **Document Q&A**, click **Load sample documents**: a fictional employee handbook (Markdown),
   a product FAQ (TXT) and a three-page RAG primer (PDF).
2. Ask *How many days of paid annual leave do employees get?* Open source **[S1]**: it shows the
   file, the Markdown section and the similarity score.
3. Ask a question about the RAG primer, such as *What does chunk overlap prevent?* Its sources
   show the PDF **page** number.
4. Tick one document and ask again: retrieval is limited to the ticked files.
5. Upload your own file. Uploading the same file twice is detected and not indexed again.
6. Open **Tool Agent** and click **revenue by category**: the step card shows the SQL and the
   result table.
7. Try `calculate (1250 * 18) / 100`, then `sql: DELETE FROM orders` to see the read-only
   database refuse the write.

## What is implemented

| Feature | Implementation |
|---|---|
| Document loading | PDF per page (pypdf), Markdown per heading, UTF-8 text; clear errors for scanned or encrypted PDFs |
| Chunking | Recursive paragraph → sentence → word splitting, configurable size and overlap |
| Embeddings | Hugging Face `sentence-transformers/all-MiniLM-L6-v2`, local CPU, normalised vectors |
| Vector store | ChromaDB persistent collection, cosine similarity, top-k retrieval with optional document filter |
| Grounded answers | Numbered sources `[S1]…`; unknown or missing citations are flagged as warnings |
| Tool agent | LangGraph `StateGraph` planner ⇄ `ToolNode` loop with a step limit |
| Tools | Safe AST calculator, DuckDuckGo web search, schema lookup, read-only SQLite queries |
| Database safety | `mode=ro` connection, SQLite authorizer, single-statement check, row and time limits |
| Model adapters | OpenAI and Anthropic through LangChain chat models with tool calling |
| Failure handling | Provider errors, tool errors and step-limit overruns are reported explicitly |
| Backend | FastAPI with typed request/response models; serves the built UI |
| UI | React + TypeScript (Vite): uploads, document list, cited answers, agent chat with tool-step cards |
| API access | Optional shared bearer token; required in production mode and entered through the UI |
| Packaging | Non-root multi-stage Docker image, read-only container root, health probe, persistent data volume, GitHub Actions CI |

Details and diagrams: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Offline and live behaviour

| Operation | Offline demo | Live model mode |
|---|---|---|
| Embeddings and retrieval | Hugging Face + ChromaDB | Hugging Face + ChromaDB |
| Q&A answer | Most relevant retrieved passage | Model answer grounded in retrieved chunks, with citations |
| Agent planning | Rule-based router (patterns below) | Model chooses and chains tools freely |
| Tool execution | Real tools | Real tools |
| Network | Web search only (optional) | Model provider + web search |

Supported offline agent inputs:

* `calculate (1250 * 18) / 100`, `sqrt(144) + 2^5`
* `revenue by category`, `top customers`, `orders by status`, `best selling books`
* `show database schema`
* `sql: SELECT city, COUNT(*) FROM customers GROUP BY city`
* `search: LangGraph documentation`

Anything else returns a clear limitation. It is not silently approximated.

## Optional live AI

Copy `.env.example` to `.env` in the folder where you run the app and set:

```
RAG_PROVIDER=openai
RAG_MODEL=YOUR_SUPPORTED_MODEL_ID
RAG_API_KEY=YOUR_API_KEY
```

For Anthropic, set the provider to `anthropic` and use an appropriate model ID and key. Use a model
that supports tool calling. Restart the app after changing the configuration.

Live mode sends your question, the retrieved chunks and agent messages to the chosen provider and
can incur API charges. Keys stay on the backend. There are no automatic paid retries and no silent
fallback to offline mode.

## Development and checks

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
python -m ruff check .
python scripts/smoke.py
python -m build --wheel

cd frontend
npm test
npm run build
```

Tests and the smoke script use `RAG_EMBEDDINGS=hashing`, a deterministic lexical embedder, so they
run without downloading a model. A GitHub Actions workflow runs lint, tests, the smoke test, the
wheel build and the UI tests and build on every push. See
[docs/VERIFICATION.md](docs/VERIFICATION.md) for exactly what was and was not verified.

## Data and scope

* Data is stored in `.ragdata/` under the launch directory (ChromaDB in `.ragdata/chroma`, the
  sample bookshop database in `.ragdata/sample_store.sqlite3`). Set `RAG_DATA_DIR` to change it.
* Switching embedding models with existing data is refused; delete `.ragdata/chroma` and
  re-upload.
* Uploads are limited to 10 MB per file and 25 MB per request by default. Configure
  `RAG_MAX_UPLOAD_MB`, `RAG_MAX_UPLOAD_TOTAL_MB` and `RAG_MAX_UPLOAD_FILES` to adjust those limits.
  There is no OCR for scanned PDFs.
* Local Python mode defaults to development and has no authentication. It binds to `127.0.0.1`;
  do not expose that mode to a network.
* Production mode requires a shared `RAG_ACCESS_TOKEN` of at least 32 characters and explicit
  `RAG_TRUSTED_HOSTS`. The UI keeps the token in memory only. Anyone holding it can read, upload
  and delete every indexed document; there are no individual accounts or roles.

## Docker

Docker Compose runs the production profile. Create a local environment file and generate a strong
token before starting it:

```bash
cp .env.example .env
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

Put the generated value in `RAG_ACCESS_TOKEN` in `.env`. Set `RAG_TRUSTED_HOSTS` to a JSON list
containing the hostname users will access plus the local health-check hosts, for example
`RAG_TRUSTED_HOSTS=["rag.example.com","127.0.0.1","localhost"]`.
Then start the service:

```bash
docker compose up --build
```

The app is bound to `127.0.0.1:8000`; put a TLS reverse proxy on the same host and forward the
original `Host` header. The app itself does not terminate TLS. Enter the access token in the UI
when prompted. Data and the embedding-model cache persist in the `ragdata` volume. The root
filesystem is read-only, the process runs as an unprivileged user, and `/readyz` backs the
container health check. See [docs/PRODUCTION.md](docs/PRODUCTION.md) for deployment, backups,
token rotation and the single-instance operating model.

The Docker production configuration was not validated in this environment. The recorded Python,
UI and CI checks are from before the production-hardening changes; see
[docs/VERIFICATION.md](docs/VERIFICATION.md) for that boundary.

## Portfolio wording

**RAG Agent Platform: independent personal project**
Built a dual-mode GenAI application: document Q&A over PDF, TXT and Markdown using chunking,
Hugging Face embeddings, ChromaDB and top-k retrieval, plus a LangGraph tool agent for web
search, calculations and database queries. FastAPI backend, React UI, Docker.

Do not present the offline rule-based planner as a live LLM demonstration. When recording a demo,
show the mode badge and say whether a model is configured.

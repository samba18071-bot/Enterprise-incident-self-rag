# Enterprise Incident Self-RAG Copilot

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-SSE%20%2B%20REST-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Self--RAG-1C3C3C)](https://www.langchain.com/langgraph)
[![Groq](https://img.shields.io/badge/LLM-Groq%20gpt--oss--120b-F55036)](https://groq.com/)
[![Retrieval](https://img.shields.io/badge/Hybrid%20RRF-bge--small%20%2B%20BM25-7C3AED)](app/ingestion/vector_store.py)
[![Tests](https://img.shields.io/badge/pytest-21%2F21%20passing-10B981)](tests/)
[![Types](https://img.shields.io/badge/mypy-0%20errors%20(29%20files)-10B981)](pyproject.toml)
[![Lint](https://img.shields.io/badge/ruff-0%20errors-10B981)](pyproject.toml)
[![CI](https://img.shields.io/badge/GitHub%20Actions-CI%20Ready-2088FF?logo=githubactions&logoColor=white)](.github/workflows/ci.yml)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)](Dockerfile)
[![Repo](https://img.shields.io/badge/GitHub-Enterprise--incident--self--rag-181717?logo=github)](https://github.com/samba18071-bot/Enterprise-incident-self-rag)

A production-structured **agentic Self-RAG Incident Response & Knowledge Base Copilot** built with **FastAPI**, **LangGraph**, **Groq**, **local Dense + BM25 Hybrid RRF search (`fastembed` `BAAI/bge-small-en-v1.5` ONNX)**, **live SSE step streaming**, **optional API-key auth & rate limiting**, **SQLite persistence**, and a **3-pane Incident Command Center Web UI**.

> **100% Free Beyond One Groq API Key.**
> No OpenAI, Pinecone, or Tavily keys are required. Dense semantic embeddings run locally on CPU via `fastembed` (`67 MB` ONNX, zero PyTorch). You can optionally switch any layer to OpenAI (`gpt-5-mini`), Pinecone (`text-embedding-3-large`, 3,072d), or Tavily web search purely through `.env` — with **zero code changes**.

---

## Screenshots

### 1. Command Center Home — Hybrid RRF (`Dense + BM25`) in Groq-Only Mode
3-pane workspace with live stack pills, saved investigation threads, drag-and-drop runbook/PDF upload, 3 bundled SRE runbooks, and 2 uploaded PDFs (**5 documents · 40 indexed chunks**).

![Incident Command Center Home](docs/screenshots/01-command-center-home.png)

### 2. Live SSE Streaming Timeline (Real-Time LangGraph Progress)
While Groq executes each Self-RAG step, `POST /api/chat/stream` streams live node badges and elapsed timings straight to the browser — eliminating blank spinners.

![Live SSE Streaming Self-RAG Progress](docs/screenshots/06-live-sse-streaming-rrf.png)

### 3. Paraphrased Query via Hybrid RRF + Bounded `IsSUP` Hallucination Detection
Asked *"My production container keeps dying from running out of RAM and restarting"* (zero exact terms like `CrashLoopBackOff`, `OOMKilled`, or `137`). **Dense + BM25 RRF** retrieved `k8s_crashloopbackoff_triage.md` at **score 0.85 & 0.83**. Even better: **`IsSUP` caught an ungrounded `kubectl edit`/`apply` command**, retried up to the hard cap (`revision #2`), exited cleanly instead of looping infinitely, and explained the exact ungrounded claim in the Evidence panel.

![Paraphrase RRF Retrieval and Bounded IsSUP Guard](docs/screenshots/07-paraphrase-rrf-answer.png)

### 4. Uploaded Mac PDF (`Agentic_AI_Mastery_Roadmap.pdf`) — Grounded Answer & Table Rendering
Uploaded from macOS Downloads via the UI, indexed into 20 searchable chunks, summarized live against Groq, passed **`IsSUP ✓`** and **`IsUSE ✓`**, and cited exact excerpts.

![PDF Grounded Answer and Evidence](docs/screenshots/02-pdf-rag-evidence.png)

### 5. Incident Triage Self-Correction Loop (`IsSUP: fail → revise → IsSUP: pass`)
Live `payments-api` CPU/latency investigation grounded in `high_cpu_latency.md`, demonstrating automatic revision turning a failing draft into a verified grounded answer.

![Incident Triage with Live Self-Correction](docs/screenshots/03-incident-triage-runbook.png)

### 6. Audit Log & Security / Stack / Mermaid Graph Inspector
| Persistent SQLite Audit Trail | Stack, Security, Streaming & LangGraph Mermaid |
| :---: | :---: |
| ![Audit Log Tab](docs/screenshots/04-audit-log.png) | ![Stack and LangGraph Mermaid Tab](docs/screenshots/05-stack-and-graph.png) |

---

## Retrieval Benchmark (30 Labeled Queries)

Reproducible benchmark via `python eval/run_eval.py --mode compare` ([eval_dataset.json](eval/eval_dataset.json), [run_eval.py](eval/run_eval.py)): 15 exact SRE identifier queries + 15 paraphrased natural-language queries across all 3 runbooks.

| Mode | Overall R@1 | Overall R@3 | Overall MRR | Exact R@1 | Paraphrase R@1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `local_sqlite_hybrid` *(BM25 + TF-IDF lexical)* | 0.800 | 0.933 | 0.850 | 1.000 | 0.600 |
| **`local_hybrid_rrf` *(Dense `bge-small-en-v1.5` + BM25 RRF)*** | **0.900** *(+10%)* | **1.000** *(100%)* | **0.944** *(+0.094)* | **1.000** | **0.800** *(+20%)* |

> Dense embeddings run locally on CPU via ONNX (`384`-dim float32 BLOBs stored inside SQLite `document_chunks`, auto-backfilled on first search for legacy uploads).

---

## Architecture (Self-RAG Workflow)

```mermaid
flowchart TD
    A[User Incident / Document Query] --> B[contextualize_followup]
    B --> C{decide_retrieval}
    C -->|Greeting / small talk| G[generate_answer]
    C -->|Runbook, PDF, incident, tech| D["retrieve_kb (Hybrid RRF or Pinecone)"]
    D --> E{grade_relevance}
    E -->|Relevant| G
    E -->|Not relevant, retries left| F[rewrite_query]
    F --> D
    E -->|Retries exhausted| W[web_search_tavily]
    W --> WG{grade_web_evidence}
    WG -->|Good| G
    WG -->|Unavailable / insufficient| Z[finalize_response]
    G --> SUP{check_support: IsSUP}
    SUP -->|Unsupported, revisions left| R[revise_answer]
    R --> G
    SUP -->|Supported or capped| USE{check_usefulness: IsUSE}
    USE -->|Not useful, revisions left| R
    USE -->|Useful or capped| Z
```

### What's Inside v2.0
- **True Hybrid RRF Search:** `BAAI/bge-small-en-v1.5` dense cosine + sparse BM25 fused via Reciprocal Rank Fusion (`k=60`) — preserves exact identifiers (`pg_pool_active_connections`, `137`, `504`) *and* matches pure paraphrases.
- **Live SSE Streaming:** `POST /api/chat/stream` streams real-time LangGraph node updates (`start`, `step`, `final`, `error`) to the browser timeline.
- **Production Security:** Optional `APP_API_KEY` protection (`X-API-Key` / `Authorization: Bearer` checked with `hmac.compare_digest`), per-IP sliding-window rate limits (`RATE_LIMIT_CHAT_PER_MIN`, `RATE_LIMIT_UPLOAD_PER_MIN` returning `429` + `Retry-After`), baseline security headers (`X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`), upload traversal sanitization, 10 MB limit, and `LANGGRAPH_STRICT_MSGPACK=true`.
- **Groq-First Reliability:** `openai/gpt-oss-120b` with `method="json_schema"` for typed Pydantic outputs and `max_retries=5` to handle free-tier 8,000 TPM bursts.
- **CI & Evaluation:** GitHub Actions workflow ([ci.yml](.github/workflows/ci.yml)) running `ruff`, `mypy`, `node --check`, `pytest`, and the lexical retrieval benchmark on every push/PR.
- **Zero-Vulnerability UI:** Pure HTML/CSS/JS with safe DOM rendering (markdown headings, lists, code blocks, tables, italics, `<br>` — **no `innerHTML` injection**).

---

## Project Structure

```text
enterpriseRAG/
├── .github/workflows/ci.yml         # CI: ruff, mypy, node --check, pytest, eval
├── app/
│   ├── main.py                      # FastAPI entrypoint, security headers, rate limiters, chunk backfill
│   ├── config.py                    # Typed Pydantic settings (Groq + Hybrid RRF defaults)
│   ├── security.py                  # Optional API-key auth, sliding-window rate limiter, security headers
│   ├── api/
│   │   ├── routes.py                # REST + SSE (/chat/stream) endpoints
│   │   └── schemas.py               # Pydantic request/response contracts
│   ├── agent/
│   │   ├── state.py                 # IncidentAgentState TypedDict
│   │   ├── schemas.py               # Structured output schemas (routing, grading, IsSUP, IsUSE)
│   │   ├── prompts.py               # Grounded SRE & knowledge-base prompts
│   │   ├── llm.py                   # Groq / OpenAI factory + ChatModelProtocol
│   │   ├── web_search.py            # Optional Tavily client
│   │   ├── nodes.py                 # Async Self-RAG nodes
│   │   └── graph.py                 # LangGraph StateGraph wiring & safety caps
│   ├── ingestion/
│   │   ├── loader.py                # PDF, TXT, MD, DOCX text extraction
│   │   ├── chunker.py               # RecursiveCharacterTextSplitter (1000 / 200 overlap)
│   │   └── vector_store.py          # Hybrid RRF (fastembed + BM25) + Pinecone wrapper
│   ├── db/
│   │   └── sqlite.py                # WAL schema, migrations, embeddings BLOB, threads, audit
│   └── static/                      # 3-pane Command Center UI (index.html, styles.css, app.js)
├── data/sample_runbooks/            # 3 realistic SRE runbooks
├── docs/screenshots/                # Real UI screenshots embedded in this README
├── eval/
│   ├── eval_dataset.json            # 30 labeled exact + paraphrase queries
│   └── run_eval.py                  # Computes Recall@1, Recall@3 & MRR
├── scripts/ingest_runbooks.py       # Batch CLI folder ingestion
├── deploy/
│   ├── Caddyfile                    # Automatic HTTPS reverse proxy (ports 80/443)
│   └── DIGITALOCEAN_DEPLOY.md       # Droplet deployment guide
├── tests/                           # 21 automated unit, RRF, SSE, auth, scaling & security tests
├── Dockerfile
├── docker-compose.yml
├── docker-compose.prod.yml
├── .env.example
└── pyproject.toml
```

---

## Quick Start (Groq-Only — Local)

```bash
# 1. Clone the repository
git clone https://github.com/samba18071-bot/Enterprise-incident-self-rag.git
cd Enterprise-incident-self-rag

# 2. Create Python 3.12 virtualenv & install
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e ".[dev]"

# 3. Configure your Groq API key (NEVER commit .env!)
cp .env.example .env
# Set GROQ_API_KEY=gsk_...

# 4. Start the Incident Command Center
uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000` (Command Center UI) or `http://127.0.0.1:8000/docs` (interactive Swagger API).

### Run Checks & Benchmark Locally
```bash
ruff check app scripts eval tests
mypy --python-executable .venv/bin/python app scripts eval tests
node --check app/static/app.js
pytest -v
python eval/run_eval.py --mode compare
```

### Batch Ingest a Folder of Runbooks (CLI)
```bash
python scripts/ingest_runbooks.py data/sample_runbooks
python scripts/ingest_runbooks.py /path/to/your/docs --recursive
```

---

## API Reference

| Method & Endpoint | Auth* | Description |
| :--- | :---: | :--- |
| `GET /api/health` | Public | Server status, active LLM / vector store / auth mode, chunk count, graph nodes |
| `POST /api/chat` | Protected | Run LangGraph Self-RAG and return full `ChatResponse` JSON |
| `POST /api/chat/stream` | Protected | Stream live Self-RAG node progress over Server-Sent Events (`text/event-stream`) |
| `POST /api/upload` | Protected | Upload & index a PDF, TXT, MD, or DOCX file (10 MB max) |
| `POST /api/documents/ingest-sample` | Protected | Idempotently index all 3 bundled SRE sample runbooks |
| `GET /api/documents` | Protected | List indexed documents and chunk counts |
| `DELETE /api/documents/{doc_id}` | Protected | Delete document from disk, SQLite, and vector index |
| `GET /api/threads` | Protected | List saved conversation threads |
| `DELETE /api/threads/{thread_id}` | Protected | Delete a thread and its audit entries |
| `GET /api/history?thread_id=...` | Protected | Fetch persisted conversation messages |
| `GET /api/audit?limit=50` | Protected | Fetch investigation audit logs & execution traces |
| `GET /api/graph` | Protected | Return compiled LangGraph topology as Mermaid syntax |

*\*Protected routes are open during local dev when `APP_API_KEY` is blank. Set `APP_API_KEY=...` in `.env` for production deployments.*

---

## Optional Cloud Stack Upgrades (`.env`)

| Layer | Default (Free Local + Groq) | Optional Cloud Upgrade |
| :--- | :--- | :--- |
| **LLM** | `LLM_PROVIDER=groq` (`openai/gpt-oss-120b`) | `LLM_PROVIDER=openai` + `OPENAI_API_KEY` (`gpt-5-mini`, no `temperature`) |
| **Vector DB** | `VECTOR_STORE_PROVIDER=local` (`fastembed` + BM25 RRF) | `VECTOR_STORE_PROVIDER=pinecone` + `OPENAI_API_KEY` + `PINECONE_API_KEY` |
| **Web Fallback** | Disabled (clean Groq-only notice) | `TAVILY_API_KEY` (`langchain-tavily`) |

---

## Docker & DigitalOcean Deployment

```bash
# Local container test
docker compose up --build -d

# Production Droplet with automatic HTTPS on ports 80/443 (Caddy)
DOMAIN=copilot.yourdomain.com docker compose -f docker-compose.prod.yml up --build -d
# Multi-replica horizontal scaling (Postgres checkpoints + Redis rate limits + Caddy TLS)
DOMAIN=copilot.yourdomain.com POSTGRES_PASSWORD=strong-secret \
  docker compose -f docker-compose.scale.yml up --build -d
```

To enable scaling extras outside Docker, install `pip install ".[scale]"` and set `CHECKPOINT_BACKEND=postgres`, `POSTGRES_URL=...`, and `REDIS_URL=...` (plus `PINECONE_API_KEY` + `OPENAI_API_KEY` for shared cloud vectors).

See [deploy/DIGITALOCEAN_DEPLOY.md](deploy/DIGITALOCEAN_DEPLOY.md) for the complete firewall, DNS, volume, and TLS walkthrough.

---

## Security & Performance Tips

- **Secrets hygiene:** Never commit `.env`; rotate any API key shared in chat or screenshots.
- **Groq free-tier TPM limit:** `openai/gpt-oss-120b` has an `8,000` tokens/minute cap on the free tier. `RETRIEVAL_TOP_K=3` and `max_retries=5` are enabled by default; switch `GROQ_CHAT_MODEL=openai/gpt-oss-20b` in `.env` for faster multi-step loops.
- **IDE interpreter:** Select `.venv/bin/python` for clean diagnostics.

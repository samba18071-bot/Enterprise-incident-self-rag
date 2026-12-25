"""FastAPI application entrypoint serving both `/api/*` and the Incident Command Center UI."""

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.agent.graph import build_self_rag_graph
from app.agent.llm import ChatModelProtocol, build_chat_model
from app.agent.web_search import WebSearchClient, build_web_search_client
from app.api.routes import router as api_router
from app.config import Settings, get_settings
from app.db.checkpointer import open_checkpointer
from app.db.sqlite import get_document_record, init_db, list_documents
from app.ingestion.chunker import chunk_text
from app.ingestion.loader import load_document_text
from app.ingestion.vector_store import LocalSQLiteVectorStore, VectorStore, build_vector_store
from app.security import SecurityHeadersMiddleware, build_rate_limiter

STATIC_DIR = Path(__file__).parent / "static"


async def _backfill_legacy_local_chunks(settings: Settings, vector_store: VectorStore) -> None:
    """Re-index any Phase 1 documents that were saved before `document_chunks` existed."""
    if not isinstance(vector_store, LocalSQLiteVectorStore):
        return
    if await vector_store.count_chunks() > 0:
        return
    docs = await list_documents(settings.sqlite_db_path)
    for doc in docs:
        if doc.get("indexed_in_pinecone"):
            continue
        record = await get_document_record(settings.sqlite_db_path, doc["id"])
        if not record:
            continue
        stored_path = Path(record["storage_path"])
        if not stored_path.exists():
            continue
        text = load_document_text(stored_path)
        chunks = chunk_text(
            text,
            doc_id=doc["id"],
            source_name=doc["filename"],
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        await vector_store.upsert_chunks(doc["id"], chunks)


def create_app(
    settings: Settings | None = None,
    *,
    llm_override: ChatModelProtocol | None = None,
    llm_provider_override: str | None = None,
    vector_store_override: VectorStore | None = None,
    web_search_override: WebSearchClient | None = None,
) -> FastAPI:
    """Application factory (inject mocks cleanly in pytest or swap providers via `.env`)."""
    resolved_settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        resolved_settings.sqlite_db_path.parent.mkdir(parents=True, exist_ok=True)
        resolved_settings.upload_dir.mkdir(parents=True, exist_ok=True)
        await init_db(resolved_settings.sqlite_db_path)

        llm: Any = llm_override if llm_override is not None else build_chat_model(resolved_settings)
        provider = llm_provider_override or resolved_settings.active_llm_provider()
        vector_store = vector_store_override or build_vector_store(resolved_settings)
        web_search = web_search_override or build_web_search_client(resolved_settings)
        await _backfill_legacy_local_chunks(resolved_settings, vector_store)

        async with open_checkpointer(resolved_settings) as checkpointer:
            app.state.settings = resolved_settings
            app.state.vector_store = vector_store
            app.state.web_search = web_search
            app.state.chat_limiter = build_rate_limiter(
                max_requests=resolved_settings.rate_limit_chat_per_min,
                window_seconds=60,
                redis_url=resolved_settings.redis_url,
                key_prefix="copilot:rl:chat",
            )
            app.state.upload_limiter = build_rate_limiter(
                max_requests=resolved_settings.rate_limit_upload_per_min,
                window_seconds=60,
                redis_url=resolved_settings.redis_url,
                key_prefix="copilot:rl:upload",
            )
            app.state.agent_graph = build_self_rag_graph(
                checkpointer=checkpointer,
                llm=llm,
                llm_provider=provider,
                vector_store=vector_store,
                web_search=web_search,
                settings=resolved_settings,
            )
            yield

    app = FastAPI(
        title="Enterprise Incident Response Copilot",
        description="Self-RAG Incident Copilot built with FastAPI, LangGraph, Groq/OpenAI, Hybrid RRF/Pinecone & SQLite.",
        version="2.0.0",
        lifespan=lifespan,
    )
    app.add_middleware(SecurityHeadersMiddleware)
    app.include_router(api_router)
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    async def serve_index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    return app


app = create_app()

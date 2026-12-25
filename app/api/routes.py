"""FastAPI endpoints matching the Enterprise Incident Response architecture diagram.

Endpoints:
    GET    /api/health                  - Liveness, active stack, chunk count & graph nodes
    POST   /api/chat                    - Run Self-RAG workflow & persist memory/audit
    POST   /api/upload                  - Load, chunk & index a runbook/SOP (PDF, TXT, MD, DOCX)
    POST   /api/documents/ingest-sample - One-click ingest of the bundled SRE sample runbook
    GET    /api/documents               - List indexed runbooks
    DELETE /api/documents/{doc_id}      - Remove a runbook from disk, SQLite, and vector index
    GET    /api/threads                 - List saved incident conversation threads
    DELETE /api/threads/{thread_id}     - Delete a conversation thread and its audit logs
    GET    /api/history                 - Fetch messages (optionally filtered by thread_id)
    GET    /api/audit                   - View recent audit logs & execution traces
"""

import json
import logging
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Annotated
from uuid import uuid4

from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import StreamingResponse

from app.api.schemas import ChatRequest, ChatResponse, HealthResponse, UploadResponse
from app.config import Settings
from app.db.sqlite import (
    delete_document_record,
    delete_thread,
    get_document_record,
    get_history,
    list_audit_logs,
    list_documents,
    list_threads,
    save_audit_log,
    save_document_record,
    save_message,
)
from app.ingestion.chunker import chunk_text
from app.ingestion.loader import SUPPORTED_EXTENSIONS, UnsupportedDocumentError, load_document_text
from app.ingestion.vector_store import VectorStore
from app.security import client_ip, require_api_key_if_configured

logger = logging.getLogger(__name__)

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
SAMPLE_RUNBOOKS_DIR = (
    Path(__file__).resolve().parent.parent.parent / "data" / "sample_runbooks"
)

router = APIRouter(prefix="/api", tags=["incident-copilot"])
_protected = [Depends(require_api_key_if_configured)]


def _get_settings(request: Request) -> Settings:
    return request.app.state.settings


def _get_vector_store(request: Request) -> VectorStore:
    return request.app.state.vector_store


async def _ingest_stored_file(
    *,
    settings: Settings,
    vector_store: VectorStore,
    doc_id: str,
    safe_name: str,
    suffix: str,
    stored_path: Path,
) -> UploadResponse:
    try:
        extracted_text = load_document_text(stored_path)
    except UnsupportedDocumentError as exc:
        stored_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        stored_path.unlink(missing_ok=True)
        raise HTTPException(status_code=422, detail=f"Failed to read document: {exc}") from exc

    chunks = chunk_text(
        extracted_text,
        doc_id=doc_id,
        source_name=safe_name,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    if not chunks:
        stored_path.unlink(missing_ok=True)
        raise HTTPException(status_code=422, detail="No readable text found in document.")

    try:
        indexed_count = await vector_store.upsert_chunks(doc_id, chunks)
    except Exception as exc:
        logger.exception("Vector indexing failed for %s", safe_name)
        stored_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=502,
            detail=f"Failed to index chunks into {vector_store.backend_name}: {exc}",
        ) from exc

    is_pinecone = vector_store.backend_name == "pinecone"
    await save_document_record(
        settings.sqlite_db_path,
        doc_id=doc_id,
        filename=safe_name,
        file_type=suffix.lstrip("."),
        char_count=len(extracted_text),
        chunk_count=indexed_count,
        storage_path=str(stored_path),
        vector_backend=vector_store.backend_name,
        indexed_in_pinecone=is_pinecone,
    )

    backend_label = "Pinecone (text-embedding-3-large)" if is_pinecone else "Local SQLite Hybrid KB"
    return UploadResponse(
        id=doc_id,
        filename=safe_name,
        file_type=suffix.lstrip("."),
        char_count=len(extracted_text),
        chunk_count=indexed_count,
        chunk_preview=chunks[0].text[:240],
        vector_backend=vector_store.backend_name,
        indexed_in_pinecone=is_pinecone,
        message=f"Indexed {indexed_count} chunks from {safe_name} into {backend_label}.",
    )


@router.get("/health", response_model=HealthResponse)
async def health_check(request: Request) -> HealthResponse:
    settings = _get_settings(request)
    vector_store = _get_vector_store(request)
    graph = request.app.state.agent_graph
    node_names = sorted(name for name in graph.nodes if name != "__start__")
    try:
        chunk_count = await vector_store.count_chunks()
    except Exception as exc:  # noqa: BLE001 — keep health checks responsive to backend failures
        logger.warning("Failed to count indexed chunks: %s", exc)
        chunk_count = 0

    active_llm = settings.active_llm_provider()
    stage = "production_ready" if active_llm != "none" else "phase_1_foundation"
    return HealthResponse(
        status="ok",
        stage=stage,
        services_configured=settings.service_readiness(),
        active_llm_provider=active_llm,
        active_llm_model=settings.active_llm_model(),
        active_vector_store=vector_store.backend_name,
        active_web_search=settings.active_web_search(),
        active_checkpointer=settings.active_checkpointer(),
        active_rate_limiter=request.app.state.chat_limiter.backend_name,
        indexed_chunks=chunk_count,
        graph_nodes=node_names,
    )


def _build_initial_state(
    settings: Settings,
    *,
    thread_id: str,
    query: str,
    conversation_history: list[dict[str, str]],
) -> dict:
    return {
        "thread_id": thread_id,
        "user_query": query,
        "working_query": "",
        "conversation_history": conversation_history,
        "needs_private_kb": True,
        "kb_docs": [],
        "web_docs": [],
        "relevance_grade": "pending",
        "relevance_reason": "",
        "web_grade": "pending",
        "web_reason": "",
        "web_search_available": settings.active_web_search() == "tavily",
        "retrieval_retries": 0,
        "max_retrieval_retries": settings.max_retrieval_retries,
        "web_retries": 0,
        "max_web_retries": settings.max_web_retries,
        "revision_count": 0,
        "max_answer_revisions": settings.max_answer_revisions,
        "draft_answer": "",
        "is_supported": None,
        "support_feedback": "",
        "is_useful": None,
        "usefulness_feedback": "",
        "revision_feedback": "",
        "insufficient_evidence": False,
        "final_answer": "",
        "sources": [],
        "trace": [],
        "mode": "phase_1_skeleton",
    }


async def _persist_chat_turn(
    settings: Settings,
    vector_store: VectorStore,
    *,
    thread_id: str,
    query: str,
    result: dict,
) -> ChatResponse:
    answer = result.get("final_answer", "")
    sources = result.get("sources", [])
    trace = result.get("trace", [])
    is_supported = result.get("is_supported")
    is_useful = result.get("is_useful")
    support_feedback = result.get("support_feedback", "")
    usefulness_feedback = result.get("usefulness_feedback", "")
    insufficient_evidence = bool(result.get("insufficient_evidence", False))
    mode = result.get("mode", "phase_1_skeleton")

    msg_meta = {
        "trace": trace,
        "is_supported": is_supported,
        "is_useful": is_useful,
        "support_feedback": support_feedback,
        "usefulness_feedback": usefulness_feedback,
        "insufficient_evidence": insufficient_evidence,
        "mode": mode,
    }
    await save_message(
        settings.sqlite_db_path,
        thread_id=thread_id,
        role="user",
        content=query,
    )
    await save_message(
        settings.sqlite_db_path,
        thread_id=thread_id,
        role="assistant",
        content=answer,
        sources=sources,
        meta=msg_meta,
    )
    await save_audit_log(
        settings.sqlite_db_path,
        thread_id=thread_id,
        query=query,
        action=f"chat:{mode}",
        sources=sources,
        trace=trace,
        is_supported=is_supported,
        is_useful=is_useful,
    )
    return ChatResponse(
        thread_id=thread_id,
        answer=answer,
        mode=mode,
        llm_provider=settings.active_llm_provider(),
        llm_model=settings.active_llm_model(),
        vector_store=vector_store.backend_name,
        sources=sources,
        trace=trace,
        is_supported=is_supported,
        is_useful=is_useful,
        support_feedback=support_feedback,
        usefulness_feedback=usefulness_feedback,
        insufficient_evidence=insufficient_evidence,
    )


def _format_sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@router.post("/chat", response_model=ChatResponse, dependencies=_protected)
async def chat_with_copilot(payload: ChatRequest, request: Request) -> ChatResponse:
    request.app.state.chat_limiter.check(client_ip(request))
    settings = _get_settings(request)
    vector_store = _get_vector_store(request)
    graph = request.app.state.agent_graph
    thread_id = (payload.thread_id or "").strip() or str(uuid4())
    query = payload.query.strip()

    prior_messages = await get_history(settings.sqlite_db_path, thread_id=thread_id)
    conversation_history = [
        {"role": m["role"], "content": m["content"]} for m in prior_messages[-10:]
    ]
    initial_state = _build_initial_state(
        settings,
        thread_id=thread_id,
        query=query,
        conversation_history=conversation_history,
    )

    try:
        result = await graph.ainvoke(
            initial_state,
            config={"configurable": {"thread_id": thread_id}},
        )
    except Exception as exc:
        logger.exception("Self-RAG graph execution failed")
        if "rate_limit" in str(exc).lower() or type(exc).__name__ == "RateLimitError":
            raise HTTPException(
                status_code=429,
                detail=(
                    "Groq token-per-minute rate limit reached. Wait a few seconds and retry, "
                    "or switch GROQ_CHAT_MODEL=openai/gpt-oss-20b in .env."
                ),
            ) from exc
        raise HTTPException(
            status_code=502,
            detail=f"Workflow failed while calling AI services ({type(exc).__name__}). Check API keys and logs.",
        ) from exc

    return await _persist_chat_turn(
        settings,
        vector_store,
        thread_id=thread_id,
        query=query,
        result=result,
    )


@router.post("/chat/stream", dependencies=_protected)
async def chat_with_copilot_stream(payload: ChatRequest, request: Request) -> StreamingResponse:
    """Stream live Self-RAG node progress over Server-Sent Events (SSE)."""
    request.app.state.chat_limiter.check(client_ip(request))
    settings = _get_settings(request)
    vector_store = _get_vector_store(request)
    graph = request.app.state.agent_graph
    thread_id = (payload.thread_id or "").strip() or str(uuid4())
    query = payload.query.strip()

    prior_messages = await get_history(settings.sqlite_db_path, thread_id=thread_id)
    conversation_history = [
        {"role": m["role"], "content": m["content"]} for m in prior_messages[-10:]
    ]
    initial_state = _build_initial_state(
        settings,
        thread_id=thread_id,
        query=query,
        conversation_history=conversation_history,
    )

    async def event_generator() -> AsyncIterator[str]:
        started = time.perf_counter()
        accumulated: dict = dict(initial_state)
        yield _format_sse("start", {"thread_id": thread_id})
        try:
            async for chunk in graph.astream(
                initial_state,
                config={"configurable": {"thread_id": thread_id}},
                stream_mode="updates",
            ):
                for node_name, update in chunk.items():
                    if not isinstance(update, dict):
                        continue
                    accumulated.update(update)
                    trace_list = update.get("trace") or []
                    latest = trace_list[-1] if trace_list else node_name
                    elapsed_ms = int((time.perf_counter() - started) * 1000)
                    yield _format_sse(
                        "step",
                        {"node": node_name, "trace_entry": latest, "elapsed_ms": elapsed_ms},
                    )
            response = await _persist_chat_turn(
                settings,
                vector_store,
                thread_id=thread_id,
                query=query,
                result=accumulated,
            )
            yield _format_sse("final", response.model_dump())
        except Exception as exc:
            logger.exception("Streaming Self-RAG graph execution failed")
            is_rate = "rate_limit" in str(exc).lower() or type(exc).__name__ == "RateLimitError"
            status = 429 if is_rate else 502
            detail = (
                "Groq token-per-minute rate limit reached. Wait a few seconds and retry, "
                "or switch GROQ_CHAT_MODEL=openai/gpt-oss-20b in .env."
                if is_rate
                else f"Workflow failed while calling AI services ({type(exc).__name__})."
            )
            yield _format_sse("error", {"status": status, "detail": detail})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/upload", response_model=UploadResponse, dependencies=_protected)
async def upload_runbook(
    request: Request,
    file: Annotated[UploadFile, File(...)],
) -> UploadResponse:
    request.app.state.upload_limiter.check(client_ip(request))
    settings = _get_settings(request)
    vector_store = _get_vector_store(request)
    safe_name = Path(file.filename or "").name
    suffix = Path(safe_name).suffix.lower()
    if not safe_name or suffix not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{suffix or 'none'}'. Allowed: {allowed}",
        )

    raw_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File exceeds 10 MB limit.")
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    doc_id = str(uuid4())
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    stored_path = settings.upload_dir / f"{doc_id}_{safe_name}"
    stored_path.write_bytes(raw_bytes)

    return await _ingest_stored_file(
        settings=settings,
        vector_store=vector_store,
        doc_id=doc_id,
        safe_name=safe_name,
        suffix=suffix,
        stored_path=stored_path,
    )


@router.get("/graph", dependencies=_protected)
async def get_graph_mermaid(request: Request) -> dict[str, object]:
    """Return the compiled LangGraph Self-RAG topology as Mermaid syntax."""
    graph = request.app.state.agent_graph
    node_names = sorted(name for name in graph.nodes if name != "__start__")
    mermaid = graph.get_graph().draw_mermaid()
    return {"nodes": node_names, "mermaid": mermaid}


@router.post("/documents/ingest-sample", dependencies=_protected)
async def ingest_sample_runbook(request: Request) -> dict[str, object]:
    """Idempotently ingest all bundled SRE sample runbooks in `data/sample_runbooks/`."""
    request.app.state.upload_limiter.check(client_ip(request))
    settings = _get_settings(request)
    vector_store = _get_vector_store(request)
    if not SAMPLE_RUNBOOKS_DIR.exists():
        raise HTTPException(status_code=404, detail="Sample runbooks directory not found.")

    sample_files = sorted(
        p for p in SAMPLE_RUNBOOKS_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if not sample_files:
        raise HTTPException(status_code=404, detail="No sample runbooks found.")

    existing = {d["filename"]: d for d in await list_documents(settings.sqlite_db_path)}
    ingested: list[str] = []
    skipped: list[str] = []
    total_chunks = 0

    for sample_path in sample_files:
        if sample_path.name in existing:
            skipped.append(sample_path.name)
            total_chunks += int(existing[sample_path.name]["chunk_count"])
            continue

        doc_id = str(uuid4())
        settings.upload_dir.mkdir(parents=True, exist_ok=True)
        stored_path = settings.upload_dir / f"{doc_id}_{sample_path.name}"
        stored_path.write_bytes(sample_path.read_bytes())

        res = await _ingest_stored_file(
            settings=settings,
            vector_store=vector_store,
            doc_id=doc_id,
            safe_name=sample_path.name,
            suffix=sample_path.suffix.lower(),
            stored_path=stored_path,
        )
        ingested.append(res.filename)
        total_chunks += res.chunk_count

    if ingested:
        msg = f"Indexed {len(ingested)} sample runbook(s) ({total_chunks} total sample chunks)."
    else:
        msg = f"All {len(skipped)} sample runbooks are already indexed ({total_chunks} chunks)."
    return {
        "ingested": ingested,
        "skipped": skipped,
        "chunk_count": total_chunks,
        "vector_backend": vector_store.backend_name,
        "message": msg,
    }


@router.get("/documents", dependencies=_protected)
async def get_documents(request: Request) -> dict[str, list[dict]]:
    settings = _get_settings(request)
    docs = await list_documents(settings.sqlite_db_path)
    return {"documents": docs}


@router.delete("/documents/{doc_id}", dependencies=_protected)
async def remove_document(doc_id: str, request: Request) -> dict[str, bool]:
    settings = _get_settings(request)
    vector_store = _get_vector_store(request)
    record = await get_document_record(settings.sqlite_db_path, doc_id)
    if not record:
        raise HTTPException(status_code=404, detail="Document not found.")

    await vector_store.delete_document(doc_id)
    await delete_document_record(settings.sqlite_db_path, doc_id)
    Path(record["storage_path"]).unlink(missing_ok=True)
    return {"deleted": True}


@router.get("/threads", dependencies=_protected)
async def get_threads(
    request: Request,
    limit: int = Query(default=30, ge=1, le=100),
) -> dict[str, list[dict]]:
    settings = _get_settings(request)
    threads = await list_threads(settings.sqlite_db_path, limit=limit)
    return {"threads": threads}


@router.delete("/threads/{thread_id}", dependencies=_protected)
async def remove_thread(thread_id: str, request: Request) -> dict[str, bool]:
    settings = _get_settings(request)
    deleted = await delete_thread(settings.sqlite_db_path, thread_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Thread not found.")
    return {"deleted": True}


@router.get("/history", dependencies=_protected)
async def get_conversation_history(
    request: Request,
    thread_id: str | None = Query(default=None, max_length=128),
) -> dict[str, list[dict]]:
    settings = _get_settings(request)
    messages = await get_history(settings.sqlite_db_path, thread_id=thread_id)
    return {"messages": messages}


@router.get("/audit", dependencies=_protected)
async def get_audit_logs(
    request: Request,
    limit: int = Query(default=50, ge=1, le=200),
) -> dict[str, list[dict]]:
    settings = _get_settings(request)
    logs = await list_audit_logs(settings.sqlite_db_path, limit=limit)
    return {"audit_logs": logs}

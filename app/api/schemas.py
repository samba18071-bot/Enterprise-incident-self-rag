"""Pydantic request & response contracts for the FastAPI endpoints."""

from typing import Any

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000, description="Incident question or follow-up")
    thread_id: str | None = Field(
        default=None,
        max_length=128,
        description="Conversation thread ID for persistent memory (auto-generated if omitted)",
    )


class ChatResponse(BaseModel):
    thread_id: str
    answer: str
    mode: str
    llm_provider: str
    llm_model: str | None
    vector_store: str
    sources: list[dict[str, Any]]
    trace: list[str]
    is_supported: bool | None
    is_useful: bool | None
    support_feedback: str = ""
    usefulness_feedback: str = ""
    insufficient_evidence: bool = False


class UploadResponse(BaseModel):
    id: str
    filename: str
    file_type: str
    char_count: int
    chunk_count: int
    chunk_preview: str
    vector_backend: str
    indexed_in_pinecone: bool
    message: str


class HealthResponse(BaseModel):
    status: str
    stage: str
    services_configured: dict[str, bool]
    active_llm_provider: str
    active_llm_model: str | None
    active_vector_store: str
    active_web_search: str
    active_checkpointer: str
    active_rate_limiter: str
    indexed_chunks: int
    graph_nodes: list[str]

"""Shared LangGraph State schema for the Incident Response Self-RAG agent.

Think of `IncidentAgentState` as the shared whiteboard passed from node to node.
Each node reads what it needs and returns ONLY the fields it updates.
"""

from typing import Any, Literal, TypedDict


class EvidenceDoc(TypedDict, total=False):
    """One retrieved chunk from Pinecone, Local SQLite Hybrid, or Tavily web search."""

    source: str
    origin: Literal["pinecone", "local_kb", "tavily"]
    content: str
    score: float | None
    chunk_index: int | None
    doc_id: str | None


class IncidentAgentState(TypedDict, total=False):
    """State passed across all nodes in the Self-RAG workflow."""

    # Input & conversation memory
    thread_id: str
    user_query: str
    working_query: str
    conversation_history: list[dict[str, str]]

    # Routing decisions
    needs_private_kb: bool

    # Evidence gathered
    kb_docs: list[EvidenceDoc]
    web_docs: list[EvidenceDoc]
    relevance_grade: Literal["yes", "no", "pending"]
    relevance_reason: str
    web_grade: Literal["yes", "no", "pending"]
    web_reason: str
    web_search_available: bool

    # Bounded retry / revision counters (prevent infinite loops!)
    retrieval_retries: int
    max_retrieval_retries: int
    web_retries: int
    max_web_retries: int
    revision_count: int
    max_answer_revisions: int

    # Generation & quality checks (IsSUP / IsUSE)
    draft_answer: str
    is_supported: bool | None
    support_feedback: str
    is_useful: bool | None
    usefulness_feedback: str
    revision_feedback: str
    insufficient_evidence: bool

    # Final output & transparency
    final_answer: str
    sources: list[dict[str, Any]]
    trace: list[str]
    mode: str

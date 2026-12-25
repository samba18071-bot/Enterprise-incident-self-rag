"""Deterministic tests for LocalSQLiteVectorStore and every Self-RAG branch."""

from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from app.agent.graph import build_self_rag_graph
from app.agent.schemas import (
    ContextualizedQuery,
    RelevanceGrade,
    RetrievalDecision,
    RewrittenQuery,
    SupportCheck,
    UsefulnessCheck,
)
from app.agent.web_search import DisabledWebSearch
from app.config import Settings
from app.db.sqlite import init_db
from app.ingestion.chunker import chunk_text
from app.ingestion.vector_store import LocalSQLiteVectorStore
from app.main import create_app


class _FakeStructuredRunnable:
    def __init__(self, llm: "FakeLLM", schema: type[Any]) -> None:
        self.llm = llm
        self.schema = schema

    async def ainvoke(self, messages: list[Any]) -> Any:
        return self.llm.next_structured(self.schema, messages)


class FakeLLM:
    """Scripted stand-in for ChatGroq/ChatOpenAI so all graph paths are testable offline."""

    def __init__(self, responses: dict[type[Any], list[Any]], text_replies: list[str]) -> None:
        self._responses = {k: list(v) for k, v in responses.items()}
        self._text_replies = list(text_replies)
        self.calls: list[str] = []

    def with_structured_output(self, schema: type[Any], **_: Any) -> _FakeStructuredRunnable:
        return _FakeStructuredRunnable(self, schema)

    def next_structured(self, schema: type[Any], _: list[Any]) -> Any:
        self.calls.append(schema.__name__)
        queue = self._responses[schema]
        return queue.pop(0) if len(queue) > 1 else queue[0]

    async def ainvoke(self, _: list[Any]) -> Any:
        self.calls.append("generate")
        reply = self._text_replies.pop(0) if len(self._text_replies) > 1 else self._text_replies[0]
        return type("Msg", (), {"content": reply})()


class FakeWebSearch:
    enabled = True

    def __init__(self, docs: list[dict[str, Any]]) -> None:
        self._docs = docs
        self.queries: list[str] = []

    async def search(self, query: str, max_results: int = 5) -> list[dict[str, Any]]:
        self.queries.append(query)
        return self._docs[:max_results]


def _base_state(query: str, *, max_retrieval_retries: int = 2, max_revisions: int = 2) -> dict[str, Any]:
    return {
        "thread_id": "t-1",
        "user_query": query,
        "working_query": "",
        "conversation_history": [],
        "needs_private_kb": True,
        "kb_docs": [],
        "web_docs": [],
        "relevance_grade": "pending",
        "relevance_reason": "",
        "web_grade": "pending",
        "web_reason": "",
        "web_search_available": False,
        "retrieval_retries": 0,
        "max_retrieval_retries": max_retrieval_retries,
        "web_retries": 0,
        "max_web_retries": 1,
        "revision_count": 0,
        "max_answer_revisions": max_revisions,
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
        "mode": "test",
    }


async def test_local_vector_store_upsert_search_and_delete(tmp_path: Path) -> None:
    db_path = tmp_path / "vec.db"
    await init_db(db_path)
    store = LocalSQLiteVectorStore(db_path)

    chunks_a = chunk_text(
        "payments-api high CPU runbook. Run kubectl rollout undo deployment/payments-api to roll back.",
        doc_id="doc-a",
        source_name="payments.md",
    )
    chunks_b = chunk_text(
        "billing-cron email template configuration guide for monthly PDF invoices.",
        doc_id="doc-b",
        source_name="billing.md",
    )
    assert await store.upsert_chunks("doc-a", chunks_a) == 1
    assert await store.upsert_chunks("doc-b", chunks_b) == 1
    assert await store.count_chunks() == 2

    hits = await store.search("payments-api CPU rollback", top_k=2)
    assert hits
    assert hits[0]["source"] == "payments.md"
    assert hits[0]["origin"] == "local_kb"

    await store.delete_document("doc-a")
    assert await store.count_chunks() == 1


async def test_self_rag_happy_path_with_revision_loop(tmp_path: Path) -> None:
    db_path = tmp_path / "happy.db"
    await init_db(db_path)
    store = LocalSQLiteVectorStore(db_path)
    await store.upsert_chunks(
        "doc-1",
        chunk_text("Rollback command: kubectl rollout undo deployment/payments-api.", doc_id="doc-1", source_name="rb.md"),
    )
    llm = FakeLLM(
        responses={
            RetrievalDecision: [RetrievalDecision(needs_private_kb=True, reason="incident query")],
            RelevanceGrade: [RelevanceGrade(relevant=True, reason="contains rollback command")],
            SupportCheck: [
                SupportCheck(is_supported=False, feedback="Remove invented replica count"),
                SupportCheck(is_supported=True, feedback="All claims grounded"),
            ],
            UsefulnessCheck: [UsefulnessCheck(is_useful=True, feedback="Clear and actionable")],
        },
        text_replies=[
            "Scale to 99 pods and run kubectl rollout undo deployment/payments-api [rb.md].",
            "Run `kubectl rollout undo deployment/payments-api` [rb.md].",
        ],
    )
    settings = Settings.without_env_file(sqlite_db_path=db_path, upload_dir=tmp_path / "u")
    graph = build_self_rag_graph(
        llm=llm,
        llm_provider="groq",
        vector_store=store,
        web_search=DisabledWebSearch(),
        settings=settings,
    )
    result = await graph.ainvoke(_base_state("How do I roll back payments-api?"))
    assert result["is_supported"] is True
    assert result["is_useful"] is True
    assert result["revision_count"] == 1
    assert "kubectl rollout undo" in result["final_answer"]
    assert result["sources"][0]["source"] == "rb.md"
    assert any("revise_answer" in step for step in result["trace"])


async def test_self_rag_rewrites_then_falls_back_to_tavily(tmp_path: Path) -> None:
    db_path = tmp_path / "web.db"
    await init_db(db_path)
    store = LocalSQLiteVectorStore(db_path)
    web = FakeWebSearch(
        [{"origin": "tavily", "source": "https://k8s.example/tls", "content": "Check cert expiry.", "score": 0.9}]
    )
    llm = FakeLLM(
        responses={
            RetrievalDecision: [RetrievalDecision(needs_private_kb=True, reason="ops question")],
            RewrittenQuery: [RewrittenQuery(query="kubernetes TLS handshake timeout", reason="broader")],
            RelevanceGrade: [RelevanceGrade(relevant=True, reason="relevant web snippet")],
            SupportCheck: [SupportCheck(is_supported=True, feedback="grounded")],
            UsefulnessCheck: [UsefulnessCheck(is_useful=True, feedback="useful")],
        },
        text_replies=["Check certificate expiry [https://k8s.example/tls]."],
    )
    settings = Settings.without_env_file(
        sqlite_db_path=db_path,
        upload_dir=tmp_path / "u",
        max_retrieval_retries=1,
    )
    graph = build_self_rag_graph(
        llm=llm,
        llm_provider="groq",
        vector_store=store,
        web_search=web,
        settings=settings,
    )
    result = await graph.ainvoke(_base_state("TLS handshake timeout?", max_retrieval_retries=1))
    assert web.queries == ["kubernetes TLS handshake timeout"]
    assert result["sources"][0]["origin"] == "tavily"
    assert any("rewrite_query" in step for step in result["trace"])
    assert any("web_search_tavily" in step for step in result["trace"])


async def test_self_rag_insufficient_evidence_without_tavily(tmp_path: Path) -> None:
    db_path = tmp_path / "notavily.db"
    await init_db(db_path)
    store = LocalSQLiteVectorStore(db_path)
    llm = FakeLLM(
        responses={
            RetrievalDecision: [RetrievalDecision(needs_private_kb=True, reason="ops")],
            RewrittenQuery: [RewrittenQuery(query="unknown outage", reason="retry")],
        },
        text_replies=[],
    )
    settings = Settings.without_env_file(
        sqlite_db_path=db_path,
        upload_dir=tmp_path / "u",
        max_retrieval_retries=1,
    )
    graph = build_self_rag_graph(
        llm=llm,
        llm_provider="groq",
        vector_store=store,
        web_search=DisabledWebSearch(),
        settings=settings,
    )
    result = await graph.ainvoke(_base_state("unknown service error 999", max_retrieval_retries=1))
    assert result["insufficient_evidence"] is True
    assert "could not find sufficient verified evidence" in result["final_answer"].lower()
    assert "groq-only mode" in result["final_answer"].lower()


async def test_self_rag_caps_unsupported_revisions_with_caution(tmp_path: Path) -> None:
    db_path = tmp_path / "cap.db"
    await init_db(db_path)
    store = LocalSQLiteVectorStore(db_path)
    await store.upsert_chunks(
        "doc-1",
        chunk_text("payments-api runbook content", doc_id="doc-1", source_name="rb.md"),
    )
    llm = FakeLLM(
        responses={
            RetrievalDecision: [RetrievalDecision(needs_private_kb=True, reason="ops")],
            RelevanceGrade: [RelevanceGrade(relevant=True, reason="ok")],
            SupportCheck: [SupportCheck(is_supported=False, feedback="Still unverified")],
        },
        text_replies=["Unverified draft answer"],
    )
    settings = Settings.without_env_file(
        sqlite_db_path=db_path,
        upload_dir=tmp_path / "u",
        max_answer_revisions=1,
    )
    graph = build_self_rag_graph(
        llm=llm,
        llm_provider="groq",
        vector_store=store,
        web_search=DisabledWebSearch(),
        settings=settings,
    )
    result = await graph.ainvoke(_base_state("payments-api question", max_revisions=1))
    assert result["revision_count"] == 1
    assert "Caution (Unverified Claims Remain)" in result["final_answer"]


def test_ingest_sample_and_chat_api_with_fake_llm(tmp_path: Path) -> None:
    settings = Settings.without_env_file(
        groq_api_key="test-key",
        sqlite_db_path=tmp_path / "api.db",
        upload_dir=tmp_path / "uploads",
    )
    fake_llm = FakeLLM(
        responses={
            ContextualizedQuery: [ContextualizedQuery(standalone_query="payments-api rollback")],
            RetrievalDecision: [RetrievalDecision(needs_private_kb=True, reason="runbook")],
            RelevanceGrade: [RelevanceGrade(relevant=True, reason="direct match")],
            SupportCheck: [SupportCheck(is_supported=True, feedback="verified")],
            UsefulnessCheck: [UsefulnessCheck(is_useful=True, feedback="actionable")],
        },
        text_replies=["Run `kubectl rollout undo deployment/payments-api -n production` [high_cpu_latency.md]."],
    )
    app = create_app(
        settings,
        llm_override=fake_llm,
        llm_provider_override="groq",
        web_search_override=DisabledWebSearch(),
    )
    with TestClient(app) as client:
        ingest = client.post("/api/documents/ingest-sample")
        assert ingest.status_code == 200
        assert ingest.json()["chunk_count"] >= 2

        # Idempotent second call
        ingest2 = client.post("/api/documents/ingest-sample")
        assert ingest2.status_code == 200

        chat = client.post("/api/chat", json={"query": "How do I roll back payments-api?"})
        assert chat.status_code == 200
        data = chat.json()
        assert data["is_supported"] is True
        assert data["is_useful"] is True
        assert data["sources"]
        assert data["sources"][0]["source"] == "high_cpu_latency.md"
        assert "excerpt" in data["sources"][0]

"""Foundation tests — run locally with zero external API keys."""

from pathlib import Path
from unittest.mock import AsyncMock

from fastapi.testclient import TestClient

from app.agent.graph import (
    build_self_rag_graph,
    route_after_grade_relevance,
    route_after_grade_web,
    route_after_support,
    route_after_usefulness,
)
from app.config import Settings
from app.ingestion.chunker import chunk_text
from app.ingestion.loader import load_document_text
from app.main import create_app

SAMPLE_RUNBOOK = Path(__file__).parent.parent / "data" / "sample_runbooks" / "high_cpu_latency.md"


def _test_settings(tmp_path: Path) -> Settings:
    return Settings.without_env_file(
        groq_api_key="",
        openai_api_key="",
        pinecone_api_key="",
        tavily_api_key="",
        enable_local_embeddings=False,
        sqlite_db_path=tmp_path / "test_copilot.db",
        upload_dir=tmp_path / "uploads",
    )


def test_load_and_chunk_sample_runbook() -> None:
    text = load_document_text(SAMPLE_RUNBOOK)
    assert "payments-api" in text

    chunks = chunk_text(
        text,
        doc_id="doc-1",
        source_name=SAMPLE_RUNBOOK.name,
        chunk_size=500,
        chunk_overlap=100,
    )
    assert len(chunks) >= 2
    assert chunks[0].metadata["doc_id"] == "doc-1"
    assert chunks[0].metadata["source"] == "high_cpu_latency.md"


def test_graph_compiles_with_expected_nodes_and_safety_caps() -> None:
    graph = build_self_rag_graph()
    expected = {
        "contextualize_followup",
        "decide_retrieval",
        "retrieve_pinecone",
        "grade_relevance",
        "rewrite_query",
        "web_search_tavily",
        "grade_web_evidence",
        "generate_answer",
        "check_support",
        "check_usefulness",
        "revise_answer",
        "finalize_response",
    }
    assert expected.issubset(set(graph.nodes.keys()))

    assert route_after_grade_relevance(
        {"relevance_grade": "no", "retrieval_retries": 0, "max_retrieval_retries": 2}
    ) == "rewrite"
    assert route_after_grade_relevance(
        {"relevance_grade": "no", "retrieval_retries": 2, "max_retrieval_retries": 2}
    ) == "web_fallback"
    assert route_after_grade_web(
        {"web_grade": "no", "web_retries": 1, "max_web_retries": 1}
    ) == "insufficient"
    assert route_after_support(
        {"is_supported": False, "revision_count": 2, "max_answer_revisions": 2}
    ) == "finalize"
    assert route_after_usefulness(
        {"is_useful": False, "revision_count": 1, "max_answer_revisions": 2}
    ) == "revise"


def test_api_end_to_end_without_api_keys(tmp_path: Path) -> None:
    app = create_app(_test_settings(tmp_path))
    with TestClient(app) as client:
        assert client.get("/").status_code == 200
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"
        assert health.json()["active_vector_store"] == "local_sqlite_hybrid"

        with SAMPLE_RUNBOOK.open("rb") as f:
            upload = client.post(
                "/api/upload",
                files={"file": (SAMPLE_RUNBOOK.name, f, "text/markdown")},
            )
        assert upload.status_code == 200
        upload_data = upload.json()
        assert upload_data["chunk_count"] >= 2
        assert upload_data["vector_backend"] == "local_sqlite_hybrid"

        docs = client.get("/api/documents")
        assert docs.status_code == 200
        assert len(docs.json()["documents"]) == 1

        chat = client.post("/api/chat", json={"query": "payments-api CPU is 95%"})
        assert chat.status_code == 200
        chat_data = chat.json()
        assert chat_data["mode"] == "phase_1_skeleton"
        assert any("contextualize_followup" in step for step in chat_data["trace"])
        assert "finalize_response" in chat_data["trace"]

        history = client.get(f"/api/history?thread_id={chat_data['thread_id']}")
        assert history.status_code == 200
        assert len(history.json()["messages"]) == 2

        threads = client.get("/api/threads")
        assert threads.status_code == 200
        assert len(threads.json()["threads"]) == 1

        audit = client.get("/api/audit")
        assert audit.status_code == 200
        assert len(audit.json()["audit_logs"]) == 1

        # Clean deletion cascades properly
        assert client.delete(f"/api/documents/{upload_data['id']}").status_code == 200
        assert client.get("/api/documents").json()["documents"] == []
        assert client.delete(f"/api/threads/{chat_data['thread_id']}").status_code == 200
        assert client.get("/api/threads").json()["threads"] == []


def test_health_check_survives_vector_store_count_failure(tmp_path: Path) -> None:
    app = create_app(_test_settings(tmp_path))
    with TestClient(app) as client:
        app.state.vector_store.count_chunks = AsyncMock(
            side_effect=RuntimeError("index unavailable")
        )
        health = client.get("/api/health")

    assert health.status_code == 200
    assert health.json()["indexed_chunks"] == 0

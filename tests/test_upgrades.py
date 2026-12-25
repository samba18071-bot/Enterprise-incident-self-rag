"""Tests for v2.0 upgrades: Hybrid RRF dense+BM25, SSE streaming, API auth, rate limiting & headers."""

import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.db.sqlite import init_db
from app.ingestion.chunker import chunk_text
from app.ingestion.loader import load_document_text
from app.ingestion.vector_store import LocalSQLiteVectorStore, reciprocal_rank_fusion
from app.main import create_app

SAMPLE_DIR = Path(__file__).parent.parent / "data" / "sample_runbooks"


def test_reciprocal_rank_fusion_promotes_shared_hits() -> None:
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "d", "a"]])
    top_id = max(fused, key=lambda key: fused[key])
    assert top_id in {"a", "b"}
    assert fused["a"] > fused["c"]
    assert fused["b"] > fused["d"]


async def test_dense_hybrid_rrf_handles_paraphrased_queries(tmp_path: Path) -> None:
    db_path = tmp_path / "rrf.db"
    await init_db(db_path)
    store = LocalSQLiteVectorStore(db_path, enable_dense=True)

    for path in sorted(SAMPLE_DIR.glob("*.md")):
        chunks = chunk_text(
            load_document_text(path),
            doc_id=path.stem,
            source_name=path.name,
        )
        await store.upsert_chunks(path.stem, chunks)

    hits = await store.search("container keeps dying from running out of RAM and restarting", top_k=2)
    assert hits
    assert hits[0]["source"] == "k8s_crashloopbackoff_triage.md"

    hits_pg = await store.search("relational database refuses new sessions because workers hogged every slot", top_k=2)
    assert hits_pg
    assert hits_pg[0]["source"] == "database_connection_pool_exhaustion.md"


def test_sse_stream_endpoint_emits_steps_and_final(tmp_path: Path) -> None:
    settings = Settings.without_env_file(
        groq_api_key="",
        enable_local_embeddings=False,
        sqlite_db_path=tmp_path / "sse.db",
        upload_dir=tmp_path / "uploads",
    )
    app = create_app(settings)
    with TestClient(app) as client:
        with client.stream("POST", "/api/chat/stream", json={"query": "high CPU alert"}) as res:
            assert res.status_code == 200
            assert res.headers["content-type"].startswith("text/event-stream")
            body = "".join(res.iter_text())

        events: list[tuple[str, dict]] = []
        for block in body.strip().split("\n\n"):
            evt = ""
            data_str = ""
            for line in block.split("\n"):
                if line.startswith("event:"):
                    evt = line[6:].strip()
                elif line.startswith("data:"):
                    data_str = line[5:].strip()
            if evt and data_str:
                events.append((evt, json.loads(data_str)))

        names = [e for e, _ in events]
        assert names[0] == "start"
        assert "step" in names
        assert names[-1] == "final"
        final_payload = events[-1][1]
        assert final_payload["trace"]
        assert len(client.get("/api/audit").json()["audit_logs"]) == 1


def test_optional_api_key_auth_and_security_headers(tmp_path: Path) -> None:
    settings = Settings.without_env_file(
        groq_api_key="",
        enable_local_embeddings=False,
        app_api_key="super-secret-token",
        sqlite_db_path=tmp_path / "auth.db",
        upload_dir=tmp_path / "uploads",
    )
    app = create_app(settings)
    with TestClient(app) as client:
        # /api/health stays open and includes security headers
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.headers["x-content-type-options"] == "nosniff"
        assert health.headers["x-frame-options"] == "DENY"
        assert health.headers["referrer-policy"] == "strict-origin-when-cross-origin"
        assert health.json()["services_configured"]["api_auth"] is True

        # Protected routes reject missing / wrong keys
        assert client.get("/api/documents").status_code == 401
        assert client.get("/api/documents", headers={"X-API-Key": "wrong"}).status_code == 401
        assert client.post("/api/chat", json={"query": "test"}).status_code == 401

        # Accept both X-API-Key and Authorization: Bearer
        assert (
            client.get("/api/documents", headers={"X-API-Key": "super-secret-token"}).status_code
            == 200
        )
        assert (
            client.get(
                "/api/audit",
                headers={"Authorization": "Bearer super-secret-token"},
            ).status_code
            == 200
        )


def test_rate_limiter_enforces_429(tmp_path: Path) -> None:
    settings = Settings.without_env_file(
        groq_api_key="",
        enable_local_embeddings=False,
        rate_limit_chat_per_min=2,
        sqlite_db_path=tmp_path / "rl.db",
        upload_dir=tmp_path / "uploads",
    )
    app = create_app(settings)
    with TestClient(app) as client:
        assert client.post("/api/chat", json={"query": "one"}).status_code == 200
        assert client.post("/api/chat", json={"query": "two"}).status_code == 200
        blocked = client.post("/api/chat", json={"query": "three"})
        assert blocked.status_code == 429
        assert "retry-after" in {k.lower() for k in blocked.headers}

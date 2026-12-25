"""Tests for DOCX/TXT/MD ingestion, multi-runbook ranking, security checks, /api/graph, and CLI."""

from pathlib import Path

from docx import Document as DocxDocument
from fastapi.testclient import TestClient

from app.config import Settings
from app.db.sqlite import init_db
from app.ingestion.loader import load_document_text
from app.ingestion.vector_store import LocalSQLiteVectorStore
from app.main import create_app

SAMPLE_DIR = Path(__file__).parent.parent / "data" / "sample_runbooks"


def _minimal_settings(tmp_path: Path) -> Settings:
    return Settings.without_env_file(
        groq_api_key="",
        openai_api_key="",
        pinecone_api_key="",
        tavily_api_key="",
        enable_local_embeddings=False,
        sqlite_db_path=tmp_path / "ingest.db",
        upload_dir=tmp_path / "uploads",
    )


def test_docx_and_txt_loaders(tmp_path: Path) -> None:
    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("Restart auth-service carefully.", encoding="utf-8")
    assert "auth-service" in load_document_text(txt_file)

    docx_file = tmp_path / "sop.docx"
    doc = DocxDocument()
    doc.add_paragraph("SOP: Redis Eviction Spike")
    doc.add_paragraph("Check used_memory_rss and maxmemory-policy.")
    doc.save(str(docx_file))
    extracted = load_document_text(docx_file)
    assert "Redis Eviction Spike" in extracted
    assert "maxmemory-policy" in extracted


async def test_multi_runbook_retrieval_ranks_correct_document(tmp_path: Path) -> None:
    settings = _minimal_settings(tmp_path)
    app = create_app(settings)
    with TestClient(app) as client:
        res = client.post("/api/documents/ingest-sample")
        assert res.status_code == 200
        data = res.json()
        assert len(data["ingested"]) == 3
        assert data["chunk_count"] >= 3

        # Re-running is idempotent
        res2 = client.post("/api/documents/ingest-sample")
        assert res2.status_code == 200
        assert res2.json()["ingested"] == []
        assert len(res2.json()["skipped"]) == 3

        # Check Mermaid graph endpoint
        graph_res = client.get("/api/graph")
        assert graph_res.status_code == 200
        mermaid = graph_res.json()["mermaid"]
        assert "contextualize_followup" in mermaid
        assert "check_support" in mermaid
        assert "check_usefulness" in mermaid

    await init_db(settings.sqlite_db_path)
    store = LocalSQLiteVectorStore(settings.sqlite_db_path)

    hits_cpu = await store.search("payments-api CPU 90% rollout undo", top_k=1)
    assert hits_cpu[0]["source"] == "high_cpu_latency.md"

    hits_pg = await store.search("pg_pool_active_connections too many clients PgBouncer", top_k=1)
    assert hits_pg[0]["source"] == "database_connection_pool_exhaustion.md"

    hits_k8s = await store.search("CrashLoopBackOff exit code 137 OOMKilled kubectl logs", top_k=1)
    assert hits_k8s[0]["source"] == "k8s_crashloopbackoff_triage.md"


def test_upload_validation_and_path_traversal_safety(tmp_path: Path) -> None:
    app = create_app(_minimal_settings(tmp_path))
    with TestClient(app) as client:
        bad_ext = client.post(
            "/api/upload",
            files={"file": ("evil.exe", b"binary", "application/octet-stream")},
        )
        assert bad_ext.status_code == 400

        empty = client.post(
            "/api/upload",
            files={"file": ("empty.md", b"", "text/markdown")},
        )
        assert empty.status_code == 400

        # Filename with traversal segments is sanitized to its basename inside upload_dir
        traversal = client.post(
            "/api/upload",
            files={"file": ("../../safe_note.md", b"# Incident Note\nCheck gateway logs.", "text/markdown")},
        )
        assert traversal.status_code == 200
        assert traversal.json()["filename"] == "safe_note.md"
        assert not (tmp_path.parent / "safe_note.md").exists()


def test_pdf_loader_with_minimal_valid_pdf(tmp_path: Path) -> None:
    # Construct a tiny, valid 1-page PDF containing readable text.
    pdf_bytes = (
        b"%PDF-1.4\n"
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n"
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n"
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 300 144] "
        b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n"
        b"4 0 obj << /Length 55 >> stream\n"
        b"BT /F1 12 Tf 20 100 Td (Runbook PDF test ok) Tj ET\n"
        b"endstream endobj\n"
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n"
        b"xref\n0 6\n0000000000 65535 f \n"
        b"0000000009 00000 n \n0000000058 00000 n \n0000000115 00000 n \n"
        b"0000000241 00000 n \n0000000346 00000 n \n"
        b"trailer << /Size 6 /Root 1 0 R >>\nstartxref\n417\n%%EOF\n"
    )
    pdf_path = tmp_path / "tiny.pdf"
    pdf_path.write_bytes(pdf_bytes)
    extracted = load_document_text(pdf_path)
    assert "Runbook PDF test ok" in extracted

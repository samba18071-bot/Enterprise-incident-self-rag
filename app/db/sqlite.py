"""SQLite persistence layer (Memory, Document Catalog, Local Chunks & Audit Logs).

LangGraph checkpoints (graph execution state per `thread_id`) are managed by
`AsyncSqliteSaver` pointing at the same SQLite database file, while these tables
store clean app-level data for `/api/documents`, `/api/threads`, `/api/history`,
`/api/audit`, and the built-in local hybrid vector index.
"""

import json
from pathlib import Path
from typing import Any

import aiosqlite

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    file_type TEXT NOT NULL,
    char_count INTEGER NOT NULL,
    chunk_count INTEGER NOT NULL,
    storage_path TEXT NOT NULL,
    vector_backend TEXT NOT NULL DEFAULT 'local',
    indexed_in_pinecone INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS document_chunks (
    id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    source TEXT NOT NULL,
    text TEXT NOT NULL,
    tokens_json TEXT NOT NULL,
    token_count INTEGER NOT NULL,
    metadata_json TEXT NOT NULL,
    embedding_blob BLOB,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (doc_id) REFERENCES documents(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON document_chunks(doc_id);

CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    thread_id TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    sources_json TEXT NOT NULL DEFAULT '[]',
    meta_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_messages_thread_id ON messages(thread_id);

CREATE TABLE IF NOT EXISTS audit_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    thread_id TEXT NOT NULL,
    query TEXT NOT NULL,
    action TEXT NOT NULL,
    sources_json TEXT NOT NULL DEFAULT '[]',
    trace_json TEXT NOT NULL DEFAULT '[]',
    is_supported INTEGER,
    is_useful INTEGER,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_audit_thread_id ON audit_logs(thread_id);
"""


def _ensure_parent(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)


async def _migrate_legacy_columns(conn: aiosqlite.Connection) -> None:
    """Safely add new columns if upgrading an existing Phase 1 SQLite database."""
    doc_cols = {
        row[1] for row in await (await conn.execute("PRAGMA table_info(documents)")).fetchall()
    }
    if "vector_backend" not in doc_cols:
        await conn.execute(
            "ALTER TABLE documents ADD COLUMN vector_backend TEXT NOT NULL DEFAULT 'local'"
        )

    msg_cols = {
        row[1] for row in await (await conn.execute("PRAGMA table_info(messages)")).fetchall()
    }
    if "meta_json" not in msg_cols:
        await conn.execute("ALTER TABLE messages ADD COLUMN meta_json TEXT NOT NULL DEFAULT '{}'")

    chunk_cols = {
        row[1] for row in await (await conn.execute("PRAGMA table_info(document_chunks)")).fetchall()
    }
    if "embedding_blob" not in chunk_cols:
        await conn.execute("ALTER TABLE document_chunks ADD COLUMN embedding_blob BLOB")


async def init_db(db_path: Path) -> None:
    """Create database tables (and migrate any Phase 1 tables) if needed."""
    _ensure_parent(db_path)
    async with aiosqlite.connect(db_path) as conn:
        await conn.execute("PRAGMA foreign_keys=ON;")
        await conn.execute("PRAGMA journal_mode=WAL;")
        await conn.executescript(SCHEMA_SQL)
        await _migrate_legacy_columns(conn)
        await conn.commit()


async def save_document_record(
    db_path: Path,
    *,
    doc_id: str,
    filename: str,
    file_type: str,
    char_count: int,
    chunk_count: int,
    storage_path: str,
    vector_backend: str = "local",
    indexed_in_pinecone: bool = False,
) -> None:
    """Insert metadata for an uploaded runbook or SOP."""
    async with aiosqlite.connect(db_path) as conn:
        await conn.execute(
            """
            INSERT INTO documents (
                id, filename, file_type, char_count, chunk_count,
                storage_path, vector_backend, indexed_in_pinecone
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                doc_id,
                filename,
                file_type,
                char_count,
                chunk_count,
                storage_path,
                vector_backend,
                int(indexed_in_pinecone),
            ),
        )
        await conn.commit()


async def get_document_record(db_path: Path, doc_id: str) -> dict[str, Any] | None:
    """Fetch one document metadata record by ID."""
    async with aiosqlite.connect(db_path) as conn:
        conn.row_factory = aiosqlite.Row
        cursor = await conn.execute(
            """
            SELECT id, filename, file_type, char_count, chunk_count,
                   storage_path, vector_backend, indexed_in_pinecone, created_at
            FROM documents
            WHERE id = ?
            """,
            (doc_id,),
        )
        row = await cursor.fetchone()
        if row is None:
            return None
        return {**dict(row), "indexed_in_pinecone": bool(row["indexed_in_pinecone"])}


async def list_documents(db_path: Path) -> list[dict[str, Any]]:
    """Return all uploaded document records, newest first."""
    async with aiosqlite.connect(db_path) as conn:
        conn.row_factory = aiosqlite.Row
        cursor = await conn.execute(
            """
            SELECT id, filename, file_type, char_count, chunk_count,
                   vector_backend, indexed_in_pinecone, created_at
            FROM documents
            ORDER BY created_at DESC, rowid DESC
            """
        )
        rows = await cursor.fetchall()
        return [
            {
                **dict(row),
                "indexed_in_pinecone": bool(row["indexed_in_pinecone"]),
            }
            for row in rows
        ]


async def delete_document_record(db_path: Path, doc_id: str) -> bool:
    """Delete a document record and cascade-delete its local chunks."""
    async with aiosqlite.connect(db_path) as conn:
        await conn.execute("PRAGMA foreign_keys=ON;")
        cursor = await conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
        await conn.commit()
        return cursor.rowcount > 0


async def save_message(
    db_path: Path,
    *,
    thread_id: str,
    role: str,
    content: str,
    sources: list[dict[str, Any]] | None = None,
    meta: dict[str, Any] | None = None,
) -> None:
    """Persist one user or assistant message in a conversation thread."""
    async with aiosqlite.connect(db_path) as conn:
        await conn.execute(
            """
            INSERT INTO messages (thread_id, role, content, sources_json, meta_json)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                thread_id,
                role,
                content,
                json.dumps(sources or []),
                json.dumps(meta or {}),
            ),
        )
        await conn.commit()


async def get_history(db_path: Path, thread_id: str | None = None) -> list[dict[str, Any]]:
    """Return conversation messages for a specific thread (or all threads if omitted)."""
    async with aiosqlite.connect(db_path) as conn:
        conn.row_factory = aiosqlite.Row
        if thread_id:
            cursor = await conn.execute(
                """
                SELECT id, thread_id, role, content, sources_json, meta_json, created_at
                FROM messages
                WHERE thread_id = ?
                ORDER BY id ASC
                """,
                (thread_id,),
            )
        else:
            cursor = await conn.execute(
                """
                SELECT id, thread_id, role, content, sources_json, meta_json, created_at
                FROM messages
                ORDER BY id ASC
                """
            )
        rows = await cursor.fetchall()
        return [
            {
                "id": row["id"],
                "thread_id": row["thread_id"],
                "role": row["role"],
                "content": row["content"],
                "sources": json.loads(row["sources_json"]),
                "meta": json.loads(row["meta_json"] or "{}"),
                "created_at": row["created_at"],
            }
            for row in rows
        ]


async def list_threads(db_path: Path, limit: int = 30) -> list[dict[str, Any]]:
    """List distinct incident conversation threads ordered by most recent activity."""
    async with aiosqlite.connect(db_path) as conn:
        conn.row_factory = aiosqlite.Row
        cursor = await conn.execute(
            """
            SELECT
                m.thread_id,
                COUNT(*) AS message_count,
                MAX(m.created_at) AS last_activity,
                MAX(m.id) AS last_msg_id,
                (
                    SELECT content FROM messages m2
                    WHERE m2.thread_id = m.thread_id AND m2.role = 'user'
                    ORDER BY m2.id ASC LIMIT 1
                ) AS title
            FROM messages m
            GROUP BY m.thread_id
            ORDER BY last_msg_id DESC
            LIMIT ?
            """,
            (limit,),
        )
        rows = await cursor.fetchall()
        return [
            {
                "thread_id": row["thread_id"],
                "title": (row["title"] or "Incident investigation")[:80],
                "message_count": row["message_count"],
                "last_activity": row["last_activity"],
            }
            for row in rows
        ]


async def delete_thread(db_path: Path, thread_id: str) -> bool:
    """Delete messages and audit logs belonging to a thread."""
    async with aiosqlite.connect(db_path) as conn:
        cursor = await conn.execute("DELETE FROM messages WHERE thread_id = ?", (thread_id,))
        await conn.execute("DELETE FROM audit_logs WHERE thread_id = ?", (thread_id,))
        await conn.commit()
        return cursor.rowcount > 0


async def save_audit_log(
    db_path: Path,
    *,
    thread_id: str,
    query: str,
    action: str,
    sources: list[dict[str, Any]],
    trace: list[str],
    is_supported: bool | None = None,
    is_useful: bool | None = None,
) -> None:
    """Record an auditable trace of each incident investigation turn."""
    async with aiosqlite.connect(db_path) as conn:
        await conn.execute(
            """
            INSERT INTO audit_logs (
                thread_id, query, action, sources_json, trace_json,
                is_supported, is_useful
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                thread_id,
                query,
                action,
                json.dumps(sources),
                json.dumps(trace),
                None if is_supported is None else int(is_supported),
                None if is_useful is None else int(is_useful),
            ),
        )
        await conn.commit()


async def list_audit_logs(db_path: Path, limit: int = 50) -> list[dict[str, Any]]:
    """Return recent audit log rows, newest first."""
    async with aiosqlite.connect(db_path) as conn:
        conn.row_factory = aiosqlite.Row
        cursor = await conn.execute(
            """
            SELECT id, thread_id, query, action, sources_json, trace_json,
                   is_supported, is_useful, created_at
            FROM audit_logs
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        )
        rows = await cursor.fetchall()
        return [
            {
                "id": row["id"],
                "thread_id": row["thread_id"],
                "query": row["query"],
                "action": row["action"],
                "sources": json.loads(row["sources_json"]),
                "trace": json.loads(row["trace_json"]),
                "is_supported": None if row["is_supported"] is None else bool(row["is_supported"]),
                "is_useful": None if row["is_useful"] is None else bool(row["is_useful"]),
                "created_at": row["created_at"],
            }
            for row in rows
        ]

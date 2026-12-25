"""Vector Store abstraction supporting:

1. `LocalSQLiteVectorStore` (Default — 100% free & local, zero API keys):
   - When `enable_dense=True`: True **Dense Semantic (`BAAI/bge-small-en-v1.5` via fastembed)
     + Sparse BM25** fused with **Reciprocal Rank Fusion (RRF)**, stored as compact float32 BLOBs
     inside SQLite!
   - When `enable_dense=False` (or if fastembed is unavailable): fast lexical BM25 + TF-IDF cosine.
2. `PineconeVectorStoreWrapper` (Optional cloud mode matching the architecture diagram):
   - OpenAI `text-embedding-3-large` (3,072d) + Pinecone namespace `runbooks`.
"""

import asyncio
import json
import logging
import math
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol, cast

import aiosqlite
import numpy as np
from pydantic import SecretStr

from app.config import Settings
from app.ingestion.chunker import DocumentChunk

logger = logging.getLogger(__name__)

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "do",
        "for", "from", "how", "i", "if", "in", "is", "it", "me", "my", "of",
        "on", "or", "our", "should", "that", "the", "this", "to", "was", "we",
        "what", "when", "where", "which", "who", "why", "will", "with", "you",
    }
)

_COMPOUND_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_./:-]*[a-z0-9]|[a-z0-9]+")
_SUB_TOKEN_RE = re.compile(r"[a-z0-9]+")
_RRF_K = 60
_DENSE_MIN_SIMILARITY = 0.42


def tokenize(text: str) -> list[str]:
    """Tokenize SRE text while keeping compound identifiers and their parts."""
    lowered = text.lower()
    tokens: list[str] = []
    for match in _COMPOUND_TOKEN_RE.findall(lowered):
        if len(match) <= 1 or match in _STOPWORDS:
            continue
        tokens.append(match)
        if any(sep in match for sep in ("-", "_", "/", ":", ".")):
            for part in _SUB_TOKEN_RE.findall(match):
                if len(part) > 1 and part not in _STOPWORDS and part != match:
                    tokens.append(part)
    return tokens


@lru_cache(maxsize=2)
def _load_local_embedder(model_name: str) -> Any:
    from fastembed import TextEmbedding

    return TextEmbedding(model_name=model_name)


def _pack_vector(vec: Any) -> bytes:
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm > 0.0:
        arr = arr / norm
    return arr.tobytes()


def _unpack_vector(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32)


def reciprocal_rank_fusion(
    ranked_lists: list[list[str]],
    *,
    k: int = _RRF_K,
) -> dict[str, float]:
    """Combine multiple ranked doc-ID lists using industry-standard RRF."""
    scores: dict[str, float] = {}
    for ranking in ranked_lists:
        for rank, item_id in enumerate(ranking, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (k + rank)
    return scores


class VectorStore(Protocol):
    """Common interface implemented by both Local SQLite and Pinecone stores."""

    backend_name: str

    async def upsert_chunks(self, doc_id: str, chunks: list[DocumentChunk]) -> int: ...

    async def search(self, query: str, top_k: int = 3) -> list[dict[str, Any]]: ...

    async def delete_document(self, doc_id: str) -> None: ...

    async def count_chunks(self) -> int: ...


class LocalSQLiteVectorStore:
    """Persistent SQLite hybrid index: Dense (`fastembed` ONNX) + Sparse BM25 via RRF."""

    def __init__(
        self,
        db_path: Path,
        *,
        enable_dense: bool = False,
        embedding_model: str = "BAAI/bge-small-en-v1.5",
    ) -> None:
        self.db_path = db_path
        self.embedding_model = embedding_model
        self.enable_dense = enable_dense
        self.backend_name = "local_hybrid_rrf" if enable_dense else "local_sqlite_hybrid"

    async def _embed_texts(self, texts: list[str]) -> list[bytes] | None:
        if not self.enable_dense or not texts:
            return None
        try:
            def _run() -> list[bytes]:
                embedder = _load_local_embedder(self.embedding_model)
                return [_pack_vector(v) for v in embedder.embed(texts)]

            return await asyncio.to_thread(_run)
        except Exception as exc:  # noqa: BLE001 — gracefully fall back to BM25 if ONNX/HF unavailable
            logger.warning("Local dense embeddings unavailable (%s); using lexical BM25.", exc)
            return None

    async def upsert_chunks(self, doc_id: str, chunks: list[DocumentChunk]) -> int:
        if not chunks:
            return 0
        blobs = await self._embed_texts([c.text for c in chunks])
        async with aiosqlite.connect(self.db_path) as conn:
            await conn.execute("DELETE FROM document_chunks WHERE doc_id = ?", (doc_id,))
            rows = []
            for idx, chunk in enumerate(chunks):
                toks = tokenize(chunk.text)
                rows.append(
                    (
                        f"{doc_id}::{chunk.chunk_index}",
                        doc_id,
                        chunk.chunk_index,
                        str(chunk.metadata.get("source", "unknown")),
                        chunk.text,
                        json.dumps(Counter(toks)),
                        len(toks),
                        json.dumps(chunk.metadata),
                        blobs[idx] if blobs is not None else None,
                    )
                )
            await conn.executemany(
                """
                INSERT INTO document_chunks (
                    id, doc_id, chunk_index, source, text,
                    tokens_json, token_count, metadata_json, embedding_blob
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            await conn.commit()
        return len(rows)

    async def _ensure_embeddings(self, rows: list[aiosqlite.Row]) -> dict[str, bytes]:
        """Lazily backfill dense embedding BLOBs for pre-existing chunks."""
        present: dict[str, bytes] = {}
        missing_rows: list[aiosqlite.Row] = []
        for row in rows:
            blob = row["embedding_blob"]
            if blob:
                present[str(row["id"])] = bytes(blob)
            else:
                missing_rows.append(row)

        if not missing_rows:
            return present

        blobs = await self._embed_texts([str(r["text"]) for r in missing_rows])
        if blobs is None:
            return present

        updates = [(blob, str(r["id"])) for r, blob in zip(missing_rows, blobs, strict=True)]
        async with aiosqlite.connect(self.db_path) as conn:
            await conn.executemany(
                "UPDATE document_chunks SET embedding_blob = ? WHERE id = ?",
                updates,
            )
            await conn.commit()
        for blob, row_id in updates:
            present[row_id] = blob
        return present

    async def search(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        query_tokens = tokenize(query)
        async with aiosqlite.connect(self.db_path) as conn:
            conn.row_factory = aiosqlite.Row
            cursor = await conn.execute(
                """
                SELECT id, doc_id, chunk_index, source, text,
                       tokens_json, token_count, embedding_blob
                FROM document_chunks
                """
            )
            rows = list(await cursor.fetchall())

        if not rows:
            return []

        by_id: dict[str, aiosqlite.Row] = {str(r["id"]): r for r in rows}

        # 1. Sparse BM25 + TF-IDF cosine ranking
        bm25_scores: dict[str, float] = {}
        tfidf_cosines: dict[str, float] = {}
        if query_tokens:
            n_docs = len(rows)
            query_tf = Counter(query_tokens)
            parsed: list[tuple[str, dict[str, int], int]] = []
            df: Counter[str] = Counter()
            total_len = 0

            for row in rows:
                tf: dict[str, int] = json.loads(row["tokens_json"])
                dl = int(row["token_count"]) or 1
                total_len += dl
                parsed.append((str(row["id"]), tf, dl))
                for term in tf:
                    df[term] += 1

            avg_dl = total_len / n_docs if n_docs else 1.0
            k1 = 1.5
            b = 0.75

            def idf(term: str) -> float:
                return math.log(1.0 + (n_docs - df.get(term, 0) + 0.5) / (df.get(term, 0) + 0.5))

            q_weights = {t: (1.0 + math.log(c)) * idf(t) for t, c in query_tf.items()}
            q_norm = math.sqrt(sum(w * w for w in q_weights.values())) or 1.0

            for row_id, tf, dl in parsed:
                bm25 = 0.0
                dot = 0.0
                doc_norm_sq = 0.0
                for term, count in tf.items():
                    w = (1.0 + math.log(count)) * idf(term)
                    doc_norm_sq += w * w
                    if term in query_tf:
                        dot += w * q_weights[term]
                        denom = count + k1 * (1.0 - b + b * dl / avg_dl)
                        bm25 += idf(term) * ((count * (k1 + 1.0)) / denom)
                if bm25 > 0.0:
                    cos = dot / (q_norm * (math.sqrt(doc_norm_sq) or 1.0))
                    tfidf_cosines[row_id] = cos
                    bm25_scores[row_id] = 0.65 * bm25 + 0.35 * (cos * 5.0)

        bm25_ranked = sorted(bm25_scores, key=lambda i: bm25_scores[i], reverse=True)

        # 2. Dense semantic cosine ranking (if enabled)
        dense_cosines: dict[str, float] = {}
        dense_ranked: list[str] = []
        if self.enable_dense:
            blobs = await self._ensure_embeddings(rows)
            q_blobs = await self._embed_texts([query])
            if blobs and q_blobs:
                q_vec = _unpack_vector(q_blobs[0])
                for row_id, blob in blobs.items():
                    d_vec = _unpack_vector(blob)
                    if d_vec.shape == q_vec.shape:
                        sim = float(np.dot(q_vec, d_vec))
                        dense_cosines[row_id] = sim
                dense_ranked = [
                    rid
                    for rid in sorted(dense_cosines, key=lambda i: dense_cosines[i], reverse=True)
                    if dense_cosines[rid] >= _DENSE_MIN_SIMILARITY
                ]

        # 3. Combine with Reciprocal Rank Fusion (RRF) when dense is active
        if self.enable_dense and dense_ranked:
            candidate_lists = [dense_ranked[: top_k * 4]]
            if bm25_ranked:
                candidate_lists.append(bm25_ranked[: top_k * 4])
            rrf_scores = reciprocal_rank_fusion(candidate_lists)
            ordered = sorted(rrf_scores, key=lambda i: rrf_scores[i], reverse=True)[:top_k]
            max_rrf = rrf_scores[ordered[0]] if ordered else 1.0

            return [
                {
                    "origin": "local_kb",
                    "source": by_id[rid]["source"],
                    "doc_id": by_id[rid]["doc_id"],
                    "chunk_index": int(by_id[rid]["chunk_index"]),
                    "content": by_id[rid]["text"],
                    "score": round(
                        min(
                            1.0,
                            0.45 * (rrf_scores[rid] / max_rrf)
                            + 0.55 * max(0.0, dense_cosines.get(rid, 0.0)),
                        ),
                        3,
                    ),
                }
                for rid in ordered
            ]

        # Lexical-only fallback ranking
        if not bm25_ranked:
            return []
        max_raw = bm25_scores[bm25_ranked[0]] or 1.0
        return [
            {
                "origin": "local_kb",
                "source": by_id[rid]["source"],
                "doc_id": by_id[rid]["doc_id"],
                "chunk_index": int(by_id[rid]["chunk_index"]),
                "content": by_id[rid]["text"],
                "score": round(
                    min(1.0, 0.5 * (bm25_scores[rid] / max_raw) + 0.5 * min(1.0, tfidf_cosines.get(rid, 0.0) * 2.0)),
                    3,
                ),
            }
            for rid in bm25_ranked[:top_k]
        ]

    async def delete_document(self, doc_id: str) -> None:
        async with aiosqlite.connect(self.db_path) as conn:
            await conn.execute("DELETE FROM document_chunks WHERE doc_id = ?", (doc_id,))
            await conn.commit()

    async def count_chunks(self) -> int:
        async with aiosqlite.connect(self.db_path) as conn:
            cursor = await conn.execute("SELECT COUNT(*) FROM document_chunks")
            row = await cursor.fetchone()
            return int(row[0]) if row else 0


class PineconeVectorStoreWrapper:
    """Pinecone + OpenAI `text-embedding-3-large` wrapper matching the diagram."""

    backend_name = "pinecone"

    def __init__(self, settings: Settings) -> None:
        from langchain_openai import OpenAIEmbeddings
        from pinecone import Pinecone, ServerlessSpec

        self.settings = settings
        self.namespace = settings.pinecone_namespace
        self.embeddings = OpenAIEmbeddings(
            model=settings.openai_embedding_model,
            dimensions=settings.openai_embedding_dimensions,
            api_key=SecretStr(settings.openai_api_key),
        )
        pc = Pinecone(api_key=settings.pinecone_api_key)
        existing = {idx.name for idx in pc.list_indexes()}
        if settings.pinecone_index_name not in existing:
            pc.create_index(
                name=settings.pinecone_index_name,
                dimension=settings.openai_embedding_dimensions,
                metric="cosine",
                spec=ServerlessSpec(cloud="aws", region="us-east-1"),
            )
        self.index = pc.Index(settings.pinecone_index_name)

    async def upsert_chunks(self, doc_id: str, chunks: list[DocumentChunk]) -> int:
        if not chunks:
            return 0
        from pinecone import Vector

        texts = [c.text for c in chunks]
        vectors = await self.embeddings.aembed_documents(texts)
        payload = [
            Vector(
                id=f"{doc_id}::{chunk.chunk_index}",
                values=vec,
                metadata={
                    **{k: v for k, v in chunk.metadata.items()},
                    "text": chunk.text,
                },
            )
            for chunk, vec in zip(chunks, vectors, strict=True)
        ]
        for start in range(0, len(payload), 100):
            self.index.upsert(vectors=payload[start : start + 100], namespace=self.namespace)
        return len(payload)

    async def search(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        vector = await self.embeddings.aembed_query(query)
        response = self.index.query(
            vector=vector,
            top_k=top_k,
            include_metadata=True,
            namespace=self.namespace,
        )
        raw_matches = getattr(response, "matches", None)
        if raw_matches is None and isinstance(response, dict):
            raw_matches = response.get("matches", [])
        results: list[dict[str, Any]] = []
        for match in raw_matches or []:
            meta = getattr(match, "metadata", None) or (
                match.get("metadata") if isinstance(match, dict) else None
            ) or {}
            score = getattr(match, "score", None)
            if score is None and isinstance(match, dict):
                score = match.get("score", 0.0)
            results.append(
                {
                    "origin": "pinecone",
                    "source": str(meta.get("source", "runbook")),
                    "doc_id": str(meta.get("doc_id", "")),
                    "chunk_index": int(meta.get("chunk_index", 0)),
                    "content": str(meta.get("text", "")),
                    "score": round(float(score or 0.0), 3),
                }
            )
        return results

    async def delete_document(self, doc_id: str) -> None:
        self.index.delete(
            filter=cast(Any, {"doc_id": {"$eq": doc_id}}),
            namespace=self.namespace,
        )

    async def count_chunks(self) -> int:
        stats = self.index.describe_index_stats()
        namespaces = getattr(stats, "namespaces", None)
        if namespaces is None and isinstance(stats, dict):
            namespaces = stats.get("namespaces")
        ns = (namespaces or {}).get(self.namespace) or {}
        if isinstance(ns, dict):
            return int(ns.get("vector_count", 0))
        return int(getattr(ns, "vector_count", 0))


def build_vector_store(settings: Settings) -> VectorStore:
    """Create the active vector store backend based on `.env` configuration."""
    if settings.active_vector_store() == "pinecone":
        return PineconeVectorStoreWrapper(settings)
    return LocalSQLiteVectorStore(
        settings.sqlite_db_path,
        enable_dense=settings.enable_local_embeddings,
        embedding_model=settings.local_embedding_model,
    )

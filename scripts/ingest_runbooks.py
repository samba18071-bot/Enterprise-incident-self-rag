"""Batch CLI ingestion script matching the Data Ingestion Pipeline band.

Usage:
    python scripts/ingest_runbooks.py data/sample_runbooks
    python scripts/ingest_runbooks.py /path/to/runbooks --recursive
"""

import argparse
import asyncio
from pathlib import Path
from uuid import uuid4

from app.config import get_settings
from app.db.sqlite import init_db, list_documents, save_document_record
from app.ingestion.chunker import chunk_text
from app.ingestion.loader import SUPPORTED_EXTENSIONS, load_document_text
from app.ingestion.vector_store import build_vector_store


async def ingest_directory(target_dir: Path, *, recursive: bool = False) -> None:
    if not target_dir.exists() or not target_dir.is_dir():
        raise SystemExit(f"Directory not found: {target_dir}")

    settings = get_settings()
    settings.sqlite_db_path.parent.mkdir(parents=True, exist_ok=True)
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    await init_db(settings.sqlite_db_path)

    vector_store = build_vector_store(settings)
    existing_names = {d["filename"] for d in await list_documents(settings.sqlite_db_path)}

    pattern = "**/*" if recursive else "*"
    files = sorted(
        p for p in target_dir.glob(pattern)
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if not files:
        print(f"No supported documents ({', '.join(sorted(SUPPORTED_EXTENSIONS))}) found in {target_dir}")
        return

    print(f"Using vector store: {vector_store.backend_name}")
    ingested = 0
    skipped = 0
    for path in files:
        if path.name in existing_names:
            print(f"  [skip] {path.name} (already indexed)")
            skipped += 1
            continue

        text = load_document_text(path)
        if not text:
            print(f"  [skip] {path.name} (empty text)")
            skipped += 1
            continue

        doc_id = str(uuid4())
        chunks = chunk_text(
            text,
            doc_id=doc_id,
            source_name=path.name,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        stored_path = settings.upload_dir / f"{doc_id}_{path.name}"
        stored_path.write_bytes(path.read_bytes())

        count = await vector_store.upsert_chunks(doc_id, chunks)
        await save_document_record(
            settings.sqlite_db_path,
            doc_id=doc_id,
            filename=path.name,
            file_type=path.suffix.lstrip(".").lower(),
            char_count=len(text),
            chunk_count=count,
            storage_path=str(stored_path),
            vector_backend=vector_store.backend_name,
            indexed_in_pinecone=vector_store.backend_name == "pinecone",
        )
        print(f"  [ok]   {path.name} -> {count} chunks")
        ingested += 1

    print(f"Done. Ingested: {ingested}, skipped: {skipped}.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch ingest runbooks into the active vector KB.")
    parser.add_argument("directory", type=Path, help="Folder containing PDF, TXT, MD, or DOCX files")
    parser.add_argument("--recursive", action="store_true", help="Scan subdirectories recursively")
    args = parser.parse_args()
    asyncio.run(ingest_directory(args.directory, recursive=args.recursive))


if __name__ == "__main__":
    main()

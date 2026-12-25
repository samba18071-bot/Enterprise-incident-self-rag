"""Text Chunking: splits runbooks into overlapping windows for embedding & retrieval.

Why overlap matters:
    Without overlap, a troubleshooting command or root-cause explanation split across
    two chunk boundaries loses context. A 200-char overlap keeps neighboring context intact.
"""

from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter


@dataclass(frozen=True)
class DocumentChunk:
    """One chunk ready to be embedded and stored in Pinecone with metadata."""

    chunk_index: int
    text: str
    metadata: dict[str, str | int]


def chunk_text(
    text: str,
    *,
    doc_id: str,
    source_name: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[DocumentChunk]:
    """Split raw document text into paragraph-aware overlapping chunks.

    Default parameters (1000 chars, 200 overlap) match the architecture diagram.
    """
    cleaned = text.strip()
    if not cleaned:
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    pieces = splitter.split_text(cleaned)

    return [
        DocumentChunk(
            chunk_index=idx,
            text=piece,
            metadata={
                "doc_id": doc_id,
                "source": source_name,
                "chunk_index": idx,
                "char_length": len(piece),
            },
        )
        for idx, piece in enumerate(pieces)
    ]

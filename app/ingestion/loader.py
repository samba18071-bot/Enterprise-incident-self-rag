"""Document Loader: extracts clean text from PDF, TXT, MD, and DOCX runbooks."""

from pathlib import Path

from docx import Document as DocxDocument
from pypdf import PdfReader

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".txt", ".md", ".docx"})


class UnsupportedDocumentError(ValueError):
    """Raised when an uploaded file uses an unsupported extension."""


def load_document_text(file_path: Path) -> str:
    """Read a supported runbook/SOP file and return extracted plain text.

    Args:
        file_path: Path to a `.pdf`, `.txt`, `.md`, or `.docx` file.

    Returns:
        Normalized text string ready for chunking.

    Raises:
        UnsupportedDocumentError: If the file extension is not supported.
        FileNotFoundError: If `file_path` does not exist.
    """
    if not file_path.exists():
        raise FileNotFoundError(f"Document not found: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise UnsupportedDocumentError(f"Unsupported file type '{suffix}'. Allowed: {allowed}")

    if suffix in {".txt", ".md"}:
        return file_path.read_text(encoding="utf-8", errors="replace").strip()

    if suffix == ".pdf":
        reader = PdfReader(str(file_path))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n\n".join(text.strip() for text in pages if text.strip())

    # .docx
    document = DocxDocument(str(file_path))
    paragraphs = [p.text.strip() for p in document.paragraphs if p.text.strip()]
    return "\n\n".join(paragraphs)

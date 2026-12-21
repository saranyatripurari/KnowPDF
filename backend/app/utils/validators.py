"""Input validation helpers for PDF uploads and identifiers."""

from pathlib import Path
import re
from typing import Tuple

PDF_MAGIC_BYTES = b"%PDF-"
ALLOWED_CONTENT_TYPES = {
    "application/pdf",
    "application/x-pdf",
    "application/octet-stream",
    "binary/octet-stream",
    "application/download",
    "application/force-download",
    "image/pdf",
    "",
}
DOCUMENT_ID_PATTERN = re.compile(r"^[a-fA-F0-9\-]{8,64}$")


def sanitize_filename(filename: str) -> str:
    """Keep only the base filename and strip unsafe control characters."""
    normalized = (filename or "document.pdf").replace("\\", "/")
    raw_name = Path(normalized).name
    cleaned = re.sub(r"[\x00-\x1f\x7f]+", "", raw_name).strip()
    return cleaned or "document.pdf"


def validate_pdf_metadata(filename: str, content_type: str) -> Tuple[bool, str]:
    """Validate that the uploaded file looks like a PDF based on name and MIME type."""
    safe_name = sanitize_filename(filename)
    if not safe_name.lower().endswith(".pdf"):
        return False, f"'{safe_name}' is not a PDF file. Only .pdf files are supported."

    normalized_type = (content_type or "").split(";")[0].strip().lower()
    if normalized_type not in ALLOWED_CONTENT_TYPES:
        return (
            False,
            f"'{safe_name}' has unsupported content type '{normalized_type}'. Expected application/pdf.",
        )

    return True, ""


def validate_pdf_signature(header_bytes: bytes, filename: str) -> Tuple[bool, str]:
    """Check the PDF magic header within the first 1024 bytes (per ISO 32000)."""
    if PDF_MAGIC_BYTES not in header_bytes[:1024]:
        return (
            False,
            f"'{filename}' does not appear to be a valid PDF document (missing %PDF- header).",
        )
    return True, ""


def is_valid_document_id(document_id: str) -> bool:
    """Validate UUID-style document identifiers."""
    return bool(document_id and DOCUMENT_ID_PATTERN.match(document_id.strip()))

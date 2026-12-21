"""Memory-efficient PDF text extraction with automatic OCR fallback for scanned pages."""

from dataclasses import dataclass, field
import logging
import re
from pathlib import Path
from typing import Callable, Iterator, List, Optional

import pymupdf  # PyMuPDF

from app.services.ocr_service import get_ocr_service

ProgressCallback = Callable[[int, int, int, bool], None]

logger = logging.getLogger(__name__)

# Matches soft hyphens and control chars (excluding newline & tab).
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u00ad]+")
# Fixes words broken across lines by hyphens, e.g., "infor-\nmation" -> "information".
_HYPHEN_WRAP_RE = re.compile(r"(\w)-\s*\n\s*(\w)")
# Collapses excessive blank lines while keeping paragraph breaks.
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
# Collapses repeated spaces/tabs inside a line.
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")


@dataclass
class ExtractedPage:
    """Cleaned text extracted from a single PDF page."""

    page_number: int  # 1-indexed original PDF page number
    text: str
    used_ocr: bool = False


@dataclass
class PDFExtractionSummary:
    """Aggregated metadata reported after processing a PDF file."""

    page_count: int = 0
    pages_with_text: int = 0
    pages_without_text: List[int] = field(default_factory=list)
    pages_ocr_processed: List[int] = field(default_factory=list)
    ocr_required: bool = False
    is_encrypted: bool = False


def clean_text(raw_text: str) -> str:
    """Normalize extracted PDF text while preserving meaningful paragraph structure."""
    if not raw_text:
        return ""

    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL_CHARS_RE.sub("", text)
    text = _HYPHEN_WRAP_RE.sub(r"\1\2", text)

    # Normalize whitespace per line without destroying paragraph boundaries.
    lines = [_MULTI_SPACE_RE.sub(" ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)
    text = _MULTI_NEWLINE_RE.sub("\n\n", text)
    return text.strip()


class PDFProcessor:
    """Extracts text page-by-page from text-based and scanned PDFs.

    Uses PyMuPDF first for embedded text, and automatically falls back to local
    RapidOCR (ONNX Runtime) for pages that have little or no extractable text.
    """

    def __init__(
        self,
        ocr_enabled: bool = True,
        ocr_dpi: int = 150,
        ocr_max_pages: int = 500,
        ocr_min_text_chars: int = 20,
        ocr_hybrid_text_chars: int = 120,
        ocr_engine: str = "auto",
        ocr_batch_size: int = 8,
    ) -> None:
        self.ocr_enabled = ocr_enabled
        self.ocr_dpi = ocr_dpi
        self.ocr_max_pages = ocr_max_pages
        self.ocr_min_text_chars = ocr_min_text_chars
        self.ocr_hybrid_text_chars = ocr_hybrid_text_chars
        self.ocr_engine = ocr_engine
        self.ocr_batch_size = max(1, ocr_batch_size)

    @staticmethod
    def _open_document(file_path: Path, summary: PDFExtractionSummary) -> pymupdf.Document:
        """Open a PDF document and unlock owner/permission-restricted PDFs with empty password."""
        doc = pymupdf.open(str(file_path))
        if doc.is_encrypted:
            # Many PDFs are only permission-locked (no user password) and open with "".
            if doc.authenticate("") == 0:
                doc.close()
                summary.is_encrypted = True
                raise ValueError(
                    "This PDF is password-protected or encrypted and cannot be processed."
                )
        return doc

    def _page_needs_ocr(self, page: pymupdf.Page, cleaned_text: str) -> bool:
        """Decide whether a page needs OCR (image-only or hybrid slide with sparse text)."""
        if len(cleaned_text) < self.ocr_min_text_chars:
            return True
        if len(cleaned_text) < self.ocr_hybrid_text_chars:
            try:
                if page.get_images(full=False):
                    return True
            except Exception:
                return False
        return False

    def inspect_ocr_requirements(self, file_path: Path) -> tuple[int, int]:
        """Fast pre-scan returning (page_count, pages_needing_ocr) without running OCR."""
        summary = PDFExtractionSummary()
        with self._open_document(file_path, summary) as doc:
            page_count = doc.page_count
            if page_count == 0:
                raise ValueError("This PDF contains zero pages.")
            ocr_needed = 0
            for index in range(page_count):
                try:
                    page = doc.load_page(index)
                    cleaned = clean_text(page.get_text("text") or "")
                    if self._page_needs_ocr(page, cleaned):
                        ocr_needed += 1
                except Exception:
                    ocr_needed += 1
            return page_count, ocr_needed

    def iter_pages(
        self,
        file_path: Path,
        summary: PDFExtractionSummary,
        progress_callback: Optional[ProgressCallback] = None,
    ) -> Iterator[ExtractedPage]:
        """Yield cleaned pages one by one to keep memory usage low for large PDFs.

        Updates `summary` in place as pages are visited.
        """
        ocr_service = (
            get_ocr_service(dpi=self.ocr_dpi, engine=self.ocr_engine)
            if self.ocr_enabled
            else None
        )

        with self._open_document(file_path, summary) as doc:
            summary.page_count = doc.page_count
            if summary.page_count == 0:
                raise ValueError("This PDF contains zero pages.")

            # Queue pages that need OCR into batches so Windows native OCR runs ~8-10x faster.
            ocr_batch: List[tuple[int, pymupdf.Page, str]] = []
            ocr_scheduled = 0

            def flush_ocr_batch() -> Iterator[ExtractedPage]:
                nonlocal ocr_batch
                if not ocr_batch or ocr_service is None:
                    return
                batch_pages = [entry[1] for entry in ocr_batch]
                try:
                    ocr_results = ocr_service.extract_text_from_pages(batch_pages)
                except Exception as exc:
                    logger.warning(
                        "Batch OCR failed on '%s' (%d page(s)): %s",
                        file_path.name,
                        len(batch_pages),
                        exc,
                    )
                    ocr_results = [""] * len(batch_pages)

                for (p_num, _page, fallback_cleaned), ocr_raw in zip(ocr_batch, ocr_results):
                    ocr_cleaned = clean_text(ocr_raw)
                    if len(ocr_cleaned) > len(fallback_cleaned):
                        final_text = ocr_cleaned
                        used_ocr = True
                        summary.pages_ocr_processed.append(p_num)
                    else:
                        final_text = fallback_cleaned
                        used_ocr = False

                    if final_text:
                        summary.pages_with_text += 1
                        yield ExtractedPage(
                            page_number=p_num, text=final_text, used_ocr=used_ocr
                        )
                    else:
                        summary.pages_without_text.append(p_num)

                    if progress_callback is not None:
                        try:
                            progress_callback(
                                p_num,
                                summary.page_count,
                                len(summary.pages_ocr_processed),
                                used_ocr,
                            )
                        except Exception:
                            pass

                logger.info(
                    "OCR progress for '%s': page %d/%d (%d OCR page(s) extracted).",
                    file_path.name,
                    ocr_batch[-1][0],
                    summary.page_count,
                    len(summary.pages_ocr_processed),
                )
                ocr_batch = []

            for index in range(doc.page_count):
                page_number = index + 1  # Preserve original 1-indexed page number.
                cleaned = ""
                page = None

                try:
                    page = doc.load_page(index)
                    raw_text = page.get_text("text") or ""
                    cleaned = clean_text(raw_text)
                except Exception as exc:
                    logger.warning(
                        "Embedded text extraction failed on '%s' page %d: %s",
                        file_path.name,
                        page_number,
                        exc,
                    )

                should_ocr = (
                    page is not None
                    and self._page_needs_ocr(page, cleaned)
                    and ocr_service is not None
                    and ocr_scheduled < self.ocr_max_pages
                )
                if should_ocr:
                    ocr_batch.append((page_number, page, cleaned))
                    ocr_scheduled += 1
                    if len(ocr_batch) >= self.ocr_batch_size:
                        yield from flush_ocr_batch()
                    continue

                # Flush any pending OCR pages first to preserve strict page order.
                if ocr_batch:
                    yield from flush_ocr_batch()

                if progress_callback is not None:
                    try:
                        progress_callback(
                            page_number,
                            summary.page_count,
                            len(summary.pages_ocr_processed),
                            False,
                        )
                    except Exception:
                        pass

                if cleaned:
                    summary.pages_with_text += 1
                    yield ExtractedPage(
                        page_number=page_number, text=cleaned, used_ocr=False
                    )
                else:
                    summary.pages_without_text.append(page_number)

            # Flush any remaining OCR pages at the end of the document.
            if ocr_batch:
                yield from flush_ocr_batch()

        summary.ocr_required = summary.pages_with_text == 0
        if summary.ocr_required:
            logger.warning(
                "PDF '%s' (%d pages) contains no extractable text even after OCR check.",
                file_path.name,
                summary.page_count,
            )
        elif summary.pages_ocr_processed:
            logger.info(
                "PDF '%s': extracted %d/%d pages (%d via OCR).",
                file_path.name,
                summary.pages_with_text,
                summary.page_count,
                len(summary.pages_ocr_processed),
            )
        elif summary.pages_without_text:
            logger.info(
                "PDF '%s': %d/%d pages contain text (%d page(s) without text).",
                file_path.name,
                summary.pages_with_text,
                summary.page_count,
                len(summary.pages_without_text),
            )

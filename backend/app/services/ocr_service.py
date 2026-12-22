"""Low-memory, page-at-a-time OCR using the Tesseract application."""

import logging
import shutil
import tempfile
from pathlib import Path
from typing import List, Sequence

import pymupdf
import pytesseract

logger = logging.getLogger(__name__)


def _compute_render_matrix(page: pymupdf.Page, dpi: int, max_side_px: int) -> pymupdf.Matrix:
    """Compute a PyMuPDF scale matrix bounded by `max_side_px`."""
    base_scale = dpi / 72.0
    rect = page.rect
    max_dim = max(float(rect.width or 1.0), float(rect.height or 1.0))
    scale = (max_side_px / max_dim) if (max_dim * base_scale > max_side_px) else base_scale
    return pymupdf.Matrix(scale, scale)


class OCRService:
    """Run Tesseract in a short-lived subprocess for each rendered PDF page."""

    PAGE_TIMEOUT_SECONDS = 30
    RETRY_TIMEOUT_SECONDS = 20

    def __init__(self, dpi: int = 120, max_side_px: int = 1400) -> None:
        self.dpi = dpi
        self.max_side_px = max_side_px

    @property
    def is_available(self) -> bool:
        return shutil.which("tesseract") is not None

    def extract_text_from_pages(self, pages: Sequence[pymupdf.Page]) -> List[str]:
        """OCR the supplied pages sequentially, retaining at most one page image in memory."""
        if not pages:
            return []

        if not self.is_available:
            raise RuntimeError(
                "Tesseract is not installed or is not on PATH. "
                "Install the tesseract-ocr system package to process scanned pages."
            )

        texts: List[str] = []
        for page in pages:
            try:
                text = self._recognize_page(
                    page,
                    dpi=self.dpi,
                    max_side_px=self.max_side_px,
                    page_segmentation_mode=6,
                    timeout=self.PAGE_TIMEOUT_SECONDS,
                )
            except RuntimeError as exc:
                if "timeout" not in str(exc).casefold():
                    raise
                logger.warning(
                    "Tesseract timed out on page %d at %d DPI; retrying at lower resolution.",
                    page.number + 1,
                    self.dpi,
                )
                try:
                    text = self._recognize_page(
                        page,
                        dpi=min(self.dpi, 100),
                        max_side_px=1000,
                        page_segmentation_mode=6,
                        timeout=self.RETRY_TIMEOUT_SECONDS,
                    )
                except RuntimeError as retry_exc:
                    if "timeout" not in str(retry_exc).casefold():
                        raise
                    logger.error(
                        "Tesseract timed out twice on page %d; leaving it unreadable and "
                        "continuing with the remaining PDF pages.",
                        page.number + 1,
                    )
                    text = ""
            texts.append(text)

        logger.debug("Tesseract extracted text from %d page(s).", len(texts))
        return texts

    @staticmethod
    def _recognize_page(
        page: pymupdf.Page,
        dpi: int,
        max_side_px: int,
        page_segmentation_mode: int,
        timeout: int,
    ) -> str:
        pixmap = page.get_pixmap(
            matrix=_compute_render_matrix(page, dpi=dpi, max_side_px=max_side_px),
            colorspace=pymupdf.csGRAY,
            alpha=False,
        )
        with tempfile.TemporaryDirectory(prefix="rag_tesseract_") as temp_dir:
            image_path = Path(temp_dir) / "page.png"
            pixmap.save(str(image_path))
            del pixmap
            return pytesseract.image_to_string(
                str(image_path),
                config=f"--psm {page_segmentation_mode}",
                timeout=timeout,
            )

    def extract_text_from_page(self, page: pymupdf.Page) -> str:
        """Extract OCR text from one PyMuPDF page."""
        return self.extract_text_from_pages([page])[0]


_ocr_service: OCRService | None = None


def get_ocr_service(dpi: int = 120) -> OCRService:
    """Return the singleton Tesseract OCR service."""
    global _ocr_service
    if _ocr_service is None:
        _ocr_service = OCRService(dpi=dpi)
    return _ocr_service

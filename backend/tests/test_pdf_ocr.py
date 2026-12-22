"""Verify embedded text is preferred and Tesseract processes one page image at a time."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pymupdf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.ocr_service import OCRService
from app.services.pdf_processor import PDFExtractionSummary, PDFProcessor


class FakeOCRService:
    def __init__(self):
        self.processed_pages = []

    def extract_text_from_pages(self, pages):
        self.processed_pages.extend(page.number for page in pages)
        return ["Recognized scanned text" for _ in pages]


class PDFOCRTests(unittest.TestCase):
    def test_only_pages_without_embedded_text_are_sent_to_ocr(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            pdf_path = Path(temp_dir) / "mixed.pdf"
            document = pymupdf.open()
            page = document.new_page()
            page.insert_text((72, 72), "Embedded page text")
            sparse_page = document.new_page()
            sparse_page.insert_text((72, 72), "A")
            document.new_page()
            document.save(pdf_path)
            document.close()

            ocr = FakeOCRService()
            processor = PDFProcessor(ocr_enabled=True, ocr_batch_size=1)
            summary = PDFExtractionSummary()
            with patch(
                "app.services.pdf_processor.get_ocr_service", return_value=ocr
            ):
                pages = list(processor.iter_pages(pdf_path, summary))

            self.assertEqual(ocr.processed_pages, [2])
            self.assertEqual([page.page_number for page in pages], [1, 2, 3])
            self.assertEqual(pages[0].text, "Embedded page text")
            self.assertEqual(pages[1].text, "A")
            self.assertEqual(pages[2].text, "Recognized scanned text")
            self.assertEqual(summary.pages_ocr_processed, [3])
            self.assertEqual(processor.inspect_ocr_requirements(pdf_path), (3, 1))

    def test_tesseract_receives_temporary_grayscale_files_sequentially(self):
        document = pymupdf.open()
        page = document.new_page()
        tesseract = OCRService(dpi=150)
        seen_paths = []

        def recognize(path, **_kwargs):
            image_path = Path(path)
            self.assertTrue(image_path.exists())
            seen_paths.append(image_path)
            return "page text"

        with (
            patch("app.services.ocr_service.shutil.which", return_value="tesseract"),
            patch(
                "app.services.ocr_service.pytesseract.image_to_string",
                side_effect=recognize,
            ) as image_to_string,
        ):
            self.assertEqual(tesseract.extract_text_from_pages([page, page]), [
                "page text",
                "page text",
            ])

        self.assertEqual(image_to_string.call_count, 2)
        self.assertEqual(len(seen_paths), 2)
        self.assertTrue(all(not path.exists() for path in seen_paths))
        document.close()

    def test_timeout_retries_at_lower_resolution_then_continues(self):
        document = pymupdf.open()
        page = document.new_page()
        tesseract = OCRService(dpi=150)
        calls = []

        def recognize(path, config, timeout):
            calls.append((Path(path), config, timeout))
            if len(calls) == 1:
                raise RuntimeError("Tesseract process timeout")
            return "retried text" if len(calls) == 2 else "next page text"

        with (
            patch("app.services.ocr_service.shutil.which", return_value="tesseract"),
            patch(
                "app.services.ocr_service.pytesseract.image_to_string",
                side_effect=recognize,
            ),
        ):
            result = tesseract.extract_text_from_pages([page, page])

        self.assertEqual(result, ["retried text", "next page text"])
        self.assertEqual(calls[0][1:], ("--psm 3", 30))
        self.assertEqual(calls[1][1:], ("--psm 6", 20))
        self.assertTrue(all(not path.exists() for path, _, _ in calls))
        document.close()

    def test_second_timeout_skips_only_that_page(self):
        document = pymupdf.open()
        page = document.new_page()
        tesseract = OCRService()

        with (
            patch("app.services.ocr_service.shutil.which", return_value="tesseract"),
            patch(
                "app.services.ocr_service.pytesseract.image_to_string",
                side_effect=[
                    RuntimeError("Tesseract process timeout"),
                    RuntimeError("Tesseract process timeout"),
                    "next page text",
                ],
            ),
            self.assertLogs("app.services.ocr_service", level="ERROR"),
        ):
            result = tesseract.extract_text_from_pages([page, page])

        self.assertEqual(result, ["", "next page text"])
        document.close()

    def test_missing_tesseract_is_reported(self):
        document = pymupdf.open()
        page = document.new_page()
        with (
            patch("app.services.ocr_service.shutil.which", return_value=None),
            self.assertRaisesRegex(RuntimeError, "Tesseract is not installed"),
        ):
            OCRService().extract_text_from_pages([page])
        document.close()


if __name__ == "__main__":
    unittest.main()

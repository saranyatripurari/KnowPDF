"""Verify memory-saving defaults and bounded model/ingestion concurrency."""

import io
import sys
import threading
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from fastapi import UploadFile
from starlette.datastructures import Headers

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import Settings
from app.models.schemas import DocumentInfo
from app.routes import documents
from app.services.embedding_service import EmbeddingService


class FakeEmbeddingModel:
    def __init__(self):
        self.active_calls = 0
        self.max_active_calls = 0
        self.lock = threading.Lock()

    def embed(self, texts, **_kwargs):
        for _text in texts:
            with self.lock:
                self.active_calls += 1
                self.max_active_calls = max(self.max_active_calls, self.active_calls)
            time.sleep(0.02)
            with self.lock:
                self.active_calls -= 1
            yield np.asarray([3.0, 4.0])


class MemoryLimitTests(unittest.TestCase):
    def test_low_memory_defaults_enable_selective_ocr_and_small_batches(self):
        settings = Settings(_env_file=None)

        self.assertTrue(settings.ocr_enabled)
        self.assertEqual(settings.ocr_batch_size, 1)
        self.assertEqual(settings.ocr_dpi, 120)
        self.assertEqual(settings.embedding_batch_size, 8)

    def test_embedding_inference_is_serialized(self):
        service = EmbeddingService(
            SimpleNamespace(
                embedding_model="test-model",
                embedding_dimensions=2,
                embedding_batch_size=8,
            )
        )
        model = FakeEmbeddingModel()
        service._model = model

        requests = [
            threading.Thread(target=service.embed_query, args=(f"query {index}",))
            for index in range(4)
        ]
        for request in requests:
            request.start()
        for request in requests:
            request.join()

        self.assertEqual(model.max_active_calls, 1)
        vector = service.embed_query("normalize this")
        self.assertAlmostEqual(sum(value * value for value in vector), 1.0)

    def test_embedding_dimension_mismatch_is_reported(self):
        service = EmbeddingService(
            SimpleNamespace(
                embedding_model="test-model",
                embedding_dimensions=3,
                embedding_batch_size=8,
            )
        )
        service._model = FakeEmbeddingModel()

        with self.assertRaisesRegex(ValueError, "expected 3"):
            service.embed_query("query")

    def test_upload_is_rejected_while_another_ingestion_holds_slot(self):
        upload = UploadFile(
            filename="sample.pdf",
            file=io.BytesIO(b"%PDF-1.4\n"),
            headers=Headers({"content-type": "application/pdf"}),
        )
        settings = SimpleNamespace(
            ocr_enabled=False,
            max_files_per_upload=1,
            max_file_size_bytes=1024,
            max_file_size_mb=1,
        )
        rag = SimpleNamespace(ingest_pdf=lambda **_kwargs: self.fail("ingestion ran"))

        self.assertTrue(documents._INGESTION_SLOT.acquire(blocking=False))
        try:
            with (
                patch.object(documents, "get_settings", return_value=settings),
                patch.object(documents, "_ensure_db_connected"),
                patch.object(documents, "get_rag_service", return_value=rag),
            ):
                response = documents.upload_documents(
                    files=[upload], user={"id": "user-a"}
                )
        finally:
            documents._INGESTION_SLOT.release()

        self.assertEqual(response.failed, 1)
        self.assertIn("currently being processed", response.results[0].error)

    def test_upload_releases_slot_after_ingestion(self):
        upload = UploadFile(
            filename="sample.pdf",
            file=io.BytesIO(b"%PDF-1.4\n"),
            headers=Headers({"content-type": "application/pdf"}),
        )
        settings = SimpleNamespace(
            ocr_enabled=False,
            max_files_per_upload=1,
            max_file_size_bytes=1024,
            max_file_size_mb=1,
        )
        document = DocumentInfo(
            document_id="doc-a",
            filename="sample.pdf",
            file_size_bytes=9,
            page_count=1,
            pages_with_text=1,
            pages_without_text=[],
            chunk_count=1,
            status="completed",
            ocr_required=False,
            message="Indexed.",
            uploaded_at=datetime.now(timezone.utc),
        )
        rag = SimpleNamespace(ingest_pdf=Mock(return_value=document))

        with (
            patch.object(documents, "get_settings", return_value=settings),
            patch.object(documents, "_ensure_db_connected"),
            patch.object(documents, "get_rag_service", return_value=rag),
        ):
            response = documents.upload_documents(files=[upload], user={"id": "user-a"})

        self.assertEqual(response.uploaded, 1)
        self.assertTrue(documents._INGESTION_SLOT.acquire(blocking=False))
        documents._INGESTION_SLOT.release()


if __name__ == "__main__":
    unittest.main()

"""Document upload, listing, inspection, and deletion endpoints."""

import logging
import os
from pathlib import Path
import tempfile
import threading
from typing import List

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from pymongo.errors import PyMongoError

from app.config import get_settings
from app.database import get_db_manager, is_tls_alert_error, is_transient_mongo_error
from app.models.schemas import (
    DeleteDocumentResponse,
    DocumentInfo,
    DocumentListResponse,
    DocumentUploadItemResult,
    DocumentUploadResponse,
)
from app.services.rag_service import get_rag_service
from app.routes.auth import require_authenticated_user
from app.utils.validators import (
    is_valid_document_id,
    sanitize_filename,
    validate_pdf_metadata,
    validate_pdf_signature,
)

logger = logging.getLogger(__name__)
router = APIRouter(
    prefix="/api/documents",
    tags=["Documents"],
)

READ_CHUNK_BYTES = 1024 * 1024  # 1 MiB streaming buffer
_INGESTION_SLOT = threading.BoundedSemaphore(1)


def _ensure_db_connected() -> None:
    db = get_db_manager()
    if not db.is_connected:
        ok, error = db.ping()
        if not ok:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=error or "MongoDB Atlas is currently unavailable.",
            )


def _handle_mongo_error(exc: Exception) -> HTTPException:
    db = get_db_manager()
    detail = db.mark_connection_error(exc)
    code = (
        status.HTTP_503_SERVICE_UNAVAILABLE
        if (is_transient_mongo_error(exc) or is_tls_alert_error(exc))
        else status.HTTP_500_INTERNAL_SERVER_ERROR
    )
    return HTTPException(status_code=code, detail=detail)


@router.post(
    "",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload and index one or multiple PDF documents",
)
def upload_documents(
    files: List[UploadFile] = File(..., description="One or more PDF files to index"),
    user: dict = Depends(require_authenticated_user),
) -> DocumentUploadResponse:
    """Validate, extract text, chunk, embed, and store uploaded PDF documents in MongoDB."""
    settings = get_settings()
    _ensure_db_connected()

    if not files:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Please provide at least one PDF file.",
        )

    if len(files) > settings.max_files_per_upload:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"You can upload at most {settings.max_files_per_upload} files at once.",
        )

    rag = get_rag_service()
    results: List[DocumentUploadItemResult] = []
    uploaded_count = 0
    failed_count = 0
    ocr_required_count = 0

    for upload in files:
        safe_name = sanitize_filename(upload.filename or "document.pdf")
        temp_path = None
        owns_ingestion_slot = False

        try:
            valid_meta, meta_error = validate_pdf_metadata(
                safe_name, upload.content_type or ""
            )
            if not valid_meta:
                failed_count += 1
                results.append(
                    DocumentUploadItemResult(
                        filename=safe_name, success=False, error=meta_error
                    )
                )
                continue

            # Stream upload to a temporary file to avoid buffering large PDFs in memory.
            fd, temp_name = tempfile.mkstemp(suffix=".pdf", prefix="rag_upload_")
            temp_path = Path(temp_name)
            total_bytes = 0
            first_chunk = True

            with os.fdopen(fd, "wb") as tmp_file:
                while True:
                    chunk = upload.file.read(READ_CHUNK_BYTES)
                    if not chunk:
                        break
                    if first_chunk:
                        valid_sig, sig_error = validate_pdf_signature(chunk, safe_name)
                        if not valid_sig:
                            raise ValueError(sig_error)
                        first_chunk = False

                    total_bytes += len(chunk)
                    if total_bytes > settings.max_file_size_bytes:
                        raise ValueError(
                            f"'{safe_name}' exceeds the maximum allowed size of "
                            f"{settings.max_file_size_mb} MB."
                        )
                    tmp_file.write(chunk)

            if total_bytes == 0:
                raise ValueError(f"'{safe_name}' is empty.")

            # PyTorch embeddings and OCR inference can exceed small service memory
            # limits when multiple PDFs are processed at once.
            if not _INGESTION_SLOT.acquire(blocking=False):
                failed_count += 1
                results.append(
                    DocumentUploadItemResult(
                        filename=safe_name,
                        success=False,
                        error="Another document is currently being processed. Please try again shortly.",
                    )
                )
                continue
            owns_ingestion_slot = True

            # Pre-scan to see if this is a large scanned PDF that should run OCR in the background.
            should_background = False
            prescan_pages = 0
            prescan_ocr_pages = 0
            if settings.ocr_enabled:
                try:
                    prescan_pages, prescan_ocr_pages = (
                        rag.pdf_processor.inspect_ocr_requirements(temp_path)
                    )
                    should_background = (
                        prescan_ocr_pages > settings.ocr_background_threshold_pages
                    )
                except ValueError:
                    # Let normal ingestion handle/report encrypted or zero-page errors.
                    should_background = False
                except Exception as exc:
                    logger.warning(
                        "Pre-scan failed for '%s', falling back to inline processing: %s",
                        safe_name,
                        exc,
                    )

            if should_background:
                doc_info = rag.create_processing_record(
                    owner_id=user["id"],
                    filename=safe_name,
                    file_size_bytes=total_bytes,
                    page_count=prescan_pages,
                    message=(
                        f"Detected {prescan_ocr_pages} scanned/image page(s) out of "
                        f"{prescan_pages}. Running automatic OCR in the background..."
                    ),
                )
                bg_temp_path = temp_path
                bg_doc_id = doc_info.document_id
                def _run_background_ingest(
                    bg_temp_path: Path = bg_temp_path,
                    bg_doc_id: str = bg_doc_id,
                    filename: str = safe_name,
                    uploaded_bytes: int = total_bytes,
                    owner_id: str = user["id"],
                ) -> None:
                    try:
                        rag.ingest_pdf(
                            owner_id=owner_id,
                            file_path=bg_temp_path,
                            filename=filename,
                            file_size_bytes=uploaded_bytes,
                            existing_document_id=bg_doc_id,
                        )
                    except Exception as bg_exc:
                        logger.exception(
                            "Background ingestion failed for '%s': %s", filename, bg_exc
                        )
                    finally:
                        if bg_temp_path is not None and bg_temp_path.exists():
                            try:
                                bg_temp_path.unlink()
                            except OSError:
                                logger.warning("Could not remove temp file %s", bg_temp_path)
                        _INGESTION_SLOT.release()

                worker = threading.Thread(
                    target=_run_background_ingest,
                    name=f"ocr-ingest-{bg_doc_id[:8]}",
                    daemon=True,
                )
                try:
                    worker.start()
                except Exception:
                    raise
                # The worker now owns the temporary file and ingestion slot.
                temp_path = None
                owns_ingestion_slot = False

                uploaded_count += 1
                results.append(
                    DocumentUploadItemResult(
                        filename=safe_name, success=True, document=doc_info
                    )
                )
                continue

            doc_info = rag.ingest_pdf(
                owner_id=user["id"],
                file_path=temp_path,
                filename=safe_name,
                file_size_bytes=total_bytes,
            )

            if doc_info.status == "completed":
                uploaded_count += 1
                results.append(
                    DocumentUploadItemResult(
                        filename=safe_name, success=True, document=doc_info
                    )
                )
            elif doc_info.status == "ocr_required":
                ocr_required_count += 1
                results.append(
                    DocumentUploadItemResult(
                        filename=safe_name,
                        success=False,
                        document=doc_info,
                        error=doc_info.message,
                    )
                )
            else:
                failed_count += 1
                results.append(
                    DocumentUploadItemResult(
                        filename=safe_name,
                        success=False,
                        document=doc_info,
                        error=doc_info.error_message or doc_info.message,
                    )
                )

        except ValueError as exc:
            failed_count += 1
            results.append(
                DocumentUploadItemResult(
                    filename=safe_name, success=False, error=str(exc)
                )
            )
        except Exception as exc:
            failed_count += 1
            logger.exception("Unexpected error handling upload '%s': %s", safe_name, exc)
            results.append(
                DocumentUploadItemResult(
                    filename=safe_name,
                    success=False,
                    error=f"Failed to process '{safe_name}': {exc}",
                )
            )
        finally:
            try:
                upload.file.close()
            except Exception:
                pass
            if temp_path is not None and temp_path.exists():
                try:
                    temp_path.unlink()
                except OSError:
                    logger.warning("Could not remove temp file %s", temp_path)
            if owns_ingestion_slot:
                _INGESTION_SLOT.release()

    return DocumentUploadResponse(
        uploaded=uploaded_count,
        failed=failed_count,
        ocr_required=ocr_required_count,
        results=results,
    )


@router.get(
    "",
    response_model=DocumentListResponse,
    summary="List all uploaded documents",
)
def list_documents(
    user: dict = Depends(require_authenticated_user),
) -> DocumentListResponse:
    """Return metadata for every uploaded document sorted newest first."""
    _ensure_db_connected()
    rag = get_rag_service()
    try:
        documents = rag.list_documents(user["id"])
    except PyMongoError as exc:
        raise _handle_mongo_error(exc) from exc
    return DocumentListResponse(documents=documents, total=len(documents))


@router.get(
    "/{document_id}",
    response_model=DocumentInfo,
    summary="Get metadata for a single document",
)
def get_document(
    document_id: str,
    user: dict = Depends(require_authenticated_user),
) -> DocumentInfo:
    """Return metadata and processing status for the requested document ID."""
    if not is_valid_document_id(document_id):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid document_id format.",
        )

    _ensure_db_connected()
    try:
        doc = get_rag_service().get_document(document_id, user["id"])
    except PyMongoError as exc:
        raise _handle_mongo_error(exc) from exc
    if not doc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{document_id}' was not found.",
        )
    return doc


@router.delete(
    "/{document_id}",
    response_model=DeleteDocumentResponse,
    summary="Delete a document and all of its stored chunks",
)
def delete_document(
    document_id: str,
    user: dict = Depends(require_authenticated_user),
) -> DeleteDocumentResponse:
    """Permanently delete a PDF document's metadata and all associated vector chunks."""
    if not is_valid_document_id(document_id):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid document_id format.",
        )

    _ensure_db_connected()
    try:
        deleted = get_rag_service().delete_document(document_id, user["id"])
    except PyMongoError as exc:
        raise _handle_mongo_error(exc) from exc
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{document_id}' was not found.",
        )

    return DeleteDocumentResponse(
        document_id=deleted["document_id"],
        filename=deleted["filename"],
        deleted_document=deleted["deleted_document"],
        deleted_chunks=deleted["deleted_chunks"],
        message=(
            f"Deleted '{deleted['filename']}' and {deleted['deleted_chunks']} associated chunk(s)."
        ),
    )

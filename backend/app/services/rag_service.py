"""End-to-end RAG orchestration: ingestion pipeline and grounded Q&A pipeline."""

from datetime import datetime, timezone
import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence
import uuid

from app.config import Settings, get_settings
from app.database import DatabaseManager, get_db_manager
from app.models.schemas import (
    ChatMessage,
    ChatResponse,
    Citation,
    DocumentInfo,
)
from app.services.embedding_service import EmbeddingService, get_embedding_service
from app.services.groq_service import GroqService, get_groq_service
from app.services.pdf_processor import PDFExtractionSummary, PDFProcessor
from app.services.text_chunker import TextChunker
from app.services.vector_search import (
    RetrievedChunk,
    VectorSearchService,
    get_vector_search_service,
)

logger = logging.getLogger(__name__)

# Insert chunks into MongoDB in bounded batches to prevent large BSON payloads.
MONGO_INSERT_BATCH_SIZE = 100
# Number of chunks accumulated before triggering an embedding batch.
EMBED_BUFFER_SIZE = 64


class RAGService:
    """Coordinates PDF ingestion, document lifecycle, and grounded RAG chat."""

    def __init__(
        self,
        settings: Settings,
        db_manager: DatabaseManager,
        embedding_service: EmbeddingService,
        vector_search: VectorSearchService,
        groq_service: GroqService,
    ) -> None:
        self.settings = settings
        self.db = db_manager
        self.embeddings = embedding_service
        self.vector_search = vector_search
        self.groq = groq_service
        self.pdf_processor = PDFProcessor(
            ocr_enabled=settings.ocr_enabled,
            ocr_dpi=settings.ocr_dpi,
            ocr_max_pages=settings.ocr_max_pages,
            ocr_min_text_chars=settings.ocr_min_text_chars,
            ocr_hybrid_text_chars=settings.ocr_hybrid_text_chars,
            ocr_engine=settings.ocr_engine,
            ocr_batch_size=settings.ocr_batch_size,
        )
        self.text_chunker = TextChunker(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )

    def create_processing_record(
        self,
        owner_id: str,
        filename: str,
        file_size_bytes: int,
        page_count: int = 0,
        message: str = "Processing document...",
    ) -> DocumentInfo:
        """Insert a placeholder document record in MongoDB for background ingestion."""
        document_id = str(uuid.uuid4())
        uploaded_at = datetime.now(timezone.utc)
        record = {
            "document_id": document_id,
            "owner_id": owner_id,
            "filename": filename,
            "file_size_bytes": file_size_bytes,
            "page_count": page_count,
            "pages_with_text": 0,
            "pages_without_text": [],
            "chunk_count": 0,
            "status": "processing",
            "ocr_required": False,
            "message": message,
            "error_message": None,
            "uploaded_at": uploaded_at,
            "processed_at": None,
        }
        self.db.documents_collection.insert_one(record)
        return self._to_document_info(record)

    def ingest_pdf(
        self,
        owner_id: str,
        file_path: Path,
        filename: str,
        file_size_bytes: int,
        existing_document_id: Optional[str] = None,
    ) -> DocumentInfo:
        """Process a single PDF file through extraction, chunking, embedding, and storage."""
        docs_col = self.db.documents_collection
        chunks_col = self.db.chunks_collection

        if existing_document_id:
            document_id = existing_document_id
            existing = docs_col.find_one(
                {"document_id": document_id, "owner_id": owner_id}, {"_id": 0}
            )
            if not existing:
                raise ValueError("The document record is missing or belongs to another user.")
            uploaded_at = (
                existing.get("uploaded_at", datetime.now(timezone.utc))
                if existing
                else datetime.now(timezone.utc)
            )
            base_record = existing or {
                "document_id": document_id,
                "owner_id": owner_id,
                "filename": filename,
                "file_size_bytes": file_size_bytes,
                "page_count": 0,
                "pages_with_text": 0,
                "pages_without_text": [],
                "chunk_count": 0,
                "status": "processing",
                "ocr_required": False,
                "message": "Processing document...",
                "error_message": None,
                "uploaded_at": uploaded_at,
                "processed_at": None,
            }
        else:
            document_id = str(uuid.uuid4())
            uploaded_at = datetime.now(timezone.utc)
            base_record = {
                "document_id": document_id,
                "owner_id": owner_id,
                "filename": filename,
                "file_size_bytes": file_size_bytes,
                "page_count": 0,
                "pages_with_text": 0,
                "pages_without_text": [],
                "chunk_count": 0,
                "status": "processing",
                "ocr_required": False,
                "message": "Processing document...",
                "error_message": None,
                "uploaded_at": uploaded_at,
                "processed_at": None,
            }
            docs_col.insert_one(base_record)

        summary = PDFExtractionSummary()
        chunk_buffer: List[Dict] = []
        mongo_buffer: List[Dict] = []
        next_chunk_index = 0
        total_chunks_stored = 0

        def on_page_progress(
            page_number: int, total_pages: int, ocr_count: int, used_ocr: bool
        ) -> None:
            if not existing_document_id:
                return
            if page_number == 1 or page_number % 2 == 0 or page_number == total_pages:
                label = (
                    f"Running OCR: page {page_number}/{total_pages} ({ocr_count} scanned page(s) read)..."
                    if ocr_count > 0 or used_ocr
                    else f"Extracting page {page_number}/{total_pages}..."
                )
                try:
                    docs_col.update_one(
                        {"document_id": document_id, "owner_id": owner_id},
                        {
                            "$set": {
                                "page_count": total_pages,
                                "pages_with_text": summary.pages_with_text,
                                "message": label,
                            }
                        },
                    )
                except Exception:
                    pass

        def flush_embed_buffer() -> None:
            nonlocal total_chunks_stored
            if not chunk_buffer:
                return
            texts = [entry["text"] for entry in chunk_buffer]
            vectors = self.embeddings.embed_texts(texts)
            for entry, vector in zip(chunk_buffer, vectors):
                entry["embedding"] = vector
                mongo_buffer.append(entry)
            chunk_buffer.clear()

            if len(mongo_buffer) >= MONGO_INSERT_BATCH_SIZE:
                chunks_col.insert_many(mongo_buffer, ordered=False)
                total_chunks_stored += len(mongo_buffer)
                mongo_buffer.clear()

        try:
            for page in self.pdf_processor.iter_pages(
                file_path, summary, progress_callback=on_page_progress
            ):
                page_chunks = self.text_chunker.chunk_page(
                    text=page.text,
                    page_number=page.page_number,
                    start_chunk_index=next_chunk_index,
                )
                for chunk in page_chunks:
                    chunk_buffer.append(
                        {
                            "document_id": document_id,
                            "owner_id": owner_id,
                            "filename": filename,
                            "page_number": chunk.page_number,
                            "chunk_index": chunk.chunk_index,
                            "text": chunk.text,
                            "char_count": len(chunk.text),
                            "created_at": uploaded_at,
                        }
                    )
                    next_chunk_index += 1
                    if len(chunk_buffer) >= EMBED_BUFFER_SIZE:
                        flush_embed_buffer()

            # Flush any remaining chunks.
            flush_embed_buffer()
            if mongo_buffer:
                chunks_col.insert_many(mongo_buffer, ordered=False)
                total_chunks_stored += len(mongo_buffer)
                mongo_buffer.clear()

            processed_at = datetime.now(timezone.utc)

            if summary.ocr_required or total_chunks_stored == 0:
                ocr_message = (
                    f"No extractable text was found in '{filename}' "
                    "(even after automatic OCR check). Please ensure the PDF contains "
                    "readable text or clear scanned pages."
                )
                update = {
                    "page_count": summary.page_count,
                    "pages_with_text": summary.pages_with_text,
                    "pages_without_text": summary.pages_without_text,
                    "chunk_count": 0,
                    "status": "ocr_required",
                    "ocr_required": True,
                    "message": ocr_message,
                    "error_message": None,
                    "processed_at": processed_at,
                }
                docs_col.update_one(
                    {"document_id": document_id, "owner_id": owner_id},
                    {"$set": update},
                )
                base_record.update(update)
                return self._to_document_info(base_record)

            message = (
                f"Indexed {total_chunks_stored} chunks across "
                f"{summary.pages_with_text}/{summary.page_count} page(s)."
            )
            if summary.pages_ocr_processed:
                message += (
                    f" ({len(summary.pages_ocr_processed)} scanned page(s) processed with OCR.)"
                )
            if summary.pages_without_text:
                message += (
                    f" {len(summary.pages_without_text)} page(s) had no readable text."
                )

            update = {
                "page_count": summary.page_count,
                "pages_with_text": summary.pages_with_text,
                "pages_without_text": summary.pages_without_text,
                "chunk_count": total_chunks_stored,
                "status": "completed",
                "ocr_required": False,
                "message": message,
                "error_message": None,
                "processed_at": processed_at,
            }
            docs_col.update_one(
                {"document_id": document_id, "owner_id": owner_id},
                {"$set": update},
            )
            base_record.update(update)
            logger.info(
                "Successfully ingested '%s' (%s): %d chunks from %d/%d pages.",
                filename,
                document_id,
                total_chunks_stored,
                summary.pages_with_text,
                summary.page_count,
            )
            return self._to_document_info(base_record)

        except Exception as exc:
            # Clean up any partial chunks written before the failure.
            try:
                chunks_col.delete_many(
                    {"document_id": document_id, "owner_id": owner_id}
                )
            except Exception:
                pass

            error_msg = str(exc)
            logger.error("Failed to ingest '%s' (%s): %s", filename, document_id, error_msg)
            update = {
                "page_count": summary.page_count,
                "pages_with_text": summary.pages_with_text,
                "pages_without_text": summary.pages_without_text,
                "chunk_count": 0,
                "status": "failed",
                "ocr_required": False,
                "message": "Document processing failed.",
                "error_message": error_msg,
                "processed_at": datetime.now(timezone.utc),
            }
            docs_col.update_one(
                {"document_id": document_id, "owner_id": owner_id},
                {"$set": update},
            )
            base_record.update(update)
            return self._to_document_info(base_record)

    def list_documents(self, owner_id: str) -> List[DocumentInfo]:
        """List the authenticated user's uploaded documents newest first."""
        docs_col = self.db.documents_collection
        cursor = docs_col.find({"owner_id": owner_id}, {"_id": 0}).sort(
            "uploaded_at", -1
        )
        return [self._to_document_info(doc) for doc in cursor]

    def get_document(self, document_id: str, owner_id: str) -> Optional[DocumentInfo]:
        """Fetch metadata for a document owned by the authenticated user."""
        doc = self.db.documents_collection.find_one(
            {"document_id": document_id, "owner_id": owner_id}, {"_id": 0}
        )
        return self._to_document_info(doc) if doc else None

    def delete_document(self, document_id: str, owner_id: str) -> Optional[Dict]:
        """Delete an owned document and its associated chunks."""
        docs_col = self.db.documents_collection
        chunks_col = self.db.chunks_collection

        doc = docs_col.find_one(
            {"document_id": document_id, "owner_id": owner_id},
            {"_id": 0, "filename": 1},
        )
        if not doc:
            return None

        chunk_result = chunks_col.delete_many(
            {"document_id": document_id, "owner_id": owner_id}
        )
        doc_result = docs_col.delete_one(
            {"document_id": document_id, "owner_id": owner_id}
        )

        logger.info(
            "Deleted document '%s' (%s) and %d associated chunks.",
            doc.get("filename", "Unknown"),
            document_id,
            chunk_result.deleted_count,
        )
        return {
            "document_id": document_id,
            "filename": doc.get("filename", "Unknown"),
            "deleted_document": doc_result.deleted_count > 0,
            "deleted_chunks": int(chunk_result.deleted_count),
        }

    def answer_question(
        self,
        owner_id: str,
        question: str,
        document_ids: Optional[List[str]] = None,
        history: Optional[Sequence[ChatMessage]] = None,
        top_k: Optional[int] = None,
    ) -> ChatResponse:
        """Execute the full RAG Q&A workflow with document filtering and citations."""
        history_list = list(history or [])
        effective_top_k = top_k or self.settings.top_k_results

        # Resolve strictly to active, completed documents so deleted/unrelated docs are excluded.
        query_filter: Dict = {"status": "completed", "owner_id": owner_id}
        if document_ids:
            cleaned_ids = [doc_id.strip() for doc_id in document_ids if doc_id.strip()]
            query_filter["document_id"] = {"$in": cleaned_ids}

        active_docs = list(
            self.db.documents_collection.find(
                query_filter, {"_id": 0, "document_id": 1, "filename": 1}
            )
        )
        allowed_doc_ids = [doc["document_id"] for doc in active_docs]

        if not allowed_doc_ids:
            search_mode = (
                "atlas_vector_search"
                if self.db.vector_index_ready
                else "cosine_similarity_fallback"
            )
            msg = (
                "No matching indexed PDF documents were found. Please upload a text-based PDF "
                "or adjust your document selection before asking a question."
            )
            return ChatResponse(
                question=question,
                answer=msg,
                citations=[],
                model=self.settings.groq_model or "unconfigured",
                search_mode=search_mode,
                fallback_notice=(
                    None if search_mode == "atlas_vector_search" else
                    "Atlas Vector Search index is not active; cosine similarity fallback is configured."
                ),
                retrieved_chunks_count=0,
                searched_document_ids=[],
                retrieval_query=question,
            )

        # Rewrite short/contextual follow-ups to improve retrieval accuracy.
        retrieval_query = (
            self.groq.rewrite_followup_query(question, history_list)
            if history_list
            else question
        )

        # Embed retrieval query & search MongoDB chunks.
        query_vector = self.embeddings.embed_query(retrieval_query)
        retrieved_chunks, search_mode, fallback_notice = self.vector_search.search(
            query_embedding=query_vector,
            allowed_document_ids=allowed_doc_ids,
            top_k=effective_top_k,
        )

        if not retrieved_chunks:
            return ChatResponse(
                question=question,
                answer=(
                    "I could not find this information in the uploaded PDF documents. "
                    "Try rephrasing your question or uploading a document that covers this topic."
                ),
                citations=[],
                model=self.settings.groq_model or "unconfigured",
                search_mode=search_mode,
                fallback_notice=fallback_notice,
                retrieved_chunks_count=0,
                searched_document_ids=allowed_doc_ids,
                retrieval_query=retrieval_query,
            )

        # Generate grounded answer strictly from retrieved chunks.
        answer = self.groq.generate_answer(
            question=question,
            chunks=retrieved_chunks,
            history=history_list,
        )

        citations = self._build_citations(retrieved_chunks)

        return ChatResponse(
            question=question,
            answer=answer,
            citations=citations,
            model=self.settings.groq_model.strip(),
            search_mode=search_mode,
            fallback_notice=fallback_notice,
            retrieved_chunks_count=len(retrieved_chunks),
            searched_document_ids=allowed_doc_ids,
            retrieval_query=retrieval_query,
        )

    @staticmethod
    def _build_citations(chunks: Sequence[RetrievedChunk]) -> List[Citation]:
        """Build accurate citations strictly from retrieved chunks without inventing anything."""
        citations: List[Citation] = []
        seen_pages = set()
        for chunk in chunks:
            excerpt = chunk.text.strip().replace("\n", " ")
            if len(excerpt) > 220:
                excerpt = excerpt[:217].rstrip() + "..."
            # Deduplicate identical (document_id, page_number) while keeping highest score.
            key = (chunk.document_id, chunk.page_number)
            if key in seen_pages:
                continue
            seen_pages.add(key)
            citations.append(
                Citation(
                    document_id=chunk.document_id,
                    filename=chunk.filename,
                    page_number=chunk.page_number,
                    chunk_index=chunk.chunk_index,
                    score=chunk.score,
                    excerpt=excerpt,
                )
            )
        return citations

    @staticmethod
    def _to_document_info(record: Dict) -> DocumentInfo:
        return DocumentInfo(
            document_id=record["document_id"],
            filename=record["filename"],
            file_size_bytes=int(record.get("file_size_bytes", 0)),
            page_count=int(record.get("page_count", 0)),
            pages_with_text=int(record.get("pages_with_text", 0)),
            pages_without_text=list(record.get("pages_without_text", [])),
            chunk_count=int(record.get("chunk_count", 0)),
            status=record.get("status", "failed"),
            ocr_required=bool(record.get("ocr_required", False)),
            message=record.get("message"),
            error_message=record.get("error_message"),
            uploaded_at=record["uploaded_at"],
            processed_at=record.get("processed_at"),
        )


_rag_service: Optional[RAGService] = None


def get_rag_service() -> RAGService:
    """Return the singleton RAGService instance."""
    global _rag_service
    if _rag_service is None:
        _rag_service = RAGService(
            settings=get_settings(),
            db_manager=get_db_manager(),
            embedding_service=get_embedding_service(),
            vector_search=get_vector_search_service(),
            groq_service=get_groq_service(),
        )
    return _rag_service
